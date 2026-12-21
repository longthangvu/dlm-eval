"""Log every forward of a port's HF decoding loop with the step's top-1 predictions.

    python -m dlmeval.select.log sdar --task gsm8k --n 50 --max-new-tokens 256 \
        --out results/loop/sdar/gsm8k_256
    python -m dlmeval.select.log sdar --task gsm8k --n 10 --max-new-tokens 128 --context-tokens 1024 \
        --out results/loop/sdar/gsm8k_ctx1024
    python -m dlmeval.select.log sdar ... --artifact <dir>   # the same loop on a bare-TVM artifact
    python -m dlmeval.select.log sdar --lm-eval-task mbpp_local --n 50 --max-new-tokens 256 \
        --out results/loop/sdar/mbpp_256                         # any lm-eval task, prompts as eval.sh builds them

The model's instance `forward` is wrapped, as dlmeval.profile.hooks does, so the loop is the port's
unchanged HF code. Each top-level forward writes one record to `forwards.jsonl`:
    request_id, i, kind (the port's profile classifier), positions, ids,
    and for denoising steps (hooks.STEP_KINDS): tokens, probs (the top-1 token per input row and its
    probability, computed by the port's `replay.predict` exactly as the loop computes them; probs are
    stored as float32, which holds a bf16/fp16 value exactly).
`requests.jsonl` has per request: forwards (model calls), prompt and generated tokens, the response, and
the loop's own `nfe` / `multistep` counts when the runner reports them.
Reading the predictions synchronizes the device: this run is not timed. Prompts are those of
dlmeval.profile.run (same task text, chat template, long-context padding); no warm-up request. With
--lm-eval-task, prompts are lm-eval's own request contexts for the first n docs (`lm_eval_prompts`: the
task's few-shot setting from its yaml, multi-turn few-shot and the runner's chat template, as eval.sh
runs it with --apply_chat_template --fewshot_as_multiturn).
`meta.json` has the port's loop parameters (`replay.loop_params(runner)`) and the run's settings.
"""

from __future__ import annotations

import argparse
import functools
import importlib
import json
import pathlib
import subprocess
import time

from dlmeval import paths
from dlmeval.profile import hooks
from dlmeval.profile import run as prun


def _host(t) -> list:
    return t.reshape(-1).tolist()


def install(model, spec: hooks.ProfileSpec, predict, sink: list, state: dict):
    """Wrap model.forward; append one record per top-level forward to `sink`. Returns uninstall."""
    orig = model.forward
    had_instance = "forward" in model.__dict__
    depth = {"n": 0}

    @functools.wraps(orig)
    def forward(*args, **kwargs):
        if depth["n"]:
            return orig(*args, **kwargs)
        call = hooks.Call(args, kwargs, hooks.past_len(kwargs.get("past_key_values")))
        kind = spec.classify(call)
        ids = [int(v) for v in _host(call.input_ids)]
        pid = kwargs.get("position_ids")
        start = spec.start(call)
        positions = [int(v) for v in _host(pid)] if pid is not None else list(range(start, start + len(ids)))
        depth["n"] += 1
        try:
            out = orig(*args, **kwargs)
        finally:
            depth["n"] -= 1
        rec = {"request_id": state["rid"], "i": state["i"], "kind": kind, "past": call.past,
               "positions": positions, "ids": ids}
        state["i"] += 1
        if kind in hooks.STEP_KINDS:
            logits = out.logits if hasattr(out, "logits") else out[0]
            tokens, probs = predict(kind, call, logits)
            rec["tokens"] = [int(v) for v in _host(tokens)]
            rec["probs"] = [float(v) for v in _host(probs.float())]
            state.setdefault("prob_dtype", str(probs.dtype).replace("torch.", ""))
        sink.append(rec)
        return out

    model.forward = forward

    def uninstall():
        if model.__dict__.get("forward") is forward:
            if had_instance:
                model.forward = orig
            else:
                del model.forward

    return uninstall


def lm_eval_prompts(runner, task_name: str, n: int, num_fewshot: int | None = None) -> list[str]:
    """The generation contexts lm-eval builds for the first n docs of `task_name` (local tasks under
    dlmeval/run/tasks, or built-in ones such as ifeval), with the chat template of
    dlmeval.run.lm_eval.DLMEvalLM.apply_chat_template. `num_fewshot` overrides the yaml's as lm-eval's
    `--num_fewshot` does (eval.sh runs `gsm8k` as gsm8k_local with 0, its yaml says 5)."""
    from lm_eval.tasks import TaskManager  # noqa: PLC0415

    runner.load()

    def chat(history, add_generation_prompt: bool = True) -> str:
        return runner.tokenizer.apply_chat_template(runner.with_system(history),
                                                    add_generation_prompt=add_generation_prompt,
                                                    continue_final_message=not add_generation_prompt,
                                                    tokenize=False, **runner.CHAT_TEMPLATE_KWARGS)

    tm = TaskManager(include_path=str(paths.TASKS))
    task = tm.load_task_or_group([task_name])[task_name]
    if num_fewshot is not None and task.get_config("num_fewshot") != 0:  # lm_eval.evaluator's override rule
        task.set_config(key="num_fewshot", value=num_fewshot)
    task.build_all_requests(limit=n, apply_chat_template=True, fewshot_as_multiturn=True, chat_template=chat,
                            tokenizer_name=getattr(runner, "model_name", ""))
    out = [inst.args[0] for inst in sorted(task.instances, key=lambda x: x.doc_id)]
    if not out:
        raise SystemExit(f"log: lm-eval task {task_name} built no requests")
    return out[:n]


def _git(*a) -> str | None:
    try:
        return subprocess.run(["git", *a], cwd=prun.ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--arg", action="append", default=[], metavar="K=V", help="runner argument (repeatable)")
    p.add_argument("--task", choices=sorted(prun.TASK_YAML))
    p.add_argument("--lm-eval-task", help="an lm-eval task name instead of --task (e.g. mbpp_local, ifeval)")
    p.add_argument("--num-fewshot", type=int, default=None,
                   help="with --lm-eval-task: override the yaml's few-shot count, as eval.sh's --num_fewshot "
                        "(the paper's gsm8k is gsm8k_local with 0)")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--context-tokens", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--artifact", default=None,
                   help="a bare-TVM artifact: the HF loop with the model call on it (backend bare)")
    args = p.parse_args(argv)
    args.backend, args.artifact_dir = ("bare", args.artifact) if args.artifact else ("hf", None)
    if bool(args.task) == bool(args.lm_eval_task):
        p.error("give exactly one of --task and --lm-eval-task")
    if args.lm_eval_task and args.context_tokens:
        p.error("--context-tokens needs --task gsm8k")

    port, runner = prun.make_runner(args)
    runner.load()
    prof = importlib.import_module(f"dlmeval.models.{port.name}.profile")
    rep = importlib.import_module(f"dlmeval.models.{port.name}.replay")
    spec = prof.spec(runner)
    if args.lm_eval_task:
        prompts = lm_eval_prompts(runner, args.lm_eval_task, args.n, args.num_fewshot)
    else:
        texts = prun.task_texts(args.task, args.n)
        prompts = (prun.long_prompts(runner, texts, args.task, args.context_tokens) if args.context_tokens
                   else [prun.chat_text(runner, t) for t in texts])

    records: list[dict] = []
    state = {"rid": None, "i": 0}
    uninstall = install(runner.model, spec, functools.partial(rep.predict, runner), records, state)
    requests = []
    t0 = time.perf_counter()
    try:
        for i, prompt in enumerate(prompts):
            state["rid"], state["i"] = str(i), 0
            res = runner.generate(prompt, request_id=str(i))
            req = {"request_id": str(i), "forwards": state["i"], "prompt_tokens": res.prompt_tokens,
                   "generated": res.generated_tokens, "response": res.response}
            # the loop's own counts, when it reports them (nfe; multistep: logical forwards and guesses), and
            # with --artifact the runner's executed keys per kind
            req.update({k: res.metrics[k] for k in ("nfe", "multistep", "bare_keys") if k in res.metrics})
            requests.append(req)
    finally:
        uninstall()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "forwards.jsonl").open("w") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    with (out / "requests.jsonl").open("w") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    meta = {"model": port.name, "task": args.task or args.lm_eval_task, "lm_eval_task": args.lm_eval_task,
            "num_fewshot": args.num_fewshot,
            "n": len(prompts), "max_new_tokens": args.max_new_tokens,
            "context_tokens": args.context_tokens, "args": args.arg, "device": args.device,
            "backend": args.backend, "artifact": args.artifact,
            "mask_id": spec.mask_id, "prob_dtype": state.get("prob_dtype"), "loop": rep.loop_params(runner),
            "wall_s": round(time.perf_counter() - t0, 1), "workspace_commit": _git("rev-parse", "--short=12", "HEAD"),
            "tvm_commit": _git("-C", "tvm", "rev-parse", "--short=12", "HEAD")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({"out": str(out), "requests": len(requests), "forwards": len(records), "wall_s": meta["wall_s"]}))


if __name__ == "__main__":
    main()
