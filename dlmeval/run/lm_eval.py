"""lm-eval model type `dlm`: any model port, HF reference or TVM artifact (batch size 1).

    python -m dlmeval.run.lm_eval --model dlm \
        --model_args model=sdar,backend=bare,artifact_dir=<artifact>,results_dir=... <lm-eval args>

Usually run through dlmeval/run/eval.sh (dlmeval.run.suite). model_args other than model / backend /
results_dir / show_io go to the port's runner (e.g. device, max_new_tokens, artifact_dir).
Generation tasks write <results_dir>/lm_eval_{requests.jsonl,summary.json}.

Time slices (env DLM_SLICE_HOURS, set by `dlmeval.run.suite --slice-hours`): every answered
request is appended to <results_dir>/.slice_cache.jsonl. Once the process has run longer than the
slice and requests remain, it writes <results_dir>/.slice_incomplete and exits. The next process
answers the cached requests from the file and goes on, so a long task runs as a chain of short
processes. lm-eval's own --use_cache can't do this: it saves only after the whole request list.
This bounds per-process memory growth on MPS.
Each slice also appends its summary (memory peaks) to <results_dir>/slices.jsonl.

Progress: before each request, <results_dir>/progress.json names the request in flight and how many have finished,
and each finished request's record is appended to <results_dir>/.requests_partial.jsonl, so a run that dies (out of
memory) keeps how far it got and what the finished requests measured (dlmeval.run.suite; removed on success).

Every dataset is loaded at the revision configs/protocol.toml pins (dlmeval.protocol.pin_datasets).
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

from lm_eval.__main__ import cli_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model

from dlmeval import artifact
from dlmeval.port import get as get_port
from dlmeval.run.records import print_result


PARTIAL = ".requests_partial.jsonl"


def write_progress(results_dir, request: int | None, completed: int, total: int) -> None:
    """<results_dir>/progress.json, replaced atomically: the request in flight (None once all have finished)."""
    d = Path(results_dir)
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / ".progress.json.tmp"
    tmp.write_text(json.dumps({"request": request, "completed": completed, "total": total}) + "\n")
    os.replace(tmp, d / "progress.json")


def _trim_until(text: str, until) -> str:
    for stop in (until if isinstance(until, (list, tuple)) else [until]) if until is not None else []:
        if stop is not None and (pos := text.find(str(stop))) >= 0:
            text = text[:pos]
    return text


SLICE_CACHE = ".slice_cache.jsonl"
SLICE_MARKER = ".slice_incomplete"


def _key(kind: str, args) -> str:
    return hashlib.sha256(json.dumps([kind, args], sort_keys=True, default=str).encode()).hexdigest()


class SliceCache:
    """Answered requests of one results dir, kept across the processes of a sliced task."""

    def __init__(self, results_dir: str, hours: float):
        self.dir = Path(results_dir)
        self.hours = hours
        self.start = time.monotonic()
        self.entries: dict[str, dict] = {}
        self.first_at: str | None = None
        path = self.dir / SLICE_CACHE
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                except json.JSONDecodeError:  # a line cut short by a kill
                    continue
                self.entries[e["key"]] = e
                self.first_at = self.first_at or e.get("at")
        (self.dir / SLICE_MARKER).unlink(missing_ok=True)
        self._f = None
        self.new = 0  # requests answered by this process

    def get(self, key: str):
        return self.entries.get(key)

    def put(self, key: str, out, record: dict | None = None) -> None:
        if self._f is None:
            self.dir.mkdir(parents=True, exist_ok=True)
            self._f = (self.dir / SLICE_CACHE).open("a", encoding="utf-8")
        from dlmeval.run.records import _now
        self._f.write(json.dumps({"key": key, "at": _now(), "out": out, "record": record}, ensure_ascii=False) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())
        self.new += 1

    def expired(self) -> bool:
        return self.new > 0 and time.monotonic() - self.start > self.hours * 3600

    def stop(self, runner, answered: int, remaining: int) -> None:
        """Record this slice and exit; the suite driver starts the next process."""
        with (self.dir / "slices.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"answered": answered, "remaining": remaining, **runner.summary()}) + "\n")
        (self.dir / SLICE_MARKER).write_text(f"{remaining} requests remaining\n")
        print(f"[slice] {answered} answered, {remaining} remaining after {self.hours} h; exiting for the next slice",
              flush=True)
        sys.stdout.flush()
        os._exit(3)


@register_model("dlm")
class DLMEval(LM):
    def __init__(self, model: str, backend: str = "hf", results_dir: str = "results/lm_eval",
                 show_io: bool = False, batch_size: int = 1, max_batch_size=None, eval_kind: str = "",
                 eval_task: str = "", **runner_kwargs):
        super().__init__()
        if int(batch_size) != 1:
            raise ValueError("only batch_size=1 is supported")
        port = get_port(model)
        if backend == "bare":
            from dlmeval.run.bare_runner import make_runner  # noqa: PLC0415

            port.require_bare()
            make = lambda **kw: make_runner(port, kw.pop("artifact_dir"), **kw)  # noqa: E731
        elif backend == "hf":
            make = port.hf_runner
        else:
            raise ValueError(f"backend must be hf or bare, got {backend!r}")
        runner_kwargs.setdefault("already_templated", True)  # eval.sh passes --apply_chat_template
        # Generation budget: a port that declares max_new_tokens gets exactly that (MODEL_ARGS may
        # still override it); otherwise 2048, raised to a task's max_gen_toks.
        self.fixed_budget = "max_new_tokens" in port.eval_defaults
        if eval_kind == "gen":
            by_task = port.eval_defaults.get("max_new_tokens_by_task", {})
            runner_kwargs.setdefault("max_new_tokens", by_task.get(eval_task, port.eval_defaults.get("max_new_tokens", 2048)))
        self.runner = make(**runner_kwargs)
        self._template_kwargs = dict(self.runner.CHAT_TEMPLATE_KWARGS)
        self.is_tvm = backend == "bare"  # both allocate through the TVM VM pool
        self.results_dir = results_dir
        self.show_io = show_io
        hours = float(os.environ.get("DLM_SLICE_HOURS") or 0)
        self.slices = SliceCache(results_dir, hours) if hours > 0 else None
        if self.slices and self.slices.first_at:
            self.runner.recorder.started_at = self.slices.first_at

    @property
    def tokenizer_name(self) -> str:
        return self.runner.model_name

    def apply_chat_template(self, chat_history, add_generation_prompt: bool = True):
        self.runner.load()
        chat_history = self.runner.with_system(chat_history)
        # continue_final_message as upstream HFLM: a task's gen_prefix arrives as an open assistant turn
        return self.runner.tokenizer.apply_chat_template(chat_history, add_generation_prompt=add_generation_prompt,
                                                         continue_final_message=not add_generation_prompt,
                                                         tokenize=False, **self._template_kwargs)

    def loglikelihood(self, requests):
        raise NotImplementedError("the evaluation's tasks are generative")

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    def generate_until(self, requests):
        outputs = []
        for index, request in enumerate(requests):
            if self.slices:
                key = _key("gen", request.args)
                if (hit := self.slices.get(key)) is not None:
                    outputs.append(hit["out"])
                    if hit.get("record"):
                        self.runner.recorder.records.append(hit["record"])
                    continue
                if self.slices.expired():
                    self.slices.stop(self.runner, index, len(requests) - index)
            write_progress(self.results_dir, index, index, len(requests))
            prompt = str(request.args[0])
            gen = dict(request.args[1]) if len(request.args) > 1 and isinstance(request.args[1], dict) else {}
            until = gen.pop("until", None)
            task_max = int(gen.pop("max_gen_toks", self.runner.max_new_tokens))
            max_new = self.runner.max_new_tokens if self.fixed_budget else max(self.runner.max_new_tokens, task_max)
            result = self.runner.generate(prompt, request_id=index, max_new_tokens=max_new, gen_kwargs=gen)
            if self.is_tvm:
                artifact.release_memory_pool()
            outputs.append(_trim_until(result.response, until))
            with open(Path(self.results_dir) / PARTIAL, "a", encoding="utf-8") as f:
                f.write(json.dumps(self.runner.recorder.records[-1]) + "\n")
            if self.slices:
                self.slices.put(key, outputs[-1], self.runner.recorder.records[-1])
            if self.show_io:
                print_result(result, index + 1)
        write_progress(self.results_dir, None, len(requests), len(requests))
        self.runner.write_results(self.results_dir, run_name="lm_eval")
        return outputs


if __name__ == "__main__":
    from dlmeval import protocol

    protocol.pin_datasets()  # the protocol's dataset revisions (configs/protocol.toml)
    cli_evaluate()
