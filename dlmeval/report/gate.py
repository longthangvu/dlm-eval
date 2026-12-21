"""Compare an eval run against a reference run.

    python -m dlmeval.report.gate gsm8k --run RUN_DIR --ref REF_DIR [--mode identical|rounding|accuracy]
    python -m dlmeval.report.gate mmlu  --run RUN_DIR --ref REF_DIR [--mode ...]
    python -m dlmeval.report.gate math500|humaneval|humaneval_plus|mbpp|mbpp_plus|ifeval --run RUN_DIR --ref REF_DIR [--mode ...]

Generative tasks other than gsm8k score each doc from lm-eval's samples_*.jsonl (run with
--log_samples): math500 `math_verify`, humaneval* `pass@1`, mbpp* `pass_at_1`, ifeval
`prompt_level_strict_acc` (per_doc). gsm8k scores each request from lm_eval_requests.jsonl with
--scorer flexible (default: lm-eval's flexible-extract, the scorer of every gate before plan) or --scorer boxed (dlmeval/report/rescore.py: the last \boxed{}, else
the last number). identical compares the response of each request for every generative task.

Modes:
  identical (default): every request matches exactly.
    gsm8k: `response` and `generated_tokens` of each request (lm_eval_requests.jsonl);
    mmlu:  every doc's per-choice `resps` (loglikelihood + is_greedy) in lm-eval's samples_*.jsonl
           (run with EXTRA_ARGS=--log_samples).
  rounding: the difference is no larger than rounding.
    gsm8k: no significant paired accuracy difference, exact McNemar p > --alpha (default 0.05);
    mmlu:  same argmax choice on >= --min-agree % of docs (96.0) and median |delta loglik| <= --max-dll (0.04).
    Thresholds: user decisions 2026-11-11 (96.0%) and 2026-11-12 (0.04, after orin bf16 measured 0.0356).
  accuracy: |accuracy(run) - accuracy(ref)| <= --tol points.
  report: the rounding statistics and accuracies without a verdict (always exits 0), plus a
    `quantization_hurts` flag when the rounding thresholds would fail.
--prefix: compare only the requests/docs present in both runs. An edge subset (lm-eval --limit N
  takes the first N docs) is then checked against a larger reference run.
Prints a JSON report; exits 0 iff the gate passes. `--json-out` also writes the report.
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from math import comb
from pathlib import Path


def _lm_eval_files(run_dir: Path, pattern: str) -> list[str]:
    """lm-eval output files, directly under lm_eval_results.json/ or one model-named level down."""
    root = run_dir / "lm_eval_results.json"
    return sorted(glob.glob(str(root / pattern)) + glob.glob(str(root / "*" / pattern)))


def _results_json(run_dir: Path) -> dict:
    files = _lm_eval_files(run_dir, "results_*.json")
    return json.loads(Path(files[-1]).read_text(encoding="utf-8")) if files else {}


def _summary(run_dir: Path) -> dict:
    p = run_dir / "lm_eval_summary.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


GENERATIVE = ("gsm8k", "math500", "humaneval", "humaneval_plus", "mbpp", "mbpp_plus", "ifeval")
SAMPLE_METRIC = {"math500": "math_verify", "humaneval": "pass@1", "humaneval_plus": "pass@1", "mbpp": "pass_at_1",
                 "mbpp_plus": "pass_at_1", "ifeval": "prompt_level_strict_acc"}


def accuracy(task: str, run_dir: Path, scorer: str = "flexible") -> float | None:
    if task in SAMPLE_METRIC or (task == "gsm8k" and scorer == "boxed"):
        try:
            d = per_doc(task, run_dir, scorer)
        except (FileNotFoundError, KeyError):
            return None
        return sum(d.values()) / len(d) if d else None
    res = _results_json(run_dir).get("results", {})
    if task == "mmlu":
        return res.get("mmlu", {}).get("acc,none")
    return next((m.get("exact_match,flexible-extract") for t, m in res.items() if t.startswith("gsm8k")), None)


def _samples(run_dir: Path) -> dict[str, dict]:
    """lm-eval's logged samples of a one-task run, by doc_id."""
    files = _lm_eval_files(run_dir, "samples_*.jsonl")
    if not files:
        raise FileNotFoundError(f"{run_dir}: no samples_*.jsonl (run with --log_samples)")
    out = {}
    for path in files:
        with open(path, encoding="utf-8") as f:
            for s in map(json.loads, f):
                out[str(s["doc_id"])] = s
    return out


def per_doc(task: str, run_dir: Path, scorer: str = "flexible") -> dict[str, bool]:
    """Each doc's correctness: gsm8k by request id (lm_eval_requests.jsonl), the others by lm-eval doc_id."""
    if task == "gsm8k":
        records = _gsm8k_records(run_dir)
        return _gsm8k_correct(records) if scorer == "flexible" else _gsm8k_boxed(records)
    key = SAMPLE_METRIC[task]
    out = {}
    for doc_id, s in _samples(run_dir).items():
        if key not in s:
            raise KeyError(f"{run_dir}: sample {doc_id} has no `{key}` (keys: {sorted(s)})")
        v = s[key]
        out[doc_id] = bool(v) if isinstance(v, bool) else float(v) >= 0.5
    return out


PREFIX = False  # set by --prefix: restrict both sides to their common keys


def _common(a: dict, b: dict) -> tuple[dict, dict]:
    if not PREFIX:
        return a, b
    keys = set(a) & set(b)
    return {k: a[k] for k in keys}, {k: b[k] for k in keys}


def _gsm8k_records(run_dir: Path) -> dict[str, dict]:
    with (run_dir / "lm_eval_requests.jsonl").open(encoding="utf-8") as f:
        return {str(r["request_id"]): r for r in map(json.loads, f)}


def _mmlu_samples(run_dir: Path) -> dict[tuple[str, int], dict]:
    out = {}
    for path in _lm_eval_files(run_dir, "samples_*.jsonl"):
        name = Path(path).name.split("_20")[0]  # samples_mmlu_<subject>
        with open(path, encoding="utf-8") as f:
            for s in map(json.loads, f):
                out[(name, int(s["doc_id"]))] = s
    return out


def gsm8k_identical(run: Path, ref: Path) -> dict:
    a, b = _common(_gsm8k_records(run), _gsm8k_records(ref))
    common = sorted(set(a) & set(b), key=int)
    diffs = []
    for rid in common:
        x, y = a[rid], b[rid]
        if x["prompt"] != y["prompt"]:
            diffs.append({"request_id": rid, "what": "prompt differs (different request order?)"})
        elif x["response"] != y["response"] or x["generated_tokens"] != y["generated_tokens"]:
            first = next((i for i, (c, d) in enumerate(zip(x["response"], y["response"])) if c != d),
                         min(len(x["response"]), len(y["response"])))
            diffs.append({"request_id": rid, "tokens_run": x["generated_tokens"], "tokens_ref": y["generated_tokens"],
                          "first_diff_char": first})
    missing = sorted(set(b) - set(a), key=int)
    return {"identical": len(common) - len(diffs), "compared": len(common), "reference": len(b), "missing": missing,
            "diffs": diffs[:50], "num_diffs": len(diffs), "pass": not diffs and not missing}


def mmlu_identical(run: Path, ref: Path) -> dict:
    a, b = _common(_mmlu_samples(run), _mmlu_samples(ref))
    common = sorted(set(a) & set(b))
    diffs = [{"task": k[0], "doc_id": k[1], "run": a[k]["resps"], "ref": b[k]["resps"]} for k in common
             if a[k]["resps"] != b[k]["resps"] or a[k].get("doc_hash") != b[k].get("doc_hash")]
    missing = sorted(set(b) - set(a))
    return {"identical": len(common) - len(diffs), "compared": len(common), "reference": len(b),
            "missing": [list(m) for m in missing[:50]], "diffs": diffs[:20], "num_diffs": len(diffs),
            "pass": not diffs and not missing}


_NUMBER = re.compile(r"(-?[$0-9.,]{2,})|(-?[0-9]+)")  # lm-eval gsm8k flexible-extract


def _gsm8k_correct(records: dict[str, dict]) -> dict[str, bool]:
    """Per-request correctness under flexible-extract, gold answers from the gsm8k test split."""
    from datasets import load_dataset  # noqa: PLC0415

    gold = {ex["question"].strip(): ex["answer"].split("####")[-1].strip().replace(",", "")
            for ex in load_dataset("gsm8k", "main", split="test")}
    out = {}
    for rid, r in records.items():
        question = r["prompt"].rsplit("Question:", 1)[-1].split("\nPlease reason")[0].split("\nAnswer")[0].strip()
        answer = gold.get(question)
        if answer is None:
            raise KeyError(f"request {rid}: question not found in the gsm8k test split")
        m = _NUMBER.findall(r["response"])
        got = (m[-1][0] or m[-1][1]).strip().replace("$", "").replace(",", "").rstrip(".") if m else ""
        out[rid] = got == answer
    return out


def _gsm8k_boxed(records: dict[str, dict]) -> dict[str, bool]:
    """Per-request correctness under the boxed-aware rescore (dlmeval/report/rescore.py)."""
    from dlmeval.report.rescore import extract, gold_by_question  # noqa: PLC0415

    gold = gold_by_question()
    out = {}
    for rid, r in records.items():
        q = r["prompt"].split("Question: ", 1)[-1].split("\nPlease reason step by step", 1)[0].strip()
        if q not in gold:
            raise KeyError(f"request {rid}: question not found in the gsm8k test split")
        v = extract(r["response"])
        out[rid] = v is not None and abs(v - gold[q]) < 1e-6
    return out


def mcnemar_p(only_run: int, only_ref: int) -> float:
    """Exact two-sided McNemar p-value from the discordant pair counts."""
    n, k = only_run + only_ref, min(only_run, only_ref)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k + 1)) / 2**n) if n else 1.0


def gsm8k_rounding(run: Path, ref: Path, alpha: float) -> dict:
    a, b = _common(_gsm8k_records(run), _gsm8k_records(ref))
    ca, cb = _gsm8k_correct(a), _gsm8k_correct(b)
    ids = sorted(set(a) & set(b), key=int)
    only_run = sum(ca[i] and not cb[i] for i in ids)
    only_ref = sum(cb[i] and not ca[i] for i in ids)
    p = mcnemar_p(only_run, only_ref)
    return {"compared": len(ids), "identical_responses": sum(a[i]["response"] == b[i]["response"] for i in ids),
            "acc_run": sum(ca[i] for i in ids) / len(ids), "acc_ref": sum(cb[i] for i in ids) / len(ids),
            "only_run_right": only_run, "only_ref_right": only_ref, "mcnemar_p": round(p, 4), "alpha": alpha,
            "pass": len(ids) == len(b) and p > alpha}


def gen_rounding(task: str, run: Path, ref: Path, alpha: float, scorer: str = "flexible") -> dict:
    """Paired exact McNemar on per-doc correctness, for any generative task."""
    ca, cb = _common(per_doc(task, run, scorer), per_doc(task, ref, scorer))
    ids = sorted(set(ca) & set(cb), key=int)
    ra, rb = _common(_gsm8k_records(run), _gsm8k_records(ref))
    only_run = sum(ca[i] and not cb[i] for i in ids)
    only_ref = sum(cb[i] and not ca[i] for i in ids)
    p = mcnemar_p(only_run, only_ref)
    same = sum(ra[k]["response"] == rb[k]["response"] for k in set(ra) & set(rb))
    return {"compared": len(ids), "reference": len(cb), "identical_responses": same, "scorer": scorer if task == "gsm8k" else
            SAMPLE_METRIC[task], "acc_run": sum(ca[i] for i in ids) / max(len(ids), 1),
            "acc_ref": sum(cb[i] for i in ids) / max(len(ids), 1), "only_run_right": only_run, "only_ref_right": only_ref,
            "mcnemar_p": round(p, 4), "alpha": alpha, "pass": bool(ids) and len(ids) == len(cb) and p > alpha}


def mmlu_rounding(run: Path, ref: Path, min_agree: float, max_dll: float) -> dict:
    a, b = _common(_mmlu_samples(run), _mmlu_samples(ref))
    common = sorted(set(a) & set(b))
    ll = lambda s: [float(r[0][0]) for r in s["resps"]]  # noqa: E731
    agree, deltas = 0, []
    for k in common:
        x, y = ll(a[k]), ll(b[k])
        agree += max(range(len(x)), key=x.__getitem__) == max(range(len(y)), key=y.__getitem__)
        deltas += [abs(u - v) for u, v in zip(x, y)]
    agree_pct = 100.0 * agree / len(common) if common else 0.0
    median = statistics.median(deltas) if deltas else float("inf")
    return {"compared": len(common), "reference": len(b), "choice_agree_pct": round(agree_pct, 2),
            "median_abs_dll": round(median, 5), "max_abs_dll": round(max(deltas, default=0.0), 4),
            "min_agree": min_agree, "max_dll": max_dll,
            "pass": len(common) == len(b) and agree_pct >= min_agree and median <= max_dll}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("task", choices=[*GENERATIVE, "mmlu"])
    p.add_argument("--scorer", default="flexible", choices=["flexible", "boxed"], help="gsm8k only (see above)")
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--ref", required=True, type=Path)
    p.add_argument("--mode", default="identical", choices=["identical", "rounding", "accuracy", "report"])
    p.add_argument("--prefix", action="store_true", help="compare only the requests/docs both runs contain")
    p.add_argument("--tol", type=float, default=1.0, help="accuracy: allowed |delta| in points")
    p.add_argument("--alpha", type=float, default=0.05, help="rounding, gsm8k: McNemar significance level")
    p.add_argument("--min-agree", type=float, default=96.0, help="rounding, mmlu: min same-choice %%")
    p.add_argument("--max-dll", type=float, default=0.04, help="rounding, mmlu: max median |delta loglik|")
    p.add_argument("--json-out", type=Path)
    args = p.parse_args(argv)
    global PREFIX
    PREFIX = args.prefix

    acc_run, acc_ref = accuracy(args.task, args.run, args.scorer), accuracy(args.task, args.ref, args.scorer)
    report = {"task": args.task, "mode": args.mode, "prefix": args.prefix, "run": str(args.run), "ref": str(args.ref),
              "accuracy_run": acc_run, "accuracy_ref": acc_ref,
              "tok_s_run": _summary(args.run).get("aggregate_generated_tokens_per_s"),
              "tok_s_ref": _summary(args.ref).get("aggregate_generated_tokens_per_s")}
    if args.mode == "identical":
        report.update((gsm8k_identical if args.task in GENERATIVE else mmlu_identical)(args.run, args.ref))
    elif args.mode in ("rounding", "report"):
        if args.task == "gsm8k" and args.scorer == "flexible":
            report.update(gsm8k_rounding(args.run, args.ref, args.alpha))
        elif args.task in GENERATIVE:
            report.update(gen_rounding(args.task, args.run, args.ref, args.alpha, args.scorer))
        else:
            report.update(mmlu_rounding(args.run, args.ref, args.min_agree, args.max_dll))
        if args.mode == "report":  #: McNemar p <= alpha, or MMLU same-choice below min-agree
            report["quantization_hurts"] = (report["mcnemar_p"] <= args.alpha if args.task in GENERATIVE
                                            else report["choice_agree_pct"] < args.min_agree)
            report["pass"] = True
    elif acc_run is None or acc_ref is None:
        report.update({"pass": False, "error": "accuracy missing in run or ref"})
    else:
        delta = 100.0 * (acc_run - acc_ref)
        report.update({"delta_points": round(delta, 3), "tol_points": args.tol, "pass": abs(round(delta, 6)) <= args.tol})
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print(text)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
