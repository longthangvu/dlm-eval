"""Offline \\boxed-aware GSM8K rescoring of a run's lm_eval_requests.jsonl.

    python -m dlmeval.report.rescore results/<model>/<host>/<run>/gsm8k_<limit> [...]

lm-eval's flexible-extract takes the last `(-?[$0-9.,]{2,})` match, which for a response ending in
`$\\boxed{18}$.` is `$.`, so correct answers score 0 (orin/m4 smoke follow-ups). The
task YAML is unchanged for comparability with earlier references; this reports a second score:
the content of the last `\\boxed{...}`, else the last number in the response, normalised (`$`, `,`,
trailing `.`, `\\text{...}` units, a trailing `.0` stripped), compared numerically with the gold
`#### N`. Each response is matched to its doc by the question text in the prompt.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def last_boxed(text: str) -> str | None:
    i = text.rfind("\\boxed{")
    if i < 0:
        return None
    j, depth = i + len("\\boxed{"), 1
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j:k]
    return None


def to_number(s: str | None) -> float | None:
    if s is None:
        return None
    s = re.sub(r"\\text\{[^}]*\}|\\[,!; ]|\\\$|\$", "", s)
    s = s.replace("\\dfrac", "\\frac")
    m = re.fullmatch(r"\s*\\frac\{(-?\d+)\}\{(\d+)\}\s*", s)
    if m:
        return int(m.group(1)) / int(m.group(2))
    nums = NUM.findall(s)
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", ""))
    except ValueError:
        return None


def extract(response: str) -> float | None:
    boxed = last_boxed(response)
    if boxed is not None and (v := to_number(boxed)) is not None:
        return v
    return to_number(response)


def gold_by_question() -> dict[str, float]:
    from datasets import load_dataset  # noqa: PLC0415

    ds = load_dataset("gsm8k", "main", split="test")
    return {d["question"].strip(): float(d["answer"].split("####")[-1].strip().replace(",", "")) for d in ds}


def rescore(run_dir: Path, gold: dict[str, float]) -> dict:
    rows = [json.loads(line) for line in (run_dir / "lm_eval_requests.jsonl").open()]
    correct = unmatched = boxed = 0
    per = []
    for r in rows:
        q = r["prompt"].split("Question: ", 1)[-1].split("\nPlease reason step by step", 1)[0].strip()
        g = gold.get(q)
        if g is None:
            unmatched += 1
            per.append(None)
            continue
        v = extract(r["response"])
        boxed += last_boxed(r["response"]) is not None
        ok = v is not None and abs(v - g) < 1e-6
        correct += ok
        per.append(bool(ok))
    n = len(rows) - unmatched
    return {"run": str(run_dir), "docs": len(rows), "unmatched": unmatched, "boxed_share": round(boxed / max(n, 1), 4),
            "boxed_aware_acc": round(correct / max(n, 1), 4), "per_doc": per}


def main(argv=None) -> int:
    gold = gold_by_question()
    for d in (argv or sys.argv[1:]):
        r = rescore(Path(d), gold)
        (Path(d) / "rescore_gsm8k_boxed.json").write_text(json.dumps(r) + "\n")
        print(json.dumps({k: v for k, v in r.items() if k != "per_doc"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
