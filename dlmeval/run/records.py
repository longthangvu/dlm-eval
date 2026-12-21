"""Per-request records and run summaries.

    <results_dir>/<run>_requests.jsonl   one record per generate() call (read by dlmeval.report.gate)
    <results_dir>/<run>_summary.json     totals and aggregate throughput, plus runner metadata
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclasses.dataclass
class GenerationResult:
    prompt: str
    response: str
    prompt_tokens: int
    generated_tokens: int
    max_new_tokens: int
    latency_s: float
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def generated_tokens_per_s(self) -> float:
        return self.generated_tokens / self.latency_s if self.latency_s > 0 else 0.0


class Recorder:
    def __init__(self, model_name: str, backend: str):
        self.model_name = model_name
        self.backend = backend
        self.records: list[dict] = []
        self.started_at = _now()
        self.load_latency_s: float | None = None

    def add(self, request_id, r: GenerationResult) -> None:
        total = r.prompt_tokens + r.generated_tokens
        self.records.append({
            "request_id": str(len(self.records) if request_id is None else request_id),
            "timestamp": _now(),
            "model_name": self.model_name,
            "backend": self.backend,
            "prompt": r.prompt,
            "response": r.response,
            "prompt_tokens": r.prompt_tokens,
            "generated_tokens": r.generated_tokens,
            "max_new_tokens": r.max_new_tokens,
            "latency_s": r.latency_s,
            "generated_tokens_per_s": r.generated_tokens_per_s,
            "total_tokens_per_s": total / r.latency_s if r.latency_s > 0 else 0.0,
            "backend_metrics": r.metrics,
        })

    def summary(self, extra: dict | None = None) -> dict:
        latency = sum(r["latency_s"] for r in self.records)
        prompt = sum(r["prompt_tokens"] for r in self.records)
        generated = sum(r["generated_tokens"] for r in self.records)
        n = len(self.records)
        return {
            "run_started_at": self.started_at,
            "run_finished_at": _now(),
            "model_name": self.model_name,
            "backend": self.backend,
            "batch_size": 1,
            "num_requests": n,
            "load_latency_s": self.load_latency_s,
            "total_elapsed_s": latency,
            "avg_latency_s": latency / n if n else 0.0,
            "total_prompt_tokens": prompt,
            "total_generated_tokens": generated,
            "aggregate_generated_tokens_per_s": generated / latency if latency > 0 else 0.0,
            "aggregate_total_tokens_per_s": (prompt + generated) / latency if latency > 0 else 0.0,
            **(extra or {}),
        }

    def write(self, results_dir: str | Path, run_name: str, extra: dict | None = None) -> dict[str, Path]:
        d = Path(results_dir)
        d.mkdir(parents=True, exist_ok=True)
        paths = {"records": d / f"{run_name}_requests.jsonl", "summary": d / f"{run_name}_summary.json"}
        with paths["records"].open("w", encoding="utf-8") as f:
            for r in self.records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        paths["summary"].write_text(json.dumps(self.summary(extra), indent=2, ensure_ascii=False) + "\n",
                                    encoding="utf-8")
        return paths


def print_result(r: GenerationResult, index: int | None = None) -> None:
    print("=" * 20)
    print(f"Request {index}" if index is not None else "Request")
    print("prompt:", r.prompt)
    print("response:", r.response)
    print(f"metrics: prompt_tokens={r.prompt_tokens} generated_tokens={r.generated_tokens} "
          f"latency_s={r.latency_s:.4f} generated_tokens_per_s={r.generated_tokens_per_s:.2f}",
          *(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.metrics.items()))
    print("=" * 20)
