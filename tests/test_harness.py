"""CPU-only checks of the harness pieces that every model port relies on.

    pytest tests      # after sourcing env.local.sh
"""

import json

import numpy as np
import pytest

from dlmeval import artifact
from dlmeval.report import gate
from dlmeval.run.records import GenerationResult, Recorder


def test_bf16_params_round_trip(tmp_path):
    torch = pytest.importorskip("torch")
    t = torch.randn(4, 8, dtype=torch.bfloat16)
    arr = artifact.to_numpy(t, "bfloat16")
    assert arr.dtype == np.uint16
    np.savez(tmp_path / artifact.PARAMS, arr)
    (p,) = artifact.load_params(tmp_path, "bfloat16", artifact.device("cpu"))
    back = torch.from_numpy(p.numpy().view(np.int16)).view(torch.bfloat16)  # TVM returns the raw bits
    assert torch.equal(back, t)


def test_recorder_schema_matches_gate(tmp_path):
    """The gate reads request_id / prompt / response / generated_tokens and the summary's tok/s."""
    rec = Recorder("m", "tvm")
    rec.add(0, GenerationResult("p0", "r0", 3, 5, 16, 0.5))
    rec.add(1, GenerationResult("p1", "r1", 4, 6, 16, 0.5))
    rec.write(tmp_path, "lm_eval")
    rows = [json.loads(line) for line in (tmp_path / "lm_eval_requests.jsonl").read_text().splitlines()]
    assert [r["request_id"] for r in rows] == ["0", "1"]
    assert {"prompt", "response", "generated_tokens", "backend_metrics"} <= set(rows[0])
    summary = json.loads((tmp_path / "lm_eval_summary.json").read_text())
    assert summary["aggregate_generated_tokens_per_s"] == pytest.approx(11.0)
    report = gate.gsm8k_identical(tmp_path, tmp_path)
    assert report["pass"] and report["identical"] == 2


def test_mcnemar_exact():
    assert gate.mcnemar_p(0, 0) == 1.0
    assert gate.mcnemar_p(5, 5) == 1.0
    assert gate.mcnemar_p(10, 0) == pytest.approx(2 / 2**10)


def _mmlu_run(d, lls):
    out = d / "lm_eval_results.json"
    out.mkdir(parents=True)
    with (out / "samples_mmlu_x_2026-01-01T00-00-00.jsonl").open("w") as f:
        for i, ll in enumerate(lls):
            f.write(json.dumps({"doc_id": i, "resps": [[[str(v), False]] for v in ll]}) + "\n")


def test_mmlu_rounding(tmp_path):
    ref = [[-1.0, -2.0, -3.0, -4.0]] * 40
    near = [[-1.01, -2.0, -3.0, -4.0]] * 40
    flipped = [[-2.5, -2.0, -3.0, -4.0]] * 2 + near[2:]
    _mmlu_run(tmp_path / "ref", ref)
    _mmlu_run(tmp_path / "near", near)
    _mmlu_run(tmp_path / "flip", flipped)
    assert gate.mmlu_rounding(tmp_path / "near", tmp_path / "ref", 97.5, 0.035)["pass"]
    report = gate.mmlu_rounding(tmp_path / "flip", tmp_path / "ref", 97.5, 0.035)
    assert not report["pass"] and report["choice_agree_pct"] == 95.0


def test_sha256_drops_cache(tmp_path):
    import hashlib

    from dlmeval import artifact

    (tmp_path / "artifacts" / "a").mkdir(parents=True)
    f = tmp_path / "artifacts" / "a" / "params.npz"
    f.write_bytes(b"x" * 4096)
    good = hashlib.sha256(f.read_bytes()).hexdigest()
    assert artifact.sha256(f) == good
    artifact.drop_page_cache(f)  # safe to repeat
