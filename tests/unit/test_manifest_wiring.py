"""Real experiment runs must emit a reproducibility manifest.

ManifestBuilder captures run_id, git commit, config snapshot, model versions, sha256
dataset hashes and per-case records -- but was reachable only from scripts/demo.py and
its own unit test. None of run_evaluation / run_benchmark / run_ablation built one, and
run_ablation persisted nothing at all: it printed the sweep to stdout and discarded it.
"""

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _run(script: str, *args: str) -> str:
    result = subprocess.run(
        [sys.executable, str(REPO / "scripts" / script), *args],
        capture_output=True, text=True, cwd=REPO, timeout=900,
    )
    assert result.returncode == 0, result.stderr[-2000:]
    return result.stdout


def test_ablation_persists_results_and_manifest(tmp_path):
    out = tmp_path / "abl"
    _run("run_ablation.py", "--mock", "--output-dir", str(out), "--seed", "7")

    results = list(out.glob("ablation_*.json"))
    manifests = list(out.glob("manifest_*.json"))
    sidecars = list(out.glob("manifest_*.sha256"))
    assert results and manifests and sidecars

    payload = json.loads(results[0].read_text())
    assert payload["seed"] == 7
    assert len(payload["results"]) == 8  # the eight default sweep arms

    # Cost must be recorded per arm and must differentiate them, which is the
    # entire point of a cost-vs-quality sweep.
    totals = {r["config_name"]: r["cost"]["total_tokens"] for r in payload["results"]}
    assert all(v > 0 for v in totals.values())
    assert len(set(totals.values())) > 1

    manifest = json.loads(manifests[0].read_text())
    assert manifest["seed"] == 7
    assert manifest["ablation_name"] == "default_sweep"
    assert manifest["git_commit"] != "unknown"
    assert manifest["dataset_hashes"]


def test_benchmark_manifest_records_tokens_and_cases(tmp_path):
    out = tmp_path / "bench"
    _run("run_benchmark.py", "--mock", "--output-dir", str(out), "--seed", "5")

    manifest = json.loads(next(out.glob("manifest_*.json")).read_text())
    assert manifest["seed"] == 5
    assert manifest["total_cases"] >= 1
    # Depends on the cost/token wiring; a zero here means that regressed.
    assert manifest["total_tokens"] > 0
    assert manifest["per_case_records"]

    results = json.loads(next(out.glob("benchmark_*.json")).read_text())
    assert results["cost"]["total_tokens"] > 0
    assert results["cost"]["num_calls"] > 0
