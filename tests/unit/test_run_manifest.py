"""Tests for run_manifest.py — reproducibility bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ConsensusResult,
    PipelineOutput,
)
from src.mh_research.evaluation.metrics import MetricsResult
from src.mh_research.evaluation.run_manifest import ManifestBuilder, RunManifest, _get_git_commit


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_output(case_id: str = "TEST-001") -> PipelineOutput:
    draft = AgentDraft(
        agent_id="gpt4",
        agent_role="analytical_reasoner",
        round_number=2,
        content="Mild NCD 331.83.",
        reasoning_trace=["step1", "step2", "step3"],
        citations=["WMI=92"],
        confidence=0.88,
    )
    consensus = ConsensusResult(
        reached=True,
        agreement_score=0.90,
        rounds_taken=2,
        final_draft=draft,
        all_votes=[],
        stability_score=0.85,
        tokens_used=1234,
    )
    return PipelineOutput(
        case_id=case_id,
        domain="neuropsychology",
        report={"primary_diagnosis": "Mild NCD"},
        consensus=consensus,
        confidence=0.88,
        audit_trail_path="/tmp/audit.jsonl",
        escalated=False,
        processing_time_ms=450.0,
        total_tokens=0,  # not yet wired in runner — we use consensus.tokens_used
        total_cost_usd=0.0,
    )


def _make_metrics() -> MetricsResult:
    return MetricsResult(
        diagnostic_accuracy=0.75,
        report_completeness=0.82,
        guideline_adherence=0.65,
        hallucination_rate=0.10,
        explainability_quality=0.70,
        consensus_stability=0.85,
        overall_score=0.74,
        calibration_error=0.05,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_record_case_and_build(mock_config):
    builder = ManifestBuilder(mock_config)
    output = _make_output("CASE-A")
    metrics = _make_metrics()
    builder.record_case(output, metrics)

    manifest = builder.build()

    assert manifest.total_cases == 1
    assert manifest.total_tokens == 1234  # from consensus.tokens_used
    assert len(manifest.per_case_records) == 1

    rec = manifest.per_case_records[0]
    assert rec.case_id == "CASE-A"
    assert rec.tokens_used == 1234
    assert rec.rounds_taken == 2
    assert rec.agreement_score == pytest.approx(0.90)
    assert rec.confidence == pytest.approx(0.88)
    assert not rec.escalated

    # metrics captured
    assert "overall_score" in rec.metrics
    assert rec.metrics["overall_score"] == pytest.approx(0.74)


def test_record_case_without_metrics(mock_config):
    """manifest works even when ground truth is unavailable."""
    builder = ManifestBuilder(mock_config)
    builder.record_case(_make_output())

    manifest = builder.build()
    assert manifest.per_case_records[0].metrics == {}


def test_model_versions_captured(mock_config):
    builder = ManifestBuilder(mock_config)
    manifest = builder.build()

    # all 5 models should appear
    assert len(manifest.model_versions) == len(mock_config.models)
    for m in mock_config.models:
        assert manifest.model_versions[m.name] == m.model_id


def test_config_snapshot_is_serializable(mock_config):
    builder = ManifestBuilder(mock_config)
    manifest = builder.build()

    # must be JSON-round-trippable
    dumped = json.dumps(manifest.config_snapshot)
    restored = json.loads(dumped)
    assert restored["domain"] == mock_config.domain


def test_ablation_name(mock_config):
    builder = ManifestBuilder(mock_config)
    manifest = builder.build(ablation_name="no_adversarial")
    assert manifest.ablation_name == "no_adversarial"


def test_save_writes_json_and_sha256(tmp_path, mock_config):
    builder = ManifestBuilder(mock_config)
    builder.record_case(_make_output(), _make_metrics())
    manifest = builder.build()

    saved_path = ManifestBuilder.save(manifest, tmp_path)
    assert saved_path.exists()
    assert saved_path.suffix == ".json"

    sha_path = tmp_path / f"manifest_{manifest.run_id}.sha256"
    assert sha_path.exists()

    # Verify the sha256 sidecar matches actual file hash
    json_text = saved_path.read_text(encoding="utf-8")
    expected_hash = hashlib.sha256(json_text.encode()).hexdigest()
    sidecar_content = sha_path.read_text(encoding="utf-8")
    assert expected_hash in sidecar_content


def test_save_json_is_valid_manifest(tmp_path, mock_config):
    """Saved JSON can be reloaded as a RunManifest."""
    builder = ManifestBuilder(mock_config)
    builder.record_case(_make_output())
    manifest = builder.build()
    saved_path = ManifestBuilder.save(manifest, tmp_path)

    reloaded = RunManifest.model_validate_json(saved_path.read_text())
    assert reloaded.run_id == manifest.run_id
    assert reloaded.total_cases == manifest.total_cases


def test_dataset_hashes(tmp_path, mock_config):
    """Files passed as data_paths are sha256-hashed."""
    data_file = tmp_path / "cases.jsonl"
    data_file.write_text('{"case_id": "X"}\n', encoding="utf-8")

    builder = ManifestBuilder(mock_config)
    manifest = builder.build(data_paths=[data_file])

    assert str(data_file) in manifest.dataset_hashes
    assert len(manifest.dataset_hashes[str(data_file)]) == 64  # sha256 hex


def test_nonexistent_data_path_skipped(tmp_path, mock_config):
    builder = ManifestBuilder(mock_config)
    manifest = builder.build(data_paths=[tmp_path / "does_not_exist.json"])
    assert manifest.dataset_hashes == {}


def test_git_commit_fallback():
    """Returns 'unknown' gracefully when git is unavailable."""
    with patch("subprocess.run", side_effect=FileNotFoundError):
        commit = _get_git_commit()
    assert commit == "unknown"


def test_git_commit_bad_returncode():
    """Returns 'unknown' when git returns a non-zero exit code."""
    import subprocess
    with patch("subprocess.run") as mock_run:
        mock_run.return_value = subprocess.CompletedProcess(
            args=[], returncode=128, stdout="", stderr=""
        )
        commit = _get_git_commit()
    assert commit == "unknown"


def test_multiple_cases_total_tokens(mock_config):
    builder = ManifestBuilder(mock_config)
    builder.record_case(_make_output("C1"))  # tokens_used=1234
    builder.record_case(_make_output("C2"))  # tokens_used=1234
    manifest = builder.build()

    assert manifest.total_cases == 2
    assert manifest.total_tokens == 2468
