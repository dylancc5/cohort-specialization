"""Tests for APIAlignmentTrainer — all mocked, no real API calls."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.mh_research.training.api_alignment import APIAlignmentTrainer
from src.mh_research.training.reward_modeling import PreferenceDataset, PreferencePair


@pytest.fixture
def sample_dataset():
    pairs = [
        PreferencePair(
            case_id="c1",
            prompt="Patient has TBI. What is the diagnosis?",
            chosen="Mild NCD (DSM-5 331.83) following mild TBI.",
            rejected="Normal cognitive function.",
            chosen_score=0.9,
            rejected_score=0.2,
        ),
        PreferencePair(
            case_id="c2",
            prompt="WMI=85, PSI=80. Interpret scores.",
            chosen="Working memory and processing speed deficits consistent with post-TBI.",
            rejected="Scores are within normal limits.",
            chosen_score=0.85,
            rejected_score=0.15,
        ),
    ]
    return PreferenceDataset(pairs=pairs, domain="neuropsychology")


@pytest.fixture
def trainer(tmp_path):
    return APIAlignmentTrainer(output_dir=str(tmp_path / "alignment"))


def test_train_openai_success(trainer, sample_dataset):
    """train_openai returns FineTuneJob(status='pending') on success."""
    mock_file = MagicMock()
    mock_file.id = "file-abc123"
    mock_job = MagicMock()
    mock_job.id = "ftjob-xyz789"

    mock_client = MagicMock()
    mock_client.files.create.return_value = mock_file
    mock_client.fine_tuning.jobs.create.return_value = mock_job

    with patch("openai.OpenAI", return_value=mock_client):
        job = trainer.train_openai("gpt-4o-mini", sample_dataset, run_name="test_run")

    assert job.status == "pending"
    assert job.job_id == "ftjob-xyz789"
    assert job.model_name == "gpt-4o-mini"
    mock_client.files.create.assert_called_once()
    mock_client.fine_tuning.jobs.create.assert_called_once()


def test_train_openai_import_error(trainer, sample_dataset):
    """train_openai returns stub job when openai library not installed."""
    with patch.dict("sys.modules", {"openai": None}):
        job = trainer.train_openai("gpt-4o-mini", sample_dataset, run_name="test_run")

    assert job.status == "stub"
    assert "openai" in job.job_id


def test_train_anthropic_returns_stub(trainer, sample_dataset):
    """train_anthropic always returns a stub (enterprise access required)."""
    job = trainer.train_anthropic("claude-3-opus", sample_dataset, run_name="test_run")
    assert job.status == "stub"
    assert "anthropic" in job.job_id
    assert job.model_name == "claude-3-opus"


def test_openai_jsonl_format(trainer, sample_dataset, tmp_path):
    """_write_openai_jsonl produces records with the expected keys."""
    out_path = tmp_path / "test.jsonl"
    trainer._write_openai_jsonl(sample_dataset, out_path)

    lines = out_path.read_text().strip().splitlines()
    assert len(lines) == len(sample_dataset.pairs)

    for line in lines:
        record = json.loads(line)
        assert "input" in record
        assert "preferred_output" in record
        assert "non_preferred_output" in record
        assert isinstance(record["input"], list)
        assert isinstance(record["preferred_output"], list)
        assert isinstance(record["non_preferred_output"], list)


def test_anthropic_jsonl_format(trainer, sample_dataset, tmp_path):
    """_write_anthropic_jsonl produces records with the expected keys."""
    out_path = tmp_path / "test.jsonl"
    trainer._write_anthropic_jsonl(sample_dataset, out_path)

    lines = out_path.read_text().strip().splitlines()
    assert len(lines) == len(sample_dataset.pairs)

    for line in lines:
        record = json.loads(line)
        assert "prompt" in record
        assert "preferred" in record
        assert "non_preferred" in record
        assert record["prompt"] != ""
        assert record["preferred"] != ""
