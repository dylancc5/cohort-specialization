"""Tests for ExperimentTracker — all mocked, no real mlflow/wandb calls."""

from __future__ import annotations

from unittest.mock import MagicMock, patch, call

import pytest

from src.mh_research.utils.experiment_tracker import ExperimentTracker


def _make_config(mlflow_enabled=False, wandb_enabled=False):
    cfg = MagicMock()
    cfg.experiment_name = "test_experiment"
    cfg.mlflow = {"enabled": mlflow_enabled, "tracking_uri": "mlruns", "experiment_name": "test"}
    cfg.wandb = {"enabled": wandb_enabled, "project": "mh-test"}
    return cfg


def test_no_op_when_disabled():
    """All methods run without error when both backends are disabled."""
    tracker = ExperimentTracker(_make_config(mlflow_enabled=False, wandb_enabled=False))
    tracker.start_run("test")
    tracker.log({"acc": 0.9, "loss": 0.1}, step=1)
    tracker.log_params({"lr": 0.001, "epochs": 3})
    tracker.finish()


def test_log_filters_non_numeric():
    """log() silently filters non-numeric values (mlflow rejects them)."""
    mock_mlflow = MagicMock()
    tracker = ExperimentTracker(_make_config(mlflow_enabled=True))
    tracker._mlflow_run = MagicMock()  # simulate active run

    with patch.dict("sys.modules", {"mlflow": mock_mlflow}):
        tracker.log({"acc": 0.9, "label": "foo", "count": 42}, step=1)

    logged = mock_mlflow.log_metrics.call_args[0][0]
    assert "acc" in logged
    assert "count" in logged
    assert "label" not in logged


def test_mlflow_import_error_does_not_crash():
    """Tracker initializes and wandb path still works when mlflow is not installed."""
    mock_wandb = MagicMock()
    tracker = ExperimentTracker(_make_config(mlflow_enabled=True, wandb_enabled=True))

    with patch.dict("sys.modules", {"mlflow": None, "wandb": mock_wandb}):
        # Should not raise even though mlflow is unavailable
        tracker.start_run("test")

    # wandb.init should still have been attempted
    mock_wandb.init.assert_called_once()


def test_run_context_manager_calls_finish():
    """run_context() calls finish() on exit even if an exception is raised."""
    tracker = ExperimentTracker(_make_config())
    finish_mock = MagicMock()
    tracker.finish = finish_mock

    with tracker.run_context("test_run"):
        pass

    finish_mock.assert_called_once()


def test_run_context_manager_calls_finish_on_exception():
    """run_context() calls finish() even when body raises."""
    tracker = ExperimentTracker(_make_config())
    finish_mock = MagicMock()
    tracker.finish = finish_mock

    with pytest.raises(ValueError):
        with tracker.run_context("test_run"):
            raise ValueError("boom")

    finish_mock.assert_called_once()


def test_log_params_smoke():
    """log_params runs without crash when backends are disabled."""
    tracker = ExperimentTracker(_make_config())
    tracker.log_params({"lr": 0.001, "epochs": 3, "batch_size": 4})
