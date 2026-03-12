"""Unified experiment tracking — wraps mlflow and wandb."""
from __future__ import annotations

import contextlib
from typing import Any

import structlog

log = structlog.get_logger(__name__)


class ExperimentTracker:
    """Unified wrapper for mlflow and/or wandb experiment tracking.

    Configured from PipelineConfig.mlflow and PipelineConfig.wandb.
    Gracefully no-ops if packages not installed or config not set.
    """

    def __init__(self, config: "PipelineConfig"):
        self._mlflow_cfg = getattr(config, "mlflow", None) or {}
        self._wandb_cfg = getattr(config, "wandb", None) or {}
        self._experiment_name = config.experiment_name
        self._mlflow_run = None
        self._wandb_run = None
        self._mlflow_enabled = bool(self._mlflow_cfg.get("enabled", False))
        self._wandb_enabled = bool(self._wandb_cfg.get("enabled", False))

    def start_run(self, run_name: str | None = None) -> "ExperimentTracker":
        """Start tracking run. Call at start of pipeline/training/eval."""
        name = run_name or self._experiment_name

        if self._mlflow_enabled:
            try:
                import mlflow
                tracking_uri = self._mlflow_cfg.get("tracking_uri", "mlruns")
                mlflow.set_tracking_uri(tracking_uri)
                mlflow.set_experiment(self._mlflow_cfg.get("experiment_name", self._experiment_name))
                self._mlflow_run = mlflow.start_run(run_name=name)
                log.info("mlflow_run_started", run_name=name)
            except ImportError:
                log.warning("mlflow_not_installed", note="pip install mlflow")
            except Exception as e:
                log.warning("mlflow_start_failed", error=str(e))

        if self._wandb_enabled:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=self._wandb_cfg.get("project", "mh-research"),
                    name=name,
                    config={"experiment": self._experiment_name},
                    reinit=True,
                )
                log.info("wandb_run_started", run_name=name)
            except ImportError:
                log.warning("wandb_not_installed", note="pip install wandb")
            except Exception as e:
                log.warning("wandb_start_failed", error=str(e))

        return self

    def log(self, metrics: dict[str, Any], step: int | None = None) -> None:
        """Log metrics to all enabled backends."""
        if self._mlflow_enabled and self._mlflow_run:
            try:
                import mlflow
                mlflow.log_metrics(
                    {k: v for k, v in metrics.items() if isinstance(v, (int, float))},
                    step=step,
                )
            except Exception as e:
                log.warning("mlflow_log_failed", error=str(e))

        if self._wandb_enabled and self._wandb_run:
            try:
                import wandb
                wandb.log(metrics, step=step)
            except Exception as e:
                log.warning("wandb_log_failed", error=str(e))

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters/config."""
        if self._mlflow_enabled and self._mlflow_run:
            try:
                import mlflow
                mlflow.log_params({k: str(v) for k, v in params.items()})
            except Exception as e:
                log.warning("mlflow_log_params_failed", error=str(e))

        if self._wandb_enabled and self._wandb_run:
            try:
                import wandb
                wandb.config.update(params)
            except Exception as e:
                log.warning("wandb_log_params_failed", error=str(e))

    def finish(self) -> None:
        """End the tracking run."""
        if self._mlflow_enabled and self._mlflow_run:
            try:
                import mlflow
                mlflow.end_run()
            except Exception:
                pass

        if self._wandb_enabled and self._wandb_run:
            try:
                import wandb
                wandb.finish()
            except Exception:
                pass

    @contextlib.contextmanager
    def run_context(self, run_name: str | None = None):
        """Context manager for a tracking run."""
        self.start_run(run_name)
        try:
            yield self
        finally:
            self.finish()
