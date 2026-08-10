"""Shared policy for training steps that cannot run.

Every trainer used to catch ImportError (or any Exception) and return a
``FineTuneJob(status="stub")`` -- an object type-indistinguishable from a real job.
``TrainingPipeline`` then filtered on ``status == "succeeded"``, so stubs vanished
silently and a long training run with missing dependencies or bad inputs reported
success having trained nothing. That is the most expensive possible failure mode: it
costs a full run and is invisible until someone inspects the adapters.

The rule now: a training step that cannot run raises, unless the caller explicitly
opts into stubs by passing ``allow_stub=True``. Mock mode is the legitimate opt-in --
it is a simulation and is not expected to train anything.
"""

from __future__ import annotations

import structlog

from src.mh_research.config.types import FineTuneJob

logger = structlog.get_logger()

#: Statuses that do NOT represent a trained model. Callers reporting on a run should
#: treat every one of these as a failure to train, not merely as "not succeeded".
NOT_TRAINED_STATUSES = frozenset(
    {"stub", "failed", "not_available", "unavailable", "misconfigured", "pending"}
)


class TrainingUnavailableError(RuntimeError):
    """A training step could not run: missing dependency, bad input, or no provider.

    Raised instead of returning a stub job so the failure reaches the caller rather
    than being averaged into a results table.
    """


def job_trained(job: FineTuneJob) -> bool:
    """True only when this job actually produced a trained model."""
    return job.status == "succeeded"


def stub_or_raise(
    *,
    allow_stub: bool,
    reason: str,
    job_id: str,
    model_name: str,
    adapter_path: str | None = None,
    cause: Exception | None = None,
) -> FineTuneJob:
    """Return a clearly-marked stub job, or raise if stubs were not opted into.

    ``reason`` should say what was missing and how to fix it -- it becomes both the
    exception message and the job's error field, so a stub carries its explanation
    into any downstream report.
    """
    if not allow_stub:
        raise TrainingUnavailableError(reason) from cause

    logger.warning(
        "training_step_stubbed",
        job_id=job_id,
        model=model_name,
        reason=reason,
        note="allow_stub=True, so this run trained nothing for this step.",
    )
    return FineTuneJob(
        job_id=job_id,
        model_name=model_name,
        status="stub",
        adapter_path=adapter_path,
        error=reason,
    )
