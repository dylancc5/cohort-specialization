"""Abstract base class for all evaluation baselines."""
from __future__ import annotations

from abc import ABC, abstractmethod

from src.mh_research.config.types import DomainCase, PipelineOutput


class BaseBaseline(ABC):
    """Interface for a single baseline system to compare against the pipeline.

    Each baseline produces a :class:`PipelineOutput` for a given case so that
    the same :func:`compute_all_metrics` function can score it.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this baseline (used as dict key in comparison)."""

    @abstractmethod
    async def run(self, case: DomainCase) -> PipelineOutput:
        """Run this baseline on a single DomainCase and return a PipelineOutput.

        The PipelineOutput's consensus field can use stub values — baselines
        only need to populate report, confidence, and case_id for metric
        computation.
        """
