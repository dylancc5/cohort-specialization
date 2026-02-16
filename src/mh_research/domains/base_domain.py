"""Abstract base class for all domain configurations."""

from abc import ABC, abstractmethod
from typing import Any


class BaseDomain(ABC):
    """Abstract base for domain configurations."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def report_model(self) -> type: ...

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the domain expert system prompt used by all specialist agents."""

    @abstractmethod
    def get_evaluation_criteria(self) -> dict[str, Any]:
        """Return dict of metric_name -> evaluation function or description."""

    @abstractmethod
    def validate_report(self, report: dict) -> tuple[bool, list[str]]:
        """Validate a report dict. Returns (is_valid, list_of_errors)."""

    def get_escalation_guidance(self) -> str:
        """Domain-specific guidance for human reviewers on escalated cases."""
        return "Please review the attached case and agent debate transcripts."
