"""Task classification and routing — determines execution mode for each case."""

from __future__ import annotations

from src.mh_research.config.types import DomainCase


class TaskRouter:
    """
    Classifies incoming cases and routes to the appropriate execution mode:
    - "simple_query": Quick factual lookup → direct LLM, no consensus needed
    - "standard_evaluation": Full 5-agent pipeline with consensus
    - "complex_differential": 5-agent pipeline + CAMEL-AI extended CoT
    - "edge_case": 5-agent pipeline + extended debate + forced human review

    Classification is rule-based in v1.
    Future: replace with a small trained classifier.
    """

    def classify(self, case: DomainCase) -> str:
        """
        Rule-based classification based on case complexity signals:
        - Number of comorbidities > 3 → complex_differential
        - atypical_presentation=True in structured_data → edge_case
        - Minimal data (raw_input < 200 chars) → simple_query
        - Default → standard_evaluation
        """
        structured = case.structured_data
        comorbidities = structured.get("comorbidities", [])
        atypical = structured.get("atypical_presentation", False)
        data_richness = len(case.raw_input)

        if atypical:
            return "edge_case"
        if len(comorbidities) > 3:
            return "complex_differential"
        if data_richness < 200:
            return "simple_query"
        return "standard_evaluation"

    def should_use_camel(self, task_type: str) -> bool:
        return task_type in ("complex_differential", "edge_case")

    def should_force_escalation(self, task_type: str) -> bool:
        return task_type == "edge_case"
