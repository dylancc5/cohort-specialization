"""Evaluation harness, baselines, benchmarks, and metrics for mh_research."""

from src.mh_research.evaluation.metrics import (
    MetricsResult,
    compute_all_metrics,
    diagnostic_accuracy,
    report_completeness,
    guideline_adherence,
    hallucination_rate,
    explainability_quality,
    consensus_stability,
)
from src.mh_research.evaluation.harness import EvaluationHarness, ComparisonReport
from src.mh_research.evaluation.reporter import ResultsReporter

__all__ = [
    "MetricsResult",
    "compute_all_metrics",
    "diagnostic_accuracy",
    "report_completeness",
    "guideline_adherence",
    "hallucination_rate",
    "explainability_quality",
    "consensus_stability",
    "EvaluationHarness",
    "ComparisonReport",
    "ResultsReporter",
]
