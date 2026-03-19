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
from src.mh_research.evaluation.run_manifest import ManifestBuilder, RunManifest, PerCaseRecord
from src.mh_research.evaluation.stats import (
    StatisticalReport,
    MetricStats,
    SystemComparison,
    generate_statistical_report,
    bootstrap_ci,
    cohens_d,
    paired_t_test,
    wilcoxon_test,
)
from src.mh_research.evaluation.figures import FigureGenerator

__all__ = [
    # Metrics
    "MetricsResult",
    "compute_all_metrics",
    "diagnostic_accuracy",
    "report_completeness",
    "guideline_adherence",
    "hallucination_rate",
    "explainability_quality",
    "consensus_stability",
    # Harness + reporter
    "EvaluationHarness",
    "ComparisonReport",
    "ResultsReporter",
    # Manifest
    "ManifestBuilder",
    "RunManifest",
    "PerCaseRecord",
    # Statistics
    "StatisticalReport",
    "MetricStats",
    "SystemComparison",
    "generate_statistical_report",
    "bootstrap_ci",
    "cohens_d",
    "paired_t_test",
    "wilcoxon_test",
    # Figures
    "FigureGenerator",
]
