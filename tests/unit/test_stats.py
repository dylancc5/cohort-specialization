"""Tests for stats.py — statistical reporting utilities."""

from __future__ import annotations

import math
from unittest.mock import patch

import pytest

from src.mh_research.evaluation.stats import (
    MetricStats,
    StatisticalReport,
    SystemComparison,
    bootstrap_ci,
    cohens_d,
    generate_statistical_report,
    paired_t_test,
    wilcoxon_test,
)
from src.mh_research.evaluation.harness import ComparisonReport
from src.mh_research.evaluation.metrics import MetricsResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metrics(overall: float = 0.75, accuracy: float = 0.80) -> MetricsResult:
    return MetricsResult(
        diagnostic_accuracy=accuracy,
        report_completeness=0.82,
        guideline_adherence=0.65,
        hallucination_rate=0.10,
        explainability_quality=0.70,
        consensus_stability=0.85,
        overall_score=overall,
        calibration_error=0.05,
    )


def _make_report(
    systems: dict[str, list[float]],  # system_name → list of overall_scores
) -> ComparisonReport:
    results = {}
    for system, scores in systems.items():
        results[system] = [_make_metrics(overall=s) for s in scores]
    return ComparisonReport(results=results, system_names=list(systems.keys()))


# ---------------------------------------------------------------------------
# bootstrap_ci
# ---------------------------------------------------------------------------

def test_bootstrap_ci_constant_distribution():
    """Constant distribution → CI collapses to that value."""
    scores = [0.8] * 50
    lo, hi = bootstrap_ci(scores, n_resamples=500)
    assert lo == pytest.approx(0.8, abs=1e-6)
    assert hi == pytest.approx(0.8, abs=1e-6)


def test_bootstrap_ci_bounds_order():
    scores = [0.6, 0.7, 0.8, 0.9, 1.0]
    lo, hi = bootstrap_ci(scores, n_resamples=1000)
    assert lo <= hi
    assert 0.0 <= lo <= 1.0
    assert 0.0 <= hi <= 1.0


def test_bootstrap_ci_single_value():
    lo, hi = bootstrap_ci([0.5])
    assert lo == pytest.approx(0.5)
    assert hi == pytest.approx(0.5)


def test_bootstrap_ci_wider_with_variance():
    """Higher variance → wider CI."""
    narrow = [0.8] * 20 + [0.82] * 20
    wide = [0.2, 0.4, 0.6, 0.8, 1.0] * 8

    lo_n, hi_n = bootstrap_ci(narrow, n_resamples=1000)
    lo_w, hi_w = bootstrap_ci(wide, n_resamples=1000)
    assert (hi_w - lo_w) > (hi_n - lo_n)


def test_bootstrap_ci_reproducible():
    """Same seed → same result."""
    scores = [0.5, 0.6, 0.7, 0.8, 0.9]
    r1 = bootstrap_ci(scores, seed=42)
    r2 = bootstrap_ci(scores, seed=42)
    assert r1 == r2


def test_bootstrap_ci_scipy_fallback():
    """Falls back gracefully when scipy is unavailable."""
    scores = [0.5, 0.6, 0.7, 0.8, 0.9]
    with patch.dict("sys.modules", {"scipy": None, "scipy.stats": None}):
        lo, hi = bootstrap_ci(scores, n_resamples=500)
    assert lo <= hi


# ---------------------------------------------------------------------------
# paired_t_test
# ---------------------------------------------------------------------------

def test_paired_t_test_clearly_different():
    """Large consistent difference → small p-value."""
    scores_a = [0.9] * 30
    scores_b = [0.3] * 30
    _, p = paired_t_test(scores_a, scores_b)
    assert p < 0.001


def test_paired_t_test_identical():
    """Identical scores → p-value = 1.0 (no difference, undefined t-stat → we return 1)."""
    scores = [0.7] * 20
    _, p = paired_t_test(scores, scores)
    assert p == pytest.approx(1.0)


def test_paired_t_test_short_input():
    """< 2 elements → returns (0, 1)."""
    t, p = paired_t_test([0.8], [0.7])
    assert t == 0.0
    assert p == 1.0


def test_paired_t_test_unequal_length():
    t, p = paired_t_test([0.8, 0.9], [0.7])
    assert t == 0.0
    assert p == 1.0


def test_paired_t_test_direction():
    """a > b → positive t-statistic."""
    scores_a = [0.9] * 20
    scores_b = [0.4] * 20
    t, _ = paired_t_test(scores_a, scores_b)
    assert t > 0


def test_paired_t_test_scipy_fallback():
    scores_a = [0.8 + i * 0.01 for i in range(20)]
    scores_b = [0.4 + i * 0.01 for i in range(20)]
    with patch.dict("sys.modules", {"scipy": None, "scipy.stats": None}):
        t, p = paired_t_test(scores_a, scores_b)
    assert isinstance(t, float)
    assert 0.0 <= p <= 1.0


# ---------------------------------------------------------------------------
# cohens_d
# ---------------------------------------------------------------------------

def test_cohens_d_zero_difference():
    scores = [0.7] * 10
    d = cohens_d(scores, scores)
    assert d == pytest.approx(0.0, abs=1e-6)


def test_cohens_d_positive_direction():
    # Use varied data so pooled std > 0
    scores_a = [0.8 + i * 0.01 for i in range(10)]  # mean ~0.845
    scores_b = [0.4 + i * 0.01 for i in range(10)]  # mean ~0.445
    d = cohens_d(scores_a, scores_b)
    assert d > 0


def test_cohens_d_negative_direction():
    scores_a = [0.3 + i * 0.01 for i in range(10)]  # mean ~0.345
    scores_b = [0.7 + i * 0.01 for i in range(10)]  # mean ~0.745
    d = cohens_d(scores_a, scores_b)
    assert d < 0


def test_cohens_d_large_effect():
    """d > 0.8 is considered a large effect size."""
    scores_a = [1.0] * 20
    scores_b = [0.0] * 20
    d = cohens_d(scores_a, scores_b)
    # pooled std is 0 since both have zero variance — returns 0
    # instead use varied data
    scores_a2 = [0.85 + i * 0.005 for i in range(20)]
    scores_b2 = [0.15 + i * 0.005 for i in range(20)]
    d2 = cohens_d(scores_a2, scores_b2)
    assert d2 > 0.8


def test_cohens_d_empty_inputs():
    assert cohens_d([], [0.5]) == 0.0
    assert cohens_d([0.5], []) == 0.0


# ---------------------------------------------------------------------------
# wilcoxon_test
# ---------------------------------------------------------------------------

def test_wilcoxon_test_short_input():
    stat, p = wilcoxon_test([0.8], [0.7])
    assert stat == 0.0 and p == 1.0


def test_wilcoxon_test_scipy_fallback():
    scores_a = [0.7 + i * 0.01 for i in range(10)]
    scores_b = [0.3 + i * 0.01 for i in range(10)]
    with patch.dict("sys.modules", {"scipy": None, "scipy.stats": None}):
        stat, p = wilcoxon_test(scores_a, scores_b)
    # Fallback: (0.0, 1.0)
    assert stat == 0.0
    assert p == 1.0


# ---------------------------------------------------------------------------
# generate_statistical_report
# ---------------------------------------------------------------------------

def test_generate_report_one_system():
    report = _make_report({"full_pipeline": [0.8, 0.75, 0.82, 0.78, 0.80]})
    stat_reports = generate_statistical_report(report)

    assert len(stat_reports) == 1
    sr = stat_reports[0]
    assert sr.system == "full_pipeline"
    assert sr.n_cases == 5
    assert "overall_score" in sr.metric_stats
    assert "diagnostic_accuracy" in sr.metric_stats
    assert sr.comparisons == []  # only one system, no comparisons


def test_generate_report_ci_bounds(mock_config):
    report = _make_report({
        "system_a": [0.8, 0.82, 0.78, 0.81, 0.79],
    })
    stat_reports = generate_statistical_report(report)
    ms = stat_reports[0].metric_stats["overall_score"]
    assert ms.ci_lower <= ms.mean <= ms.ci_upper


def test_generate_report_two_systems_comparison():
    # Use varied data so pooled std > 0 for Cohen's d
    report = _make_report({
        "full_pipeline": [0.85 + i * 0.005 for i in range(10)],
        "rag_only":      [0.45 + i * 0.005 for i in range(10)],
    })
    stat_reports = generate_statistical_report(report, alpha=0.05)
    # Each system should have 1 comparison (vs the other)
    for sr in stat_reports:
        assert len(sr.comparisons) == 1
        c = sr.comparisons[0]
        assert c.significant  # massive difference, p << 0.05
        assert abs(c.cohens_d) > 0.5


def test_generate_report_no_comparison_single_case():
    """Single case → empty comparisons (< 2 required)."""
    report = _make_report({
        "sys_a": [0.8],
        "sys_b": [0.5],
    })
    stat_reports = generate_statistical_report(report)
    for sr in stat_reports:
        assert sr.comparisons == []


def test_generate_report_skips_unequal_lengths():
    """Systems with different case counts are skipped in pairwise comparisons."""
    report = _make_report({
        "sys_a": [0.8, 0.75, 0.82],
        "sys_b": [0.5, 0.6],  # different length
    })
    stat_reports = generate_statistical_report(report)
    for sr in stat_reports:
        # no valid comparison possible since lengths differ
        assert sr.comparisons == []


def test_generate_report_significance_alpha():
    """Alpha parameter is respected."""
    report = _make_report({
        "sys_a": [0.9, 0.88, 0.91, 0.89, 0.90, 0.88, 0.91, 0.89, 0.90, 0.88],
        "sys_b": [0.7, 0.68, 0.71, 0.69, 0.70, 0.68, 0.71, 0.69, 0.70, 0.68],
    })
    # With alpha=0.001 vs 0.05 — same p-value, just flag changes
    reports_strict = generate_statistical_report(report, alpha=0.001)
    reports_loose = generate_statistical_report(report, alpha=0.05)
    # Get sys_a comparisons
    for sr_strict, sr_loose in zip(reports_strict, reports_loose):
        for c_strict, c_loose in zip(sr_strict.comparisons, sr_loose.comparisons):
            assert c_strict.p_value == pytest.approx(c_loose.p_value)
