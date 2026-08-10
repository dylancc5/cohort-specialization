"""Statistical reporting utilities for whitepaper-quality metric analysis.

All functions are pure (no side effects, no LLM calls).
scipy is used when available; falls back to pure-Python approximations otherwise.

Provides:
- bootstrap_ci: confidence intervals via bootstrap resampling
- paired_t_test: parametric significance test for paired samples
- cohens_d: effect size
- wilcoxon_test: non-parametric significance test
- generate_statistical_report: top-level function consuming a ComparisonReport
"""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from src.mh_research.evaluation.harness import ComparisonReport
    from src.mh_research.evaluation.metrics import MetricsResult


# ---------------------------------------------------------------------------
# Pydantic output models
# ---------------------------------------------------------------------------

class MetricStats(BaseModel):
    """Descriptive statistics + bootstrap CI for one metric over N cases."""

    mean: float
    std: float
    ci_lower: float
    ci_upper: float


class SystemComparison(BaseModel):
    """Pairwise statistical comparison between two systems on one metric."""

    baseline: str    # system being compared against
    target: str      # system whose report this belongs to
    metric: str
    p_value: float
    cohens_d: float
    significant: bool  # p < alpha


class StatisticalReport(BaseModel):
    """Full statistical summary for one system."""

    system: str
    n_cases: int
    metric_stats: dict[str, MetricStats]   # metric_name → stats
    comparisons: list[SystemComparison]    # vs every other system on overall_score


# ---------------------------------------------------------------------------
# Core statistical functions
# ---------------------------------------------------------------------------

def bootstrap_ci(
    scores: list[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute a bootstrap confidence interval for the mean of scores.

    Returns (lower, upper) bounds.
    Uses scipy.stats.bootstrap when available; falls back to manual resampling.
    """
    if len(scores) < 2:
        v = scores[0] if scores else 0.0
        return v, v

    try:
        from scipy import stats as scipy_stats
        import numpy as np

        rng = np.random.default_rng(seed)
        data = (np.array(scores),)
        result = scipy_stats.bootstrap(
            data,
            statistic=np.mean,
            n_resamples=n_resamples,
            confidence_level=ci,
            random_state=rng,
            method="percentile",
        )
        return float(result.confidence_interval.low), float(result.confidence_interval.high)

    except ImportError:
        return _bootstrap_ci_pure(scores, n_resamples=n_resamples, ci=ci, seed=seed)


def _bootstrap_ci_pure(
    scores: list[float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Pure-Python bootstrap CI via percentile method."""
    rng = random.Random(seed)
    n = len(scores)
    means = sorted(
        sum(rng.choices(scores, k=n)) / n
        for _ in range(n_resamples)
    )
    alpha = 1.0 - ci
    lower_idx = int(math.floor(alpha / 2 * n_resamples))
    upper_idx = int(math.ceil((1 - alpha / 2) * n_resamples)) - 1
    lower_idx = max(0, lower_idx)
    upper_idx = min(n_resamples - 1, upper_idx)
    return means[lower_idx], means[upper_idx]


def paired_t_test(
    scores_a: list[float],
    scores_b: list[float],
) -> tuple[float, float]:
    """Paired t-test comparing two sets of per-case scores.

    Returns (t_statistic, p_value).
    Uses scipy.stats.ttest_rel when available; falls back to manual computation.
    Requires equal-length inputs with at least 2 elements.
    """
    if len(scores_a) < 2 or len(scores_a) != len(scores_b):
        return 0.0, 1.0

    try:
        from scipy import stats as scipy_stats
        import math as _math
        result = scipy_stats.ttest_rel(scores_a, scores_b)
        t_val = float(result.statistic)
        p_val = float(result.pvalue)
        # scipy returns nan when all differences are 0 (undefined t-stat)
        if _math.isnan(t_val) or _math.isnan(p_val):
            return 0.0, 1.0
        return t_val, p_val
    except ImportError:
        return _paired_t_test_pure(scores_a, scores_b)


def _paired_t_test_pure(
    scores_a: list[float],
    scores_b: list[float],
) -> tuple[float, float]:
    """Manual paired t-test using the t-distribution CDF approximation."""
    n = len(scores_a)
    diffs = [a - b for a, b in zip(scores_a, scores_b)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(var_d / n)
    if se == 0.0:
        if mean_d == 0.0:
            return 0.0, 1.0
        # Zero variance but a nonzero, perfectly consistent difference:
        # true t-stat is unbounded, not zero. Use a large finite sentinel
        # so it stays usable in downstream reports.
        return math.copysign(1e6, mean_d), 0.0
    t_stat = mean_d / se
    # Two-tailed p-value via incomplete beta approximation (df = n-1)
    p_value = _t_dist_two_tailed_p(t_stat, df=n - 1)
    return t_stat, p_value


def cohens_d(
    scores_a: list[float],
    scores_b: list[float],
) -> float:
    """Cohen's d effect size (pooled standard deviation).

    Positive d means scores_a > scores_b.
    Returns 0.0 if pooled std is zero.
    """
    if not scores_a or not scores_b:
        return 0.0

    n_a, n_b = len(scores_a), len(scores_b)
    mean_a = sum(scores_a) / n_a
    mean_b = sum(scores_b) / n_b

    var_a = sum((x - mean_a) ** 2 for x in scores_a) / n_a if n_a > 1 else 0.0
    var_b = sum((x - mean_b) ** 2 for x in scores_b) / n_b if n_b > 1 else 0.0
    pooled_std = math.sqrt((var_a + var_b) / 2)

    if pooled_std == 0.0:
        return 0.0
    return (mean_a - mean_b) / pooled_std


def wilcoxon_test(
    scores_a: list[float],
    scores_b: list[float],
) -> tuple[float, float]:
    """Wilcoxon signed-rank test (non-parametric).

    Returns (statistic, p_value).
    Uses scipy.stats.wilcoxon when available; returns (0.0, 1.0) as fallback
    since a reliable pure-Python implementation requires ranking.
    """
    if len(scores_a) < 2 or len(scores_a) != len(scores_b):
        return 0.0, 1.0

    try:
        from scipy import stats as scipy_stats
        result = scipy_stats.wilcoxon(scores_a, scores_b, alternative="two-sided")
        return float(result.statistic), float(result.pvalue)
    except ImportError:
        return 0.0, 1.0
    except ValueError:
        # All differences are zero
        return 0.0, 1.0


# ---------------------------------------------------------------------------
# Top-level report generator
# ---------------------------------------------------------------------------

def generate_statistical_report(
    report: "ComparisonReport",
    alpha: float = 0.05,
    n_resamples: int = 2000,
) -> list["StatisticalReport"]:
    """Generate one StatisticalReport per system in a ComparisonReport.

    For each system:
    - Bootstrap CI for every metric across all cases.
    - Pairwise paired t-test + Cohen's d on overall_score vs every other system.

    Comparisons require >= 2 cases per system; returns empty list for that
    system if fewer cases are available.
    """
    from src.mh_research.evaluation.metrics import MetricsResult

    metric_names = list(MetricsResult.model_fields.keys())
    stat_reports: list[StatisticalReport] = []

    for system, metrics_list in report.results.items():
        n = len(metrics_list)

        # Per-metric bootstrap CI
        metric_stats: dict[str, MetricStats] = {}
        for metric in metric_names:
            # Metrics that do not apply to a system (consensus stability for a
            # single-shot baseline) come through as None. Drop them rather than
            # coercing to 0.0, which would drag that system's mean down for a
            # measurement it was never eligible for.
            scores = [v for v in (getattr(m, metric) for m in metrics_list) if v is not None]
            if not scores:
                continue
            n_scores = len(scores)
            mean = sum(scores) / n_scores
            std = (
                math.sqrt(sum((s - mean) ** 2 for s in scores) / n_scores)
                if n_scores > 1
                else 0.0
            )
            ci_lower, ci_upper = bootstrap_ci(scores, n_resamples=n_resamples)
            metric_stats[metric] = MetricStats(
                mean=mean,
                std=std,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
            )

        # Pairwise comparisons on overall_score
        comparisons: list[SystemComparison] = []
        if n >= 2:
            system_scores = [m.overall_score for m in metrics_list]
            for other_system, other_metrics in report.results.items():
                if other_system == system or len(other_metrics) != n:
                    continue
                other_scores = [m.overall_score for m in other_metrics]
                _, p_val = paired_t_test(system_scores, other_scores)
                d = cohens_d(system_scores, other_scores)
                comparisons.append(SystemComparison(
                    baseline=other_system,
                    target=system,
                    metric="overall_score",
                    p_value=p_val,
                    cohens_d=d,
                    significant=p_val < alpha,
                ))

        stat_reports.append(StatisticalReport(
            system=system,
            n_cases=n,
            metric_stats=metric_stats,
            comparisons=comparisons,
        ))

    return stat_reports


# ---------------------------------------------------------------------------
# Internal math helpers
# ---------------------------------------------------------------------------

def _t_dist_two_tailed_p(t: float, df: int) -> float:
    """Two-tailed p-value for t-distribution via regularized incomplete beta.

    Uses the identity: P(|T| > |t|) = I(df/(df+t^2), df/2, 1/2)
    where I is the regularized incomplete beta function.
    Falls back to normal approximation for df > 30.
    """
    t_abs = abs(t)
    if df <= 0:
        return 1.0
    if df > 30:
        # Normal approximation
        z = t_abs
        p_one_tail = 0.5 * math.erfc(z / math.sqrt(2))
        return min(1.0, 2 * p_one_tail)

    # Exact via regularized incomplete beta
    x = df / (df + t_abs ** 2)
    p = _regularized_incomplete_beta(x, df / 2, 0.5)
    return min(1.0, p)


def _regularized_incomplete_beta(x: float, a: float, b: float, max_iter: int = 200) -> float:
    """Regularized incomplete beta function I_x(a, b) via continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(math.log(x) * a + math.log(1 - x) * b - lbeta) / a

    # Lentz's method for the continued fraction
    f = 1.0
    c = 1.0
    d = 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / d if abs(d) > 1e-30 else 1e30
    f = d
    for m in range(1, max_iter + 1):
        # Even step
        num = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
        d = 1.0 + num * d
        c = 1.0 + num / c
        d = 1.0 / d if abs(d) > 1e-30 else 1e30
        c = c if abs(c) > 1e-30 else 1e30
        f *= c * d
        # Odd step
        num = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + num * d
        c = 1.0 + num / c
        d = 1.0 / d if abs(d) > 1e-30 else 1e30
        c = c if abs(c) > 1e-30 else 1e30
        delta = c * d
        f *= delta
        if abs(delta - 1.0) < 1e-8:
            break

    return front * f
