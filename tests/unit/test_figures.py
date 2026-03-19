"""Tests for figures.py — automated figure and table generation pipeline."""

from __future__ import annotations

import random
from pathlib import Path

import pytest

from src.mh_research.evaluation.ablation import AblationResult
from src.mh_research.evaluation.cost_tracker import CostReport
from src.mh_research.evaluation.figures import (
    FigureGenerator,
    ablation_result_to_dict,
    dict_to_ablation_result,
)
from src.mh_research.evaluation.harness import ComparisonReport
from src.mh_research.evaluation.metrics import MetricsResult
from src.mh_research.evaluation.stats import generate_statistical_report


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_metrics(overall: float = 0.75) -> MetricsResult:
    return MetricsResult(
        diagnostic_accuracy=overall + 0.05,
        report_completeness=overall - 0.02,
        guideline_adherence=overall - 0.10,
        hallucination_rate=0.10,
        explainability_quality=overall - 0.05,
        consensus_stability=overall + 0.03,
        overall_score=overall,
        calibration_error=0.05,
    )


def _make_report() -> ComparisonReport:
    rng = random.Random(0)
    systems = {
        "full_pipeline": [_make_metrics(0.80 + rng.gauss(0, 0.02)) for _ in range(5)],
        "rag_only":      [_make_metrics(0.60 + rng.gauss(0, 0.02)) for _ in range(5)],
        "cot_baseline":  [_make_metrics(0.55 + rng.gauss(0, 0.02)) for _ in range(5)],
    }
    return ComparisonReport(results=systems, system_names=list(systems.keys()))


def _make_ablation_results() -> list[AblationResult]:
    configs = [
        ("full_pipeline", 0.80, 50),
        ("no_adversarial", 0.72, 40),
        ("3_agents", 0.68, 30),
        ("minimal", 0.55, 8),
    ]
    results = []
    for name, score, calls in configs:
        r = AblationResult(
            config_name=name,
            metrics=[_make_metrics(score)],
            cost_report=CostReport(num_calls=calls),
        )
        r.compute_averages()
        results.append(r)
    return results


# ---------------------------------------------------------------------------
# Serialization round-trip
# ---------------------------------------------------------------------------

def test_ablation_result_round_trip():
    results = _make_ablation_results()
    for r in results:
        d = ablation_result_to_dict(r)
        restored = dict_to_ablation_result(d)
        assert restored.config_name == r.config_name
        assert restored.cost_report.num_calls == r.cost_report.num_calls
        assert restored.avg_metrics == r.avg_metrics


# ---------------------------------------------------------------------------
# main_results_table
# ---------------------------------------------------------------------------

def test_main_results_table_creates_csv(tmp_path):
    gen = FigureGenerator(tmp_path)
    report = _make_report()
    csv_path = gen.main_results_table(report)

    assert csv_path.exists()
    assert csv_path.stat().st_size > 0
    assert csv_path.name == "main_results.csv"


def test_main_results_table_creates_tex(tmp_path):
    gen = FigureGenerator(tmp_path)
    gen.main_results_table(_make_report())
    tex_path = tmp_path / "main_results.tex"
    assert tex_path.exists()


def test_main_results_table_with_stat_reports(tmp_path):
    gen = FigureGenerator(tmp_path)
    report = _make_report()
    stat_reports = generate_statistical_report(report)
    csv_path = gen.main_results_table(report, stat_reports)
    assert csv_path.exists()

    # CSV should have CI columns
    content = csv_path.read_text()
    assert "ci_lower" in content or "ci_upper" in content


# ---------------------------------------------------------------------------
# ablation_table
# ---------------------------------------------------------------------------

def test_ablation_table_creates_csv(tmp_path):
    gen = FigureGenerator(tmp_path)
    results = _make_ablation_results()
    csv_path = gen.ablation_table(results)

    assert csv_path.exists()
    assert csv_path.stat().st_size > 0
    assert csv_path.name == "ablation_table.csv"

    content = csv_path.read_text()
    assert "full_pipeline" in content
    assert "num_calls" in content


def test_ablation_table_creates_tex(tmp_path):
    gen = FigureGenerator(tmp_path)
    gen.ablation_table(_make_ablation_results())
    assert (tmp_path / "ablation_table.tex").exists()


# ---------------------------------------------------------------------------
# consensus_convergence_plot
# ---------------------------------------------------------------------------

def test_consensus_convergence_no_audit_data(tmp_path):
    """No audit files → still produces a PNG (with 'no data' message)."""
    gen = FigureGenerator(tmp_path)
    audit_dir = tmp_path / "audit_trails"
    audit_dir.mkdir()

    out_path = gen.consensus_convergence_plot(audit_dir, case_ids=["CASE-999"])
    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert out_path.name == "consensus_convergence.png"


def test_consensus_convergence_with_audit_data(tmp_path):
    """Writes synthetic JSONL audit data and plots it."""
    import json as _json
    from datetime import datetime

    audit_dir = tmp_path / "audit_trails"
    audit_dir.mkdir()

    # Write a minimal audit trail with round_end events
    case_id = "TEST-CONV"
    trail_path = audit_dir / f"audit_{case_id}_20260101T000000.jsonl"
    events = []
    for rn in range(1, 4):
        events.append({
            "event_id": f"e{rn}",
            "timestamp": datetime.utcnow().isoformat(),
            "case_id": case_id,
            "event_type": "round_end",
            "agent_id": None,
            "round_number": rn,
            "payload": {"agreement_score": 0.5 + rn * 0.15, "stability_counter": rn},
        })
    trail_path.write_text("\n".join(_json.dumps(e) for e in events) + "\n")

    gen = FigureGenerator(tmp_path)
    out_path = gen.consensus_convergence_plot(audit_dir, case_ids=[case_id])
    assert out_path.exists()
    assert out_path.stat().st_size > 0


# ---------------------------------------------------------------------------
# cost_quality_pareto
# ---------------------------------------------------------------------------

def test_cost_quality_pareto_creates_png(tmp_path):
    gen = FigureGenerator(tmp_path)
    results = _make_ablation_results()
    out_path = gen.cost_quality_pareto(results)

    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert out_path.name == "cost_quality_pareto.png"


def test_cost_quality_pareto_single_config(tmp_path):
    """Single config → no crash."""
    gen = FigureGenerator(tmp_path)
    r = AblationResult(
        config_name="only_config",
        metrics=[_make_metrics(0.75)],
        cost_report=CostReport(num_calls=10),
    )
    r.compute_averages()
    out_path = gen.cost_quality_pareto([r])
    assert out_path.exists()


# ---------------------------------------------------------------------------
# calibration_plot
# ---------------------------------------------------------------------------

def test_calibration_plot_creates_png(tmp_path):
    gen = FigureGenerator(tmp_path)
    rng = random.Random(42)
    confidences = [rng.uniform(0.4, 1.0) for _ in range(50)]
    correct = [c > 0.65 for c in confidences]

    out_path = gen.calibration_plot(confidences, correct)
    assert out_path.exists()
    assert out_path.stat().st_size > 0
    assert out_path.name == "calibration_curve.png"


def test_calibration_plot_empty_inputs(tmp_path):
    """Empty inputs → no crash."""
    gen = FigureGenerator(tmp_path)
    out_path = gen.calibration_plot([], [])
    assert out_path.exists()


# ---------------------------------------------------------------------------
# No matplotlib handle leaks
# ---------------------------------------------------------------------------

def test_no_figure_handle_leaks(tmp_path):
    """All methods close their figures (no open handles remain)."""
    import matplotlib.pyplot as plt

    gen = FigureGenerator(tmp_path)
    initial_figs = len(plt.get_fignums())

    report = _make_report()
    gen.main_results_table(report)
    gen.ablation_table(_make_ablation_results())
    gen.cost_quality_pareto(_make_ablation_results())
    gen.calibration_plot([0.6, 0.7, 0.8, 0.9], [True, True, True, True])
    gen.consensus_convergence_plot(tmp_path / "empty_audit", [])

    assert len(plt.get_fignums()) == initial_figs


# ---------------------------------------------------------------------------
# generate_figures.py CLI mock mode
# ---------------------------------------------------------------------------

def test_generate_figures_cli_mock(tmp_path):
    """CLI --mock mode generates files without errors."""
    from click.testing import CliRunner
    from scripts.generate_figures import main

    runner = CliRunner()
    result = runner.invoke(main, ["--mock", "--output-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    # At minimum, main_results CSV should exist
    assert (tmp_path / "main_results.csv").exists()
