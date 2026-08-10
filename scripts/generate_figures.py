#!/usr/bin/env python3
"""Offline figure and table generation from saved evaluation artifacts.

Loads JSON artifacts produced by ResultsReporter.save() and an ablation run,
then generates all publication-ready figures and tables.

Usage:
    # From saved artifacts:
    python scripts/generate_figures.py \\
        --results results/eval.json \\
        --ablation results/ablation.json \\
        --audit-dir data/audit_trails/ \\
        --output-dir results/figures/

    # Synthetic mock data (for testing the pipeline without a real run):
    python scripts/generate_figures.py --mock --output-dir /tmp/figs
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))


@click.command()
@click.option("--results", default=None, type=click.Path(), help="Path to eval JSON from ResultsReporter.save()")
@click.option("--ablation", default=None, type=click.Path(), help="Path to ablation JSON")
@click.option("--audit-dir", default="data/audit_trails", show_default=True, type=click.Path(), help="Audit trail directory")
@click.option("--output-dir", default="results/figures", show_default=True, type=click.Path(), help="Output directory for figures")
@click.option("--mock", is_flag=True, default=False, help="Generate from synthetic mock data")
def main(results, ablation, audit_dir, output_dir, mock):
    """Generate whitepaper figures and tables from evaluation artifacts."""
    from src.mh_research.evaluation.figures import FigureGenerator, dict_to_ablation_result
    from src.mh_research.evaluation.harness import ComparisonReport
    from src.mh_research.evaluation.metrics import MetricsResult
    from src.mh_research.evaluation.stats import generate_statistical_report

    out = Path(output_dir)
    gen = FigureGenerator(out)

    if mock:
        click.echo("Generating figures from synthetic mock data (seed=42)...")
        comparison_report, ablation_results, confidences, correct = _make_mock_data()
        case_ids: list[str] = []  # no audit trail in mock mode
    else:
        if not results:
            click.echo("Error: --results is required unless --mock is set.", err=True)
            sys.exit(1)

        click.echo(f"Loading results from {results}...")
        comparison_report = _load_comparison_report(results)
        ablation_results = _load_ablation_results(ablation) if ablation else []
        confidences, correct = _extract_calibration_data(comparison_report)
        case_ids = _list_case_ids(Path(audit_dir))

    stat_reports = generate_statistical_report(comparison_report)

    # Generate all outputs
    paths: list[Path] = []

    click.echo("Generating main results table...")
    paths.append(gen.main_results_table(comparison_report, stat_reports))

    if ablation_results:
        click.echo("Generating ablation table...")
        paths.append(gen.ablation_table(ablation_results))

        click.echo("Generating cost-quality Pareto plot...")
        paths.append(gen.cost_quality_pareto(ablation_results))

    if case_ids:
        click.echo(f"Generating consensus convergence plot ({len(case_ids)} cases)...")
        paths.append(gen.consensus_convergence_plot(Path(audit_dir), case_ids))

    if confidences:
        click.echo("Generating calibration curve...")
        paths.append(gen.calibration_plot(confidences, correct))

    click.echo("\nGenerated files:")
    for p in paths:
        click.echo(f"  {p}")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_comparison_report(path: str) -> "ComparisonReport":
    """Reconstruct a ComparisonReport from JSON saved by ResultsReporter."""
    from src.mh_research.evaluation.harness import ComparisonReport
    from src.mh_research.evaluation.metrics import MetricsResult

    raw = json.loads(Path(path).read_text())
    results = {
        system: [MetricsResult(**m) for m in metrics_list]
        for system, metrics_list in raw.items()
    }
    return ComparisonReport(results=results, system_names=list(results.keys()))


def _load_ablation_results(path: str) -> list:
    """Reconstruct AblationResult list from JSON."""
    from src.mh_research.evaluation.figures import dict_to_ablation_result

    raw = json.loads(Path(path).read_text())
    if isinstance(raw, list):
        return [dict_to_ablation_result(d) for d in raw]
    return []


def _extract_calibration_data(
    report: "ComparisonReport",
) -> tuple[list[float], list[bool]]:
    """Extract (confidences, correct) from the full_pipeline system if present."""
    # Use overall_score > 0.5 as proxy for "correct"
    system = "full_pipeline" if "full_pipeline" in report.results else (report.system_names[0] if report.system_names else None)
    if not system:
        return [], []
    metrics_list = report.results[system]
    confidences = [m.consensus_stability for m in metrics_list]
    correct = [m.diagnostic_accuracy > 0.5 for m in metrics_list]
    return confidences, correct


def _list_case_ids(audit_dir: Path) -> list[str]:
    """Extract case IDs from audit trail filenames."""
    if not audit_dir.exists():
        return []
    case_ids = set()
    for f in audit_dir.glob("audit_*_*.jsonl"):
        parts = f.stem.split("_", 2)
        if len(parts) >= 2:
            case_ids.add(parts[1])
    return sorted(case_ids)


# ---------------------------------------------------------------------------
# Mock data factory
# ---------------------------------------------------------------------------

def _make_mock_data():
    """Generate synthetic evaluation data for pipeline testing."""
    from src.mh_research.evaluation.ablation import AblationResult
    from src.mh_research.evaluation.cost_tracker import CostReport
    from src.mh_research.evaluation.harness import ComparisonReport
    from src.mh_research.evaluation.metrics import MetricsResult

    rng = random.Random(42)

    def _rand_metrics(base: float) -> MetricsResult:
        def r(v): return min(1.0, max(0.0, v + rng.gauss(0, 0.05)))
        return MetricsResult(
            diagnostic_accuracy=r(base + 0.05),
            report_completeness=r(base + 0.02),
            guideline_adherence=r(base - 0.05),
            hallucination_rate=r(0.10),
            explainability_quality=r(base - 0.02),
            consensus_stability=r(base + 0.03),
            overall_score=r(base),
            calibration_error=abs(rng.gauss(0.05, 0.02)),
        )

    systems = {
        "full_pipeline": [_rand_metrics(0.82) for _ in range(10)],
        "rag_only":      [_rand_metrics(0.63) for _ in range(10)],
        "finetune_only": [_rand_metrics(0.59) for _ in range(10)],
        "cot_baseline":  [_rand_metrics(0.55) for _ in range(10)],
    }
    report = ComparisonReport(results=systems, system_names=list(systems.keys()))

    ablation_configs = [
        ("full_pipeline", 0.82, 50),
        ("no_adversarial", 0.76, 40),
        ("3_agents", 0.74, 30),
        ("1_round", 0.70, 10),
        ("no_rag", 0.65, 45),
        ("minimal", 0.55, 5),
    ]
    ablation_results = []
    for name, score, calls in ablation_configs:
        result = AblationResult(
            config_name=name,
            metrics=[],
            cost_report=CostReport(num_calls=calls),
            avg_metrics={
                "overall_score": score + rng.gauss(0, 0.02),
                "diagnostic_accuracy": score + 0.05,
                "report_completeness": score - 0.02,
                "hallucination_rate": 0.10,
                "guideline_adherence": score - 0.05,
                "explainability_quality": score - 0.01,
                "consensus_stability": score + 0.03,
                "calibration_error": 0.05,
                "mean_consensus_stability": score + 0.01,
            },
        )
        result.compute_averages()
        ablation_results.append(result)

    confidences = [rng.uniform(0.5, 1.0) for _ in range(50)]
    correct = [c > 0.65 for c in confidences]  # simple threshold-based proxy

    return report, ablation_results, confidences, correct


if __name__ == "__main__":
    main()
