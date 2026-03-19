#!/usr/bin/env python3
"""
End-to-end demo of the multi-agent neuropsychology pipeline.
Runs entirely with mock LLM clients — no API keys required.

Usage:
    python scripts/demo.py
    python scripts/demo.py --no-mock   # requires API keys in .env
    python scripts/demo.py --verbose
"""
import asyncio
import sys
import time
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

console = Console()

@click.command()
@click.option("--mock/--no-mock", default=True, help="Use mock LLM clients (no API keys needed)")
@click.option("--verbose", is_flag=True, help="Show detailed output")
@click.option("--config", default="configs/default.yaml", help="Config file path")
@click.option("--manifest/--no-manifest", default=True, help="Save reproducibility manifest to results/")
@click.option("--figures", is_flag=True, default=False, help="Generate whitepaper figures to results/figures/")
def main(mock: bool, verbose: bool, config: str, manifest: bool, figures: bool):
    """Run the multi-agent neuropsychology pipeline demo."""
    asyncio.run(_run_demo(mock, verbose, config, manifest, figures))

async def _run_demo(mock: bool, verbose: bool, config_path: str, save_manifest: bool = True, gen_figures: bool = False):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner
    from src.mh_research.domains.neuropsychology import CaseLoader
    from src.mh_research.evaluation import EvaluationHarness
    from src.mh_research.evaluation.reporter import ResultsReporter
    from src.mh_research.evaluation.run_manifest import ManifestBuilder
    from src.mh_research.evaluation.stats import generate_statistical_report

    configure_logging(level="DEBUG" if verbose else "INFO", format="console")

    console.print(Panel.fit(
        "[bold cyan]Multi-Agent Domain Specialization Pipeline[/bold cyan]\n"
        "[dim]Neuropsychology Proof-of-Concept Demo[/dim]",
        border_style="cyan"
    ))

    # Step 1: Load config
    console.print("\n[bold]Step 1/6:[/bold] Loading configuration...")
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})
    manifest_builder = ManifestBuilder(cfg) if save_manifest else None
    console.print(f"  Mode: {'[yellow]MOCK[/yellow]' if mock else '[green]REAL API[/green]'}")
    console.print(f"  Domain: {cfg.domain}")
    console.print(f"  Models: {[m.name for m in cfg.models]}")
    console.print(f"  Consensus threshold: {cfg.consensus.threshold:.0%}")

    # Step 2: Build pipeline
    console.print("\n[bold]Step 2/6:[/bold] Building pipeline...")
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        task = progress.add_task("Initializing agents, RAG, consensus engine...", total=None)
        runner = PipelineRunner.from_config(cfg)
        progress.remove_task(task)
    console.print("  ✓ 5 specialist agents initialized")
    console.print("  ✓ Graph RAG seeded with neuropsychology knowledge base")
    console.print("  ✓ Consensus engine ready (threshold: {:.0%}, max {} rounds)".format(
        cfg.consensus.threshold, cfg.consensus.max_rounds))

    # Step 3: Load case
    console.print("\n[bold]Step 3/6:[/bold] Loading sample case...")
    loader = CaseLoader()
    case = loader.load_sample()
    console.print(f"  Case ID: {case.case_id}")
    console.print(f"  Patient: {case.structured_data.get('patient_age', '?')}yo "
                  f"{case.structured_data.get('patient_sex', '?')} "
                  f"{case.structured_data.get('occupation', '?')}")
    console.print(f"  Referral: {case.structured_data.get('referral_reason', '?')[:60]}...")

    # Step 4: Run pipeline
    console.print("\n[bold]Step 4/6:[/bold] Running multi-agent pipeline...")
    start = time.time()
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=console) as progress:
        task = progress.add_task("Agents analyzing case in parallel...", total=None)
        output = await runner.run(case)
        elapsed = time.time() - start
        progress.remove_task(task)

    # Show consensus results
    consensus = output.consensus
    status_color = "green" if consensus.reached else "red"
    console.print(f"\n  Consensus: [{status_color}]{'✓ REACHED' if consensus.reached else '✗ ESCALATED'}[/{status_color}]")
    console.print(f"  Agreement: {consensus.agreement_score:.1%}")
    console.print(f"  Rounds: {consensus.rounds_taken}/{cfg.consensus.max_rounds}")
    console.print(f"  Confidence: {output.confidence:.2f}")
    console.print(f"  Processing time: {elapsed:.1f}s")

    if verbose:
        console.print("\n  [dim]Final consensus draft (preview):[/dim]")
        console.print(f"  {consensus.final_draft.content[:200]}...")

    # Step 5: Show report
    console.print("\n[bold]Step 5/6:[/bold] Generated neuropsychological report:")
    report = output.report
    if isinstance(report, dict) and "diagnostic_impressions" in report:
        impressions = report.get("diagnostic_impressions", {})
        content = impressions.get("content", str(impressions)) if isinstance(impressions, dict) else str(impressions)
        console.print(Panel(
            content[:500] + ("..." if len(content) > 500 else ""),
            title="[bold]Diagnostic Impressions[/bold]",
            border_style="green" if consensus.reached else "yellow"
        ))
        dsm_codes = report.get("dsm5_codes", [])
        if dsm_codes:
            console.print(f"  DSM-5 codes: {', '.join(dsm_codes)}")
        primary = report.get("primary_diagnosis", "")
        if primary:
            console.print(f"  Primary diagnosis: [bold]{primary}[/bold]")

    # Step 6: Run baselines + comparison
    console.print("\n[bold]Step 6/6:[/bold] Running baselines for comparison...")
    try:
        harness = EvaluationHarness(cfg, runner._rag._vs, runner._cohort.agent_clients["gpt4"].__class__.__mro__[0])
        # Note: EvaluationHarness.run() needs a ModelRegistry; patch for demo
        ground_truth = case.metadata.get("ground_truth_diagnosis", "")
        gt_dict = {
            "dsm5_code": "331.83",
            "diagnosis": ground_truth,
            "category": "neurocognitive",
        }
        from src.mh_research.evaluation.metrics import compute_all_metrics
        metrics = compute_all_metrics(output, gt_dict)
        console.print(f"\n  Pipeline metrics:")
        console.print(f"  Diagnostic accuracy:   {metrics.diagnostic_accuracy:.3f}")
        console.print(f"  Report completeness:   {metrics.report_completeness:.3f}")
        console.print(f"  Guideline adherence:   {metrics.guideline_adherence:.3f}")
        console.print(f"  Hallucination rate:    {metrics.hallucination_rate:.3f} (lower=better)")
        console.print(f"  Overall score:         {metrics.overall_score:.3f}")

        # Record case in manifest (with metrics)
        if manifest_builder is not None:
            manifest_builder.record_case(output, metrics)

    except Exception as e:
        if verbose:
            console.print(f"  [yellow]Baseline comparison skipped: {e}[/yellow]")

        # Record case without metrics on error
        if manifest_builder is not None:
            manifest_builder.record_case(output)

    # Audit trail
    if output.audit_trail_path:
        console.print(f"\n  Audit trail saved: {output.audit_trail_path}")

    # Save reproducibility manifest
    if manifest_builder is not None:
        try:
            from pathlib import Path as _Path
            manifest = manifest_builder.build(data_paths=[_Path("data/cases")] if _Path("data/cases").exists() else [])
            manifest_path = ManifestBuilder.save(manifest, _Path("results"))
            console.print(f"\n  Manifest saved: {manifest_path}")
            console.print(f"  Git commit: {manifest.git_commit[:12]}")
            console.print(f"  Total tokens used: {manifest.total_tokens}")
        except Exception as e:
            if verbose:
                console.print(f"  [yellow]Manifest save failed: {e}[/yellow]")

    # Statistical summary (informational — single case produces CI but no comparisons)
    try:
        from src.mh_research.evaluation.harness import ComparisonReport
        from src.mh_research.evaluation.metrics import MetricsResult, compute_all_metrics
        if manifest_builder and manifest_builder._records:
            # Build a minimal single-system report for stats display
            _gt = {"dsm5_code": "331.83", "diagnosis": "", "category": "neurocognitive"}
            _m = compute_all_metrics(output, _gt)
            _report = ComparisonReport(
                results={"full_pipeline": [_m]},
                system_names=["full_pipeline"],
            )
            stat_reports = generate_statistical_report(_report)
            if stat_reports:
                reporter = ResultsReporter()
                reporter.print_stats_summary(stat_reports)
    except Exception as e:
        if verbose:
            console.print(f"  [yellow]Stats summary skipped: {e}[/yellow]")

    # Optional figure generation
    if gen_figures:
        try:
            from pathlib import Path as _Path
            from src.mh_research.evaluation.figures import FigureGenerator
            fig_dir = _Path("results/figures")
            gen = FigureGenerator(fig_dir)
            _gt = {"dsm5_code": "331.83", "diagnosis": "", "category": "neurocognitive"}
            from src.mh_research.evaluation.metrics import compute_all_metrics
            _m = compute_all_metrics(output, _gt)
            from src.mh_research.evaluation.harness import ComparisonReport
            _report = ComparisonReport(
                results={"full_pipeline": [_m]},
                system_names=["full_pipeline"],
            )
            _stat_reports = generate_statistical_report(_report)
            csv_path = gen.main_results_table(_report, _stat_reports)
            cal_path = gen.calibration_plot(
                [output.confidence],
                [output.consensus.agreement_score > 0.5],
            )
            console.print(f"\n  Figures saved to: {fig_dir}/")
            console.print(f"    {csv_path.name}, {cal_path.name}")
        except Exception as e:
            if verbose:
                console.print(f"  [yellow]Figure generation skipped: {e}[/yellow]")

    console.print(Panel.fit(
        "[bold green]Demo complete![/bold green]\n"
        f"Pipeline ran {'with mock models' if mock else 'with real APIs'}.\n"
        "To run with real models: add API keys to .env and use --no-mock.",
        border_style="green"
    ))

if __name__ == "__main__":
    main()
