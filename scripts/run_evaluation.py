#!/usr/bin/env python3
"""
Run evaluation harness comparing pipeline against 4 baselines.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --cases data/cases/ --output results/eval_run1.json
    python scripts/run_evaluation.py --wandb  # log to Weights & Biases
"""
import asyncio, sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--config", default="configs/default.yaml")
@click.option("--cases", default="data/cases/", help="Dir or file of test cases")
@click.option("--output", default="results/eval_latest.json")
@click.option("--mock/--no-mock", default=True)
@click.option("--wandb", "use_wandb", is_flag=True)
@click.option("--seed", default=42, show_default=True, help="RNG seed for this run")
def main(config, cases, output, mock, use_wandb, seed):
    asyncio.run(_run(config, cases, output, mock, use_wandb, seed))

async def _run(config_path, cases_path, output_path, mock, use_wandb, seed):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner
    from src.mh_research.evaluation import EvaluationHarness
    from src.mh_research.evaluation.ground_truth import (
        ground_truth_from_metadata,
        has_ground_truth,
    )
    from src.mh_research.evaluation.cost_tracker import CostTracker
    from src.mh_research.evaluation.reporter import ResultsReporter
    from src.mh_research.evaluation.run_manifest import ManifestBuilder
    from src.mh_research.domains.neuropsychology import CaseLoader
    from src.mh_research.models import ModelRegistry
    from src.mh_research.rag import VectorStore
    from src.mh_research.config.models import RAGConfig

    from src.mh_research.utils.determinism import seed_everything

    configure_logging()
    seed_everything(seed)
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    loader = CaseLoader()
    if Path(cases_path).is_file():
        test_cases = [loader.load(cases_path)]
    else:
        test_cases = loader.load_batch(cases_path)

    ground_truths = [ground_truth_from_metadata(c.metadata) for c in test_cases]

    unlabelled = [c.case_id for c in test_cases if not has_ground_truth(c.metadata)]
    if unlabelled:
        click.echo(
            f"WARNING: {len(unlabelled)} case(s) have no ground_truth_diagnosis and will "
            f"score a constant 0.5 for diagnostic accuracy: {', '.join(unlabelled)}"
        )

    registry = ModelRegistry(cfg)
    vs = VectorStore(RAGConfig(), persist_dir="data/processed/chroma")
    runner = PipelineRunner.from_config(cfg)

    # Cost tracking and a reproducibility manifest for every real run. ManifestBuilder
    # was previously only reachable from scripts/demo.py, so no experiment recorded the
    # git commit, config, dataset hashes or seed it was produced under.
    cost_tracker = CostTracker.from_yaml("configs/pricing.yaml")
    if runner.registry is not None:
        runner.registry.attach_cost_tracker(cost_tracker)
    registry.attach_cost_tracker(cost_tracker)

    manifest_builder = ManifestBuilder(cfg)
    harness = EvaluationHarness(cfg, vs, registry, use_wandb=use_wandb)
    report = await harness.run(
        test_cases, ground_truths, pipeline_runner=runner, manifest_builder=manifest_builder
    )

    reporter = ResultsReporter()
    reporter.print_summary(report)
    reporter.save(report, run_name=output_path.replace("/", "_").replace(".json", ""))

    manifest = manifest_builder.build(data_paths=[Path(cases_path)], seed=seed)
    manifest_path = ManifestBuilder.save(manifest, Path(output_path).parent)
    cost = cost_tracker.report()
    click.echo(f"\nManifest: {manifest_path}")
    click.echo(
        f"Cost: {cost.total_prompt_tokens + cost.total_completion_tokens} tokens, "
        f"${cost.total_cost_usd:.4f} across {cost.num_calls} calls"
    )

if __name__ == "__main__":
    main()
