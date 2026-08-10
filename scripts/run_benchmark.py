"""Run end-to-end benchmark: all 4 baselines + full pipeline on available test cases."""

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.cost_tracker import CostTracker
from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata
from src.mh_research.evaluation.run_manifest import ManifestBuilder
from src.mh_research.evaluation.harness import EvaluationHarness
from src.mh_research.models import ModelRegistry
from src.mh_research.orchestration.pipeline_runner import PipelineRunner
from src.mh_research.rag import VectorStore
from src.mh_research.utils.determinism import DEFAULT_SEED, seed_everything


BENCHMARK_ADAPTERS = {
    "healthbench": "HealthBenchAdapter",
    "ehrshot": "EHRSHOTAdapter",
    "medalign": "MedAlignAdapter",
    "inspect": "INSPECTAdapter",
}


def load_benchmark(name: str, max_cases: int) -> tuple[list[DomainCase], list[dict]]:
    """Load cases from an external benchmark adapter.

    No script could reach these adapters before -- run_benchmark.py only ever read
    local JSON -- so the whole benchmarks package was unreachable code. Failures
    propagate as BenchmarkUnavailableError rather than being reported as an empty
    benchmark.
    """
    from src.mh_research.evaluation import benchmarks

    from src.mh_research.evaluation.benchmarks.errors import BenchmarkUnavailableError

    adapter = getattr(benchmarks, BENCHMARK_ADAPTERS[name])()
    try:
        loaded = adapter.load_cases(max_cases=max_cases)
    except BenchmarkUnavailableError as e:
        # Surface the reason rather than a traceback, but still exit non-zero: an
        # unavailable benchmark must never be mistaken for an empty one.
        raise click.ClickException(str(e)) from e

    # HealthBenchAdapter returns cases only; the others return (cases, ground_truths).
    if isinstance(loaded, tuple):
        cases, ground_truths = loaded
    else:
        cases, ground_truths = loaded, [{} for _ in loaded]

    if not cases:
        raise click.ClickException(
            f"Benchmark {name!r} loaded successfully but contains no cases."
        )
    return cases, ground_truths


def load_cases(case_dir: str) -> tuple[list[DomainCase], list[dict]]:
    """Load all JSON test cases and extract ground truths."""
    cases = []
    ground_truths = []
    case_path = Path(case_dir)

    for f in sorted(case_path.glob("*.json")):
        if f.name.startswith("schema") or f.is_dir():
            continue
        with open(f) as fh:
            data = json.load(fh)

        case_fields = {k: v for k, v in data.items() if k in DomainCase.model_fields}
        cases.append(DomainCase(**case_fields))

        ground_truths.append(ground_truth_from_metadata(data.get("metadata", {})))

    return cases, ground_truths


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml")
@click.option("--case-dir", default="data/cases", help="Directory containing test case JSON files")
@click.option("--output-dir", default="data/benchmark_results", help="Where to save results")
@click.option("--mock/--no-mock", default=True, help="Use mock mode (no API keys needed)")
@click.option("--wandb/--no-wandb", "use_wandb", default=False, help="Log to Weights & Biases")
@click.option("--include-pipeline/--baselines-only", default=True, help="Include full pipeline")
@click.option("--benchmark", type=click.Choice(sorted(BENCHMARK_ADAPTERS)), default=None,
              help="Load cases from an external benchmark instead of --case-dir")
@click.option("--max-cases", default=50, show_default=True, help="Cap on benchmark cases")
@click.option("--seed", default=DEFAULT_SEED, show_default=True, help="RNG seed for this run")
def main(config_path, case_dir, output_dir, mock, use_wandb, include_pipeline, benchmark, max_cases, seed):
    """Run benchmark comparison: baselines vs full pipeline."""
    seed_everything(seed)
    config = load_config(config_path)
    if mock:
        config = config.model_copy(update={"mock_mode": True})

    if benchmark:
        cases, ground_truths = load_benchmark(benchmark, max_cases)
        source = f"benchmark {benchmark!r}"
    else:
        cases, ground_truths = load_cases(case_dir)
        source = f"{case_dir}/"
        if not cases:
            click.echo(f"No test cases found in {case_dir}/. Add JSON case files to run benchmarks.")
            return

    click.echo(f"Loaded {len(cases)} test case(s) from {source}")

    registry = ModelRegistry(config)
    chroma_dir = "/tmp/mh_chroma_benchmark" if mock else "data/processed/chroma"
    vs = VectorStore(config.rag, persist_dir=chroma_dir)

    harness = EvaluationHarness(config, vs, registry, use_wandb=use_wandb)

    pipeline = PipelineRunner.from_config(config) if include_pipeline else None

    cost_tracker = CostTracker.from_yaml("configs/pricing.yaml")
    registry.attach_cost_tracker(cost_tracker)
    if pipeline is not None and pipeline.registry is not None:
        pipeline.registry.attach_cost_tracker(cost_tracker)
    manifest_builder = ManifestBuilder(config)

    click.echo("Running benchmark...")
    report = asyncio.run(
        harness.run(
            cases,
            ground_truths,
            pipeline_runner=pipeline,
            manifest_builder=manifest_builder,
        )
    )

    report.print_table()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = out_path / f"benchmark_{timestamp}.json"

    serialized = {}
    for system_name, metrics_list in report.results.items():
        serialized[system_name] = [m.model_dump() for m in metrics_list]

    cost = cost_tracker.report()
    with open(results_file, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "config": {
                "mock_mode": mock,
                "case_count": len(cases),
                "seed": seed,
                "benchmark": benchmark,
            },
            "cost": {
                "total_tokens": cost.total_prompt_tokens + cost.total_completion_tokens,
                "cost_usd": cost.total_cost_usd,
                "num_calls": cost.num_calls,
            },
            "results": serialized,
        }, f, indent=2)

    manifest = manifest_builder.build(data_paths=[Path(case_dir)], seed=seed)
    manifest_path = ManifestBuilder.save(manifest, out_path)

    click.echo(f"\nResults saved to {results_file}")
    click.echo(f"Manifest:  {manifest_path}")
    click.echo(
        f"Cost: {cost.total_prompt_tokens + cost.total_completion_tokens} tokens, "
        f"${cost.total_cost_usd:.4f} across {cost.num_calls} calls"
    )


if __name__ == "__main__":
    main()
