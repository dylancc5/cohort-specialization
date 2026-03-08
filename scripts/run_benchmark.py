"""Run end-to-end benchmark: all 4 baselines + full pipeline on available test cases."""

import asyncio
import json
from datetime import datetime
from pathlib import Path

import click

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.harness import EvaluationHarness
from src.mh_research.models import ModelRegistry
from src.mh_research.orchestration.pipeline_runner import PipelineRunner
from src.mh_research.rag import VectorStore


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

        metadata = data.get("metadata", {})
        gt_diagnosis = metadata.get("ground_truth_diagnosis", "")
        dsm5_code = ""
        if "(" in gt_diagnosis and ")" in gt_diagnosis:
            dsm5_code = gt_diagnosis.split("(")[-1].rstrip(")")
            # Extract just the numeric code if present
            import re
            code_match = re.search(r"\d+\.\d+", dsm5_code)
            dsm5_code = code_match.group(0) if code_match else dsm5_code.strip()

        gt = {
            "dsm5_code": dsm5_code,
            "diagnosis": gt_diagnosis,
            "category": "neurocognitive",
            "primary_findings": metadata.get("ground_truth_primary_findings", []),
        }
        ground_truths.append(gt)

    return cases, ground_truths


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml")
@click.option("--case-dir", default="data/cases", help="Directory containing test case JSON files")
@click.option("--output-dir", default="data/benchmark_results", help="Where to save results")
@click.option("--mock/--no-mock", default=True, help="Use mock mode (no API keys needed)")
@click.option("--wandb/--no-wandb", "use_wandb", default=False, help="Log to Weights & Biases")
@click.option("--include-pipeline/--baselines-only", default=True, help="Include full pipeline")
def main(config_path, case_dir, output_dir, mock, use_wandb, include_pipeline):
    """Run benchmark comparison: baselines vs full pipeline."""
    config = load_config(config_path)
    if mock:
        config = config.model_copy(update={"mock_mode": True})

    cases, ground_truths = load_cases(case_dir)
    if not cases:
        click.echo(f"No test cases found in {case_dir}/. Add JSON case files to run benchmarks.")
        return

    click.echo(f"Loaded {len(cases)} test case(s) from {case_dir}/")

    registry = ModelRegistry(config)
    chroma_dir = "/tmp/mh_chroma_benchmark" if mock else "data/processed/chroma"
    vs = VectorStore(config.rag, persist_dir=chroma_dir)

    harness = EvaluationHarness(config, vs, registry, use_wandb=use_wandb)

    pipeline = PipelineRunner.from_config(config) if include_pipeline else None

    click.echo("Running benchmark...")
    report = asyncio.run(harness.run(cases, ground_truths, pipeline_runner=pipeline))

    report.print_table()

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = out_path / f"benchmark_{timestamp}.json"

    serialized = {}
    for system_name, metrics_list in report.results.items():
        serialized[system_name] = [m.model_dump() for m in metrics_list]

    with open(results_file, "w") as f:
        json.dump({
            "timestamp": timestamp,
            "config": {"mock_mode": mock, "case_count": len(cases)},
            "results": serialized,
        }, f, indent=2)

    click.echo(f"\nResults saved to {results_file}")


if __name__ == "__main__":
    main()
