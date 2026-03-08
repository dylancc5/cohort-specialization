"""Run ablation sweep: toggle pipeline components and measure cost vs accuracy."""

import asyncio
import json
from pathlib import Path

import click

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.ablation import AblationRunner


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml", help="Base config YAML")
@click.option("--case-dir", default="data/cases", help="Directory with test case JSON files")
@click.option("--pricing", default="configs/pricing.yaml", help="Pricing config YAML")
@click.option("--mock/--no-mock", default=True, help="Use mock mode")
def main(config_path: str, case_dir: str, pricing: str, mock: bool):
    """Run ablation sweep across default configurations."""
    config = load_config(config_path)
    if mock:
        config = config.model_copy(update={"mock_mode": True})

    cases = []
    ground_truths = []
    for f in sorted(Path(case_dir).glob("*.json")):
        if f.name.startswith("schema"):
            continue
        with open(f) as fh:
            data = json.load(fh)
        cases.append(DomainCase(**{k: v for k, v in data.items() if k in DomainCase.model_fields}))
        ground_truths.append(data.get("metadata", {}).get("ground_truth", {}))

    if not cases:
        click.echo("No test cases found. Add JSON cases to data/cases/")
        return

    runner = AblationRunner(config, pricing)
    ablations = AblationRunner.default_sweep()

    click.echo(f"Running {len(ablations)} ablation experiments on {len(cases)} test cases...")
    results = asyncio.run(runner.run_sweep(ablations, cases, ground_truths))
    AblationRunner.print_results(results)


if __name__ == "__main__":
    main()
