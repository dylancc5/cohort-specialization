"""Run ablation sweep: toggle pipeline components and measure cost vs accuracy."""

import asyncio
import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.ablation import AblationRunner
from src.mh_research.utils.determinism import DEFAULT_SEED, seed_everything
from src.mh_research.evaluation.ground_truth import (
    ground_truth_from_metadata,
    has_ground_truth,
)


@click.command()
@click.option("--config", "config_path", default="configs/default.yaml", help="Base config YAML")
@click.option("--case-dir", default="data/cases", help="Directory with test case JSON files")
@click.option("--pricing", default="configs/pricing.yaml", help="Pricing config YAML")
@click.option("--mock/--no-mock", default=True, help="Use mock mode")
@click.option("--seed", default=DEFAULT_SEED, show_default=True, help="RNG seed for this run")
def main(config_path: str, case_dir: str, pricing: str, mock: bool, seed: int):
    """Run ablation sweep across default configurations."""
    seed_everything(seed)
    config = load_config(config_path)
    if mock:
        config = config.model_copy(update={"mock_mode": True})

    cases = []
    ground_truths = []
    unlabelled = []
    skipped_domains: dict[str, int] = {}
    # Recursive: cases live in domain subdirectories (legal/, financial/) as well as at
    # the top level. Those other domains carry a different ground-truth schema
    # (metadata.ground_truth with identified_risks/risk_level) that the neuropsych
    # diagnostic metrics cannot score, so restrict the sweep to the configured domain.
    for f in sorted(Path(case_dir).rglob("*.json")):
        if f.name.startswith("schema") or "schemas" in f.parts:
            continue
        with open(f) as fh:
            data = json.load(fh)
        case = DomainCase(**{k: v for k, v in data.items() if k in DomainCase.model_fields})
        if case.domain != config.domain:
            skipped_domains[case.domain] = skipped_domains.get(case.domain, 0) + 1
            continue
        cases.append(case)
        ground_truths.append(ground_truth_from_metadata(case.metadata))
        if not has_ground_truth(case.metadata):
            unlabelled.append(case.case_id)

    if skipped_domains:
        summary = ", ".join(f"{n} {d}" for d, n in sorted(skipped_domains.items()))
        click.echo(f"Skipped {summary} case(s): domain != {config.domain}")

    if not cases:
        click.echo(
            f"No {config.domain} test cases found in {case_dir}. "
            f"Add JSON cases with domain: {config.domain}"
        )
        return

    if unlabelled:
        click.echo(
            f"WARNING: {len(unlabelled)} of {len(cases)} case(s) have no "
            f"ground_truth_diagnosis and will score a constant 0.5 for diagnostic "
            f"accuracy, making ablation arms look tied: {', '.join(unlabelled)}"
        )

    runner = AblationRunner(config, pricing)
    ablations = AblationRunner.default_sweep()

    click.echo(f"Running {len(ablations)} ablation experiments on {len(cases)} test cases...")
    results = asyncio.run(runner.run_sweep(ablations, cases, ground_truths))
    AblationRunner.print_results(results)


if __name__ == "__main__":
    main()
