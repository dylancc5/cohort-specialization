"""Run ablation sweep: toggle pipeline components and measure cost vs accuracy."""

import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.ablation import AblationRunner
from src.mh_research.evaluation.run_manifest import ManifestBuilder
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
@click.option("--output-dir", default="results/ablation", show_default=True, help="Where to write results + manifest")
@click.option("--seed", default=DEFAULT_SEED, show_default=True, help="RNG seed for this run")
@click.option(
    "--resume",
    default=None,
    help="Previous results JSON (complete or .partial). Arms already present are "
         "skipped and merged into the new output, so a stopped sweep is not paid for twice.",
)
def main(config_path: str, case_dir: str, pricing: str, mock: bool, output_dir: str,
         seed: int, resume: str | None):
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

    # Arms already paid for in an earlier (possibly interrupted) sweep. Each arm is
    # hours of billable calls, so re-running one that already succeeded is money burnt
    # for a number we already have.
    resumed: list[dict] = []
    if resume:
        resume_path = Path(resume)
        if not resume_path.exists():
            click.echo(f"Error: --resume file not found: {resume_path}", err=True)
            raise SystemExit(1)
        prior = json.loads(resume_path.read_text())
        if prior.get("case_ids") != [c.case_id for c in cases]:
            click.echo(
                "Error: --resume file was produced from a different case set; arms "
                "would not be comparable. Re-run the whole sweep or pass the matching "
                "--case-dir.",
                err=True,
            )
            raise SystemExit(1)
        resumed = prior.get("results", [])
        done = {r["config_name"] for r in resumed}
        ablations = [a for a in ablations if a.name not in done]
        click.echo(f"Resuming: {len(done)} arm(s) already complete ({', '.join(sorted(done))})")

    click.echo(f"Running {len(ablations)} ablation experiments on {len(cases)} test cases...")

    # This script previously printed the sweep to stdout and discarded it -- no results
    # file, no manifest, nothing to cite or re-analyse afterwards.
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

    # Persist each arm the moment it finishes. A sweep is hours of billable calls, and
    # the first real run died 56 minutes in on a transient provider timeout having
    # written nothing -- every completed arm was lost along with the money that paid
    # for it. The partial file is overwritten by the complete one at the end.
    partial_path = out_dir / f"ablation_{timestamp}.partial.json"

    def _persist(result) -> None:
        _completed.append(result)
        partial_path.write_text(
            json.dumps(
                {
                    "timestamp": timestamp,
                    "seed": seed,
                    "domain": config.domain,
                    "status": "in_progress",
                    "arms_completed": len(resumed) + len(_completed),
                    "arms_total": len(resumed) + len(ablations),
                    "case_ids": [c.case_id for c in cases],
                    "results": resumed + [_serialise_result(r) for r in _completed],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        click.echo(
            f"  [{len(_completed)}/{len(ablations)}] {result.config_name}: "
            f"{result.cost_report.total_tokens:,} tokens, "
            f"${result.cost_report.total_cost_usd:.4f}"
        )

    _completed: list = []
    results = asyncio.run(
        runner.run_sweep(ablations, cases, ground_truths, on_result=_persist)
    )
    AblationRunner.print_results(results)

    results_path = out_dir / f"ablation_{timestamp}.json"
    results_path.write_text(
        json.dumps(
            {
                "timestamp": timestamp,
                "seed": seed,
                "domain": config.domain,
                "case_ids": [c.case_id for c in cases],
                "results": resumed + [_serialise_result(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = ManifestBuilder(config).build(
        data_paths=[Path(case_dir)], ablation_name="default_sweep", seed=seed
    )
    manifest_path = ManifestBuilder.save(manifest, out_dir)

    # The complete file supersedes the crash-safety copy.
    partial_path.unlink(missing_ok=True)

    click.echo(f"\nResults:  {results_path}")
    click.echo(f"Manifest: {manifest_path}")
    if len(results) < len(ablations):
        click.echo(
            f"WARNING: {len(ablations) - len(results)} arm(s) failed and are absent "
            f"from these results. Check the log before comparing arms."
        )


def _serialise_result(result) -> dict:
    """Flatten an AblationResult for JSON, including its cost report.

    Per-case metrics are written alongside the means. Storing only the means made the
    saved sweep unanalysable after the fact: with no per-case values there is no
    variance, no confidence interval and no paired significance test, so an arm
    scoring 1.00 against another at 0.90 could not be distinguished from noise
    without paying to run the whole sweep again.
    """
    cost = result.cost_report
    return {
        "config_name": result.config_name,
        "avg_metrics": result.avg_metrics,
        "per_case_metrics": [m.model_dump() for m in result.metrics],
        "num_cases": len(result.metrics),
        "cost": {
            "total_tokens": cost.total_prompt_tokens + cost.total_completion_tokens,
            "prompt_tokens": cost.total_prompt_tokens,
            "completion_tokens": cost.total_completion_tokens,
            "cost_usd": cost.total_cost_usd,
            "num_calls": cost.num_calls,
            "per_model": cost.per_model,
        },
    }


if __name__ == "__main__":
    main()
