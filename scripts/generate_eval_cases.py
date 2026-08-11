#!/usr/bin/env python3
"""Generate a labelled evaluation corpus of synthetic neuropsychology cases.

Why synthetic
-------------
No open dataset of full neuropsychological reports with standardized test batteries
exists without a data-use agreement -- those records are PHI-dense. The nearest
licensed option, MedCaseReasoning, is general medicine with no WAIS-IV/WMS-IV data,
so its cases cannot populate a NeuropsychReport and would score a structural zero
that reads like a finding. It is used as RAG literature instead
(see scripts/fetch_rag_corpus.py).

These cases carry known labels in the right schema and are a legitimate substrate for
the ablation and cost analysis this project actually claims. They are NOT a substrate
for a diagnostic-accuracy claim about real patients: the same family of models both
writes and diagnoses them. State that limitation wherever the accuracy column appears.

Unlike scripts/generate_dataset.py, this only generates and labels cases -- it does
not run the debate pipeline, so it costs cents rather than dollars.

Usage:
    python scripts/generate_eval_cases.py --n-cases 10 --seed 42
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import DEFAULT_SEED, seed_everything


@click.command()
@click.option("--n-cases", default=10, show_default=True)
@click.option("--output-dir", default="data/cases/synthetic", show_default=True)
@click.option("--domain", default="neuropsychology", show_default=True)
@click.option("--provider", default="openai", show_default=True,
              type=click.Choice(["openai", "anthropic", "deepseek"]))
@click.option("--model", default="gpt-4o-mini", show_default=True)
@click.option("--concurrency", default=3, show_default=True)
@click.option("--seed", default=DEFAULT_SEED, show_default=True)
@click.option(
    "--difficulty-mix",
    default='{"elementary":0.2,"intermediate":0.5,"advanced":0.3}',
    show_default=True,
)
def main(n_cases, output_dir, domain, provider, model, concurrency, seed, difficulty_mix):
    seed_everything(seed)
    asyncio.run(
        _run(n_cases, output_dir, domain, provider, model, concurrency, difficulty_mix)
    )


async def _run(n_cases, output_dir, domain, provider, model, concurrency, difficulty_mix_json):
    from src.mh_research.config.models import ModelConfig
    from src.mh_research.evaluation.cost_tracker import CostTracker
    from src.mh_research.evaluation.ground_truth import has_ground_truth
    from src.mh_research.training.synthetic_case_generator import SyntheticCaseGenerator

    clients = {
        "openai": ("src.mh_research.models.gpt4", "GPT4Client"),
        "anthropic": ("src.mh_research.models.claude", "ClaudeClient"),
        "deepseek": ("src.mh_research.models.deepseek", "DeepSeekClient"),
    }
    module_path, class_name = clients[provider]
    client_cls = getattr(__import__(module_path, fromlist=[class_name]), class_name)

    cfg = ModelConfig(
        name=f"{provider}_generator", provider=provider, model_id=model,
        role="analytical_reasoner", max_tokens=4096, temperature=0.85,
    )
    try:
        client = client_cls(cfg)
    except RuntimeError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    tracker = CostTracker.from_yaml("configs/pricing.yaml")
    client.cost_tracker = tracker

    generator = SyntheticCaseGenerator(client, domain=domain, max_concurrency=concurrency)
    click.echo(f"Generating {n_cases} cases with {provider}/{model} ...")

    results = await generator.generate_batch(n_cases, json.loads(difficulty_mix_json))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written = unlabelled = 0
    for case, _trace in results:
        # An unlabelled case scores the constant 0.5 in diagnostic_accuracy, which
        # reads as a mediocre result rather than a missing label. Refuse to write one
        # into an evaluation corpus.
        if not has_ground_truth(case.metadata):
            unlabelled += 1
            continue
        (out / f"{case.case_id}.json").write_text(
            json.dumps(case.model_dump(), indent=2, default=str), encoding="utf-8"
        )
        written += 1

    report = tracker.report()
    click.echo(f"Wrote {written} labelled cases to {out}/")
    if unlabelled:
        click.echo(f"Skipped {unlabelled} case(s) that came back without a usable label.")
    click.echo(
        f"Cost: ${report.total_cost_usd:.4f} "
        f"({report.total_tokens:,} tokens, {report.num_calls} calls)"
    )
    if written == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
