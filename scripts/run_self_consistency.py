#!/usr/bin/env python3
"""Self-consistency: does sampling one cheap agent k times beat multi-agent debate?

Motivation
----------
The 8-arm ablation found the `minimal` arm (1 agent, 1 round, no debate, no RAG)
scoring at least as well as the full 5-agent pipeline at 1/122nd the cost. That is a
negative result for debate, but it does not say what a *fair* cheap baseline looks
like: `minimal` is a single sample, and the honest cheap competitor to an ensemble of
agents is an ensemble of samples from one agent.

This measures the self-consistency curve -- accuracy at k = 1, 3, 5 samples -- so the
comparison is ensemble-vs-ensemble rather than ensemble-vs-single-shot.

Design notes
------------
* Voting is on the extracted DSM-5 code, not on report text. The code is what
  diagnostic_accuracy actually scores, and text-similarity voting would reintroduce
  the Jaccard-threshold sensitivity that already made consensus unreachable elsewhere
  in this project.
* k=1 is the first sample of the same draw, not a separate run, so the curve is
  paired: every k uses the same underlying samples and differences are not sampling
  noise between conditions.
* Samples are drawn at temperature 0.7. At temperature 0 every sample would be
  near-identical and self-consistency is vacuous.

Usage:
    python scripts/run_self_consistency.py --cases data/cases/holdout --k 5
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import DEFAULT_SEED, seed_everything


@click.command()
@click.option("--cases", default="data/cases/holdout", show_default=True)
@click.option("--k", default=5, show_default=True, help="Samples per case")
@click.option("--model", default="gpt-4o-mini", show_default=True)
@click.option("--temperature", default=0.7, show_default=True)
@click.option("--output", default="data/results/self_consistency.json", show_default=True)
@click.option("--seed", default=DEFAULT_SEED, show_default=True)
@click.option("--concurrency", default=4, show_default=True)
def main(cases, k, model, temperature, output, seed, concurrency):
    seed_everything(seed)
    asyncio.run(_run(cases, k, model, temperature, output, seed, concurrency))


async def _run(cases_dir, k, model, temperature, output, seed, concurrency):
    from src.mh_research.config.models import ModelConfig
    from src.mh_research.config.types import ChatMessage, DomainCase
    from src.mh_research.evaluation.cost_tracker import CostTracker
    from src.mh_research.evaluation.ground_truth import (
        extract_dsm5_code,
        ground_truth_from_metadata,
        has_ground_truth,
    )
    from src.mh_research.evaluation.dsm_codes import find_codes
    from src.mh_research.evaluation.report_parsing import (
        parse_report_sections,
        required_sections_instruction,
    )
    from src.mh_research.models.gpt4 import GPT4Client

    case_files = sorted(Path(cases_dir).glob("*.json"))
    cases, truths = [], []
    for f in case_files:
        data = json.loads(f.read_text())
        case = DomainCase(**{kk: v for kk, v in data.items() if kk in DomainCase.model_fields})
        if not has_ground_truth(case.metadata):
            continue
        cases.append(case)
        truths.append(ground_truth_from_metadata(case.metadata))

    if not cases:
        click.echo(f"No labelled cases in {cases_dir}", err=True)
        sys.exit(1)

    cfg = ModelConfig(name="gpt4o_mini", provider="openai", model_id=model,
                      role="analytical_reasoner", max_tokens=1600, temperature=temperature)
    client = GPT4Client(cfg)
    tracker = CostTracker.from_yaml("configs/pricing.yaml")
    client.cost_tracker = tracker

    system = (
        "You are an expert neuropsychologist. Analyze the case and produce a complete "
        "neuropsychological evaluation report.\n\n" + required_sections_instruction()
    )
    semaphore = asyncio.Semaphore(concurrency)

    async def sample(case) -> str:
        async with semaphore:
            resp = await client.complete_with_retry([
                ChatMessage(role="system", content=system),
                ChatMessage(role="user", content=case.raw_input),
            ])
        return resp.content

    click.echo(f"Sampling {len(cases)} cases x k={k} with {model} @ T={temperature} ...")

    per_case = []
    for case, gt in zip(cases, truths):
        texts = await asyncio.gather(*[sample(case) for _ in range(k)])
        codes = []
        for t in texts:
            parsed = parse_report_sections(t)
            # Prefer a code stated in the diagnostic impressions -- the first code
            # anywhere in the report is often from an earlier data section.
            impressions = parsed.get("diagnostic_impressions") or {}
            impression_text = impressions.get("content", "") if isinstance(impressions, dict) else ""
            found = find_codes(impression_text) or (parsed.get("dsm5_codes") or [])
            code = found[0] if found else extract_dsm5_code(parsed.get("primary_diagnosis", ""))
            codes.append(code)
        per_case.append({
            "case_id": case.case_id,
            "gt_code": gt["dsm5_code"],
            "gt_diagnosis": gt["diagnosis"],
            "sampled_codes": codes,
        })
        click.echo(f"  {case.case_id[-8:]}  gt={gt['dsm5_code'] or '(none)':<8} samples={codes}")

    def majority(codes: list[str]) -> str:
        # Blank codes are genuine abstentions ("no diagnosable disorder"); they vote too.
        return Counter(codes).most_common(1)[0][0]

    results = {}
    for kk in sorted({1, 3, k}):
        if kk > k:
            continue
        correct = 0
        for row in per_case:
            voted = majority(row["sampled_codes"][:kk])
            if voted == row["gt_code"]:
                correct += 1
        results[f"k={kk}"] = {
            "exact_code_accuracy": correct / len(per_case),
            "correct": correct,
            "n": len(per_case),
        }

    report = tracker.report()
    payload = {
        "model": model,
        "temperature": temperature,
        "k": k,
        "seed": seed,
        "cases_dir": str(cases_dir),
        "accuracy_by_k": results,
        "per_case": per_case,
        "cost_usd": report.total_cost_usd,
        "total_tokens": report.total_tokens,
        "num_calls": report.num_calls,
    }
    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    click.echo("\n=== SELF-CONSISTENCY ===")
    for kk, v in results.items():
        click.echo(f"  {kk:<5} exact DSM-5 code accuracy: {v['exact_code_accuracy']:.2f} "
                   f"({v['correct']}/{v['n']})")
    click.echo(f"\nCost: ${report.total_cost_usd:.4f} "
               f"({report.total_tokens:,} tokens, {report.num_calls} calls)")
    click.echo(f"Written: {out}")


if __name__ == "__main__":
    main()
