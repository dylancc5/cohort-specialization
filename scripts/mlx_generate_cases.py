#!/usr/bin/env python3
"""Generate a leak-free, label-conditioned case corpus on-device. No API calls.

Why this is sound with a weak generator
---------------------------------------
`generate_case(difficulty, diagnosis_target, demographic_seed)` takes the diagnosis as
an **input**. The 8B is writing a case *to* a specified label, never diagnosing one, so
the label's trustworthiness does not depend on the generator's clinical ability. Cases
whose emitted `ground_truth.dsm5_code` contradicts the requested target are rejected.

Why "leak-free" matters
-----------------------
An audit of the existing corpora found the narrative names its own diagnosis in 10/10
dev and 8/10 held-out cases. Those cases largely measure reading comprehension, and a
model fine-tuned on them can learn to copy a leaked phrase. Every case here is checked
with the same detector and rejected if it names its own answer.

Class mix is deliberate. 331.83 is the correct answer for 3 of the 10 targets, so a
uniform rotation carries a genuine ~30% base rate; training below that would
manufacture under-diagnosis. The two classes the model never produces (malingering,
no-diagnosis) are over-represented instead.

Usage (keys unset, MLX server already running on :8080):
    env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u DEEPSEEK_API_KEY \\
        uv run python scripts/mlx_generate_cases.py --n 160
"""

from __future__ import annotations

import asyncio
import json
import random
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import seed_everything

#: target -> how many of `--n` to generate. Ratios, normalised to --n.
#: The three mild-NCD targets stay at base rate; V65.2 and no-diagnosis are boosted
#: because the model currently never emits them at all.
TARGET_MIX: dict[str, float] = {
    "Mild Neurocognitive Disorder due to TBI (DSM-5 331.83)": 0.10,
    "Mild NCD due to Alzheimer's Disease (DSM-5 331.83)": 0.10,
    "Vascular Neurocognitive Disorder, Mild (DSM-5 331.83)": 0.10,
    "Major Neurocognitive Disorder due to TBI (DSM-5 294.11)": 0.13,
    "Major Depressive Disorder with cognitive symptoms — no structural NCD (DSM-5 296.22)": 0.11,
    "Malingering / Feigned Cognitive Impairment (DSM-5 V65.2)": 0.13,
    "Normal aging — no diagnosable NCD": 0.13,
    "Post-Concussion Syndrome with subclinical cognitive sequelae": 0.07,
    "Attention-Deficit/Hyperactivity Disorder, Combined Presentation (DSM-5 314.01)": 0.07,
    "Specific Learning Disorder with impairment in reading (DSM-5 315.00)": 0.06,
}

DIFFICULTIES = ("elementary", "intermediate", "advanced", "graduate")


def _expected_code(target: str) -> str:
    from src.mh_research.evaluation.dsm_codes import find_first_code

    return find_first_code(target)


@click.command()
@click.option("--n", default=160, show_default=True, help="Total cases to generate")
@click.option("--train-frac", default=0.75, show_default=True,
              help="Fraction routed to the training pool; the rest is auxiliary eval")
@click.option("--out-train", default="data/cases/mlx_train", show_default=True)
@click.option("--out-eval", default="data/cases/mlx_aux_eval", show_default=True)
@click.option("--seed", default=1337, show_default=True,
              help="Must differ from 42 (dev) and 7 (holdout)")
@click.option("--concurrency", default=2, show_default=True)
@click.option("--max-attempts", default=3, show_default=True,
              help="Retries per case when it leaks or mislabels")
@click.option("--only", default=None,
              help="Comma-separated substrings; generate ONLY matching targets. Used to "
                   "top up classes that the leak/label filters thinned out.")
def main(n, train_frac, out_train, out_eval, seed, concurrency, max_attempts, only):
    if seed in (42, 7):
        raise click.ClickException(
            f"--seed {seed} collides with the dev (42) or holdout (7) corpus."
        )
    seed_everything(seed)
    asyncio.run(_run(n, train_frac, out_train, out_eval, seed, concurrency, max_attempts, only))


async def _run(n, train_frac, out_train, out_eval, seed, concurrency, max_attempts, only=None):
    from src.mh_research.config.models import ModelConfig
    from src.mh_research.evaluation.ground_truth import has_ground_truth
    from src.mh_research.models.mlx_client import MLXClient
    from src.mh_research.training.mlx_prompt import diagnosis_leak_terms
    from src.mh_research.training.synthetic_case_generator import (
        _DEMOGRAPHIC_SEEDS,
        SyntheticCaseGenerator,
    )

    cfg = ModelConfig(
        name="mlx_generator", provider="local",
        model_id="mlx-community/Llama-3.1-8B-Instruct-4bit",
        role="analytical_reasoner", max_tokens=3000, temperature=0.9,
        metadata={"backend": "mlx", "api_base": "http://localhost:8080/v1"},
    )
    generator = SyntheticCaseGenerator(MLXClient(cfg), max_concurrency=concurrency)

    # Build the work list from the quota table.
    plan: list[tuple[str, str, dict]] = []
    rng = random.Random(seed)
    wanted = TARGET_MIX
    if only:
        needles = [x.strip().lower() for x in only.split(",") if x.strip()]
        wanted = {t: f for t, f in TARGET_MIX.items()
                  if any(nd in t.lower() for nd in needles)}
        if not wanted:
            raise click.ClickException(f"--only {only!r} matched no target")
        # Re-normalise so --n means "n cases of these targets", not a fraction of them.
        total = sum(wanted.values())
        wanted = {t: f / total for t, f in wanted.items()}
    for target, frac in wanted.items():
        for i in range(max(1, round(n * frac))):
            plan.append((
                target,
                DIFFICULTIES[i % len(DIFFICULTIES)],
                _DEMOGRAPHIC_SEEDS[i % len(_DEMOGRAPHIC_SEEDS)],
            ))
    rng.shuffle(plan)
    click.echo(f"Planned {len(plan)} cases across {len(wanted)} target(s) (seed {seed})")

    semaphore = asyncio.Semaphore(concurrency)
    rejected = Counter()
    accepted: list = []

    # Write each case the moment it is accepted. Collecting everything in memory and
    # writing at the end lost a full top-up batch to an interrupted session -- the same
    # failure that cost an ablation sweep 56 minutes of paid API calls. Generation is
    # cheap here but not free in wall-clock, and an accepted case is finished work.
    train_dir, eval_dir = Path(out_train), Path(out_eval)
    train_dir.mkdir(parents=True, exist_ok=True)
    eval_dir.mkdir(parents=True, exist_ok=True)

    def _persist(case) -> None:
        # Route by a deterministic hash of the case id so the train/eval split does not
        # depend on completion order, which is nondeterministic under concurrency.
        pool = eval_dir if (hash(case.case_id) % 100) >= train_frac * 100 else train_dir
        (pool / f"{case.case_id}.json").write_text(
            json.dumps(case.model_dump(), indent=2, default=str), encoding="utf-8"
        )

    async def make(target: str, difficulty: str, demo: dict):
        expected = _expected_code(target)
        for attempt in range(max_attempts):
            async with semaphore:
                try:
                    case, _trace = await generator.generate_case(
                        difficulty=difficulty, diagnosis_target=target,
                        demographic_seed=demo,
                    )
                except Exception as exc:
                    rejected["generation_error"] += 1
                    click.echo(f"    error ({type(exc).__name__}) on {target[:28]}", err=True)
                    continue

            if not has_ground_truth(case.metadata):
                rejected["unlabelled"] += 1
                continue

            # The label is an input; a case whose emitted code contradicts it is the
            # generator drifting, and its label can no longer be trusted.
            emitted = str((case.metadata.get("ground_truth") or {}).get("dsm5_code") or "")
            if expected and expected not in emitted:
                rejected["label_mismatch"] += 1
                continue

            leaks = diagnosis_leak_terms(case)
            if leaks:
                rejected["leaked"] += 1
                continue

            case.metadata["gen_target"] = target
            case.metadata["gen_difficulty"] = difficulty
            case.metadata["gen_seed"] = seed
            case.metadata["gen_attempt"] = attempt + 1
            _persist(case)
            return case
        return None

    results = await asyncio.gather(*[make(t, d, s) for t, d, s in plan])
    accepted = [c for c in results if c is not None]

    by_target: dict[str, list] = {}
    for c in accepted:
        by_target.setdefault(c.metadata["gen_target"], []).append(c)

    n_train = len(list(train_dir.glob("*.json")))
    n_eval = len(list(eval_dir.glob("*.json")))
    click.echo(f"\nAccepted {len(accepted)}/{len(plan)}  ->  "
               f"{out_train} now holds {n_train}, {out_eval} holds {n_eval}")
    if rejected:
        click.echo(f"Rejected: {dict(rejected)}")
    click.echo("Class mix (accepted):")
    for target, cases in sorted(by_target.items(), key=lambda kv: -len(kv[1])):
        click.echo(f"  {len(cases):>3}  {target[:64]}")

    if not accepted:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
