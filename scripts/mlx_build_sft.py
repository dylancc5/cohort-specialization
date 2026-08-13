#!/usr/bin/env python3
"""Build SFT targets for the local LoRA run. No API calls.

Two sources, in priority order.

**Rejection sampling (on-policy).** Sample the base model with the *evaluation* prompt
and keep a completion only if it round-trips the real scorer. On-policy targets keep
SFT a low-KL nudge that re-weights behaviour the model already has, which is exactly
the intervention the evidence supports: the model is consistently wrong, not incapable.

**Teacher forcing (fallback).** Rejection sampling returns nothing for the classes the
model never produces -- malingering and no-diagnosis -- which are the whole point of the
experiment. For those, regenerate with a prompt that supplies the answer, then *discard
that prompt* and pair the completion with the ordinary evaluation prompt. Two guards
apply: the same scorer round-trip, and a meta-reference filter, because a completion
that says "based on the provided diagnosis" only makes sense with the answer in context
and teaches the model to hallucinate a referent at inference time.

Every row records its source. If a downstream gain is carried entirely by teacher-forced
rows, that is a weaker claim -- distillation from a hinted teacher -- and must be said.

Usage:
    env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u DEEPSEEK_API_KEY \\
        uv run python scripts/mlx_build_sft.py --cases data/cases/mlx_train
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import seed_everything

#: Phrases that betray the answer having been in the generating prompt. A completion
#: containing one of these is unusable: at inference there is no such referent.
_META_REFERENCES = (
    "provided diagnosis",
    "given diagnosis",
    "as given",
    "the correct answer",
    "you told me",
    "stated diagnosis",
    "per the prompt",
    "based on the diagnosis of",
    "the target diagnosis",
    "as specified",
    "as instructed",
)


def _extract_code(text: str) -> str:
    """The scorer, verbatim: code stated in Diagnostic Impressions."""
    from src.mh_research.evaluation.dsm_codes import find_codes
    from src.mh_research.evaluation.report_parsing import parse_report_sections

    parsed = parse_report_sections(text)
    impressions = parsed.get("diagnostic_impressions") or {}
    content = impressions.get("content", "") if isinstance(impressions, dict) else ""
    codes = find_codes(content)
    return codes[0] if codes else ""


def _accepts(text: str, gt_code: str, no_diagnosis_code: str) -> bool:
    """Whether a completion is a usable target for this case."""
    from src.mh_research.evaluation.dsm_codes import find_codes

    if any(m in text.lower() for m in _META_REFERENCES):
        return False

    from src.mh_research.training.mlx_prompt import is_no_diagnosis_label

    if is_no_diagnosis_label(gt_code):
        # The no-diagnosis class: require the positive abstention token, and require
        # that no competing diagnostic code was also emitted. Accepting "emitted no
        # code" would let a truncated generation qualify.
        from src.mh_research.evaluation.report_parsing import parse_report_sections

        parsed = parse_report_sections(text)
        impressions = parsed.get("diagnostic_impressions") or {}
        content = impressions.get("content", "") if isinstance(impressions, dict) else ""
        codes = find_codes(content)
        return no_diagnosis_code in codes and all(c == no_diagnosis_code for c in codes)

    return _extract_code(text) == gt_code


@click.command()
@click.option("--cases", default="data/cases/mlx_train", show_default=True)
@click.option("--out-dir", default="data/training/mlx_sft", show_default=True)
@click.option("--k", default=4, show_default=True, help="Rejection-sampling attempts")
@click.option("--valid-frac", default=0.15, show_default=True)
@click.option("--temperature", default=0.9, show_default=True)
@click.option("--concurrency", default=2, show_default=True)
@click.option("--seed", default=1337, show_default=True)
def main(cases, out_dir, k, valid_frac, temperature, concurrency, seed):
    seed_everything(seed)
    asyncio.run(_run(cases, out_dir, k, valid_frac, temperature, concurrency, seed))


async def _run(cases_dir, out_dir, k, valid_frac, temperature, concurrency, seed):
    import random

    from src.mh_research.config.models import ModelConfig
    from src.mh_research.config.types import ChatMessage, DomainCase
    from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata
    from src.mh_research.models.mlx_client import MLXClient
    from src.mh_research.training.mlx_prompt import (
        NO_DIAGNOSIS_CODE,
        build_eval_messages,
        build_system_prompt,
    )

    case_files = sorted(Path(cases_dir).glob("*.json"))
    if not case_files:
        raise click.ClickException(f"No cases in {cases_dir}")

    cfg = ModelConfig(
        name="mlx_sft", provider="local",
        model_id="mlx-community/Llama-3.1-8B-Instruct-4bit",
        role="analytical_reasoner", max_tokens=1800, temperature=temperature,
        metadata={"backend": "mlx", "api_base": "http://localhost:8080/v1"},
    )
    client = MLXClient(cfg)
    semaphore = asyncio.Semaphore(concurrency)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "accepted.jsonl"
    # Resumable: a long unattended run must not lose everything to one crash.
    done_ids = set()
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["case_id"])
        click.echo(f"Resuming: {len(done_ids)} case(s) already accepted")

    stats = Counter()

    async def complete(messages) -> str:
        async with semaphore:
            resp = await client.complete_with_retry(messages)
        return resp.content

    async def build_row(case: DomainCase):
        gt = ground_truth_from_metadata(case.metadata)
        gt_code = gt["dsm5_code"]
        eval_messages = build_eval_messages(case)

        # --- on-policy rejection sampling ---
        for _ in range(k):
            text = await complete(eval_messages)
            if _accepts(text, gt_code, NO_DIAGNOSIS_CODE):
                stats["rejection"] += 1
                return _row(case, eval_messages, text, "rejection", gt_code)
        stats["rejection_exhausted"] += 1

        # --- teacher forcing, prompt discarded afterwards ---
        truth = case.metadata.get("ground_truth") or {}
        evidence = "\n".join(f"- {e}" for e in (truth.get("key_evidence") or []))
        hinted = [
            ChatMessage(
                role="system",
                content=(
                    build_system_prompt()
                    + "\n\nWrite the report as a clinician who has already reached the "
                    "conclusion below. State it in Diagnostic Impressions with its code. "
                    "Never mention that the conclusion was supplied to you, and never "
                    "refer to instructions or a prompt -- write only the clinical report."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    f"{case.raw_input}\n\n---\nCONCLUSION TO SUPPORT: "
                    f"{truth.get('primary_diagnosis', '')} "
                    f"(code {gt_code or NO_DIAGNOSIS_CODE})\n"
                    f"KEY EVIDENCE:\n{evidence}"
                ),
            ),
        ]
        for _ in range(2):
            text = await complete(hinted)
            if _accepts(text, gt_code, NO_DIAGNOSIS_CODE):
                stats["teacher_forced"] += 1
                # Pair with the ORDINARY prompt -- the hinted one is discarded.
                return _row(case, eval_messages, text, "teacher_forced", gt_code)
        stats["failed"] += 1
        return None

    def _row(case, messages, completion, source, gt_code):
        return {
            "case_id": case.case_id,
            "prompt": messages[0].content + "\n\n" + messages[1].content,
            "completion": completion.strip(),
            "source": source,
            "gt_code": gt_code,
            "target": case.metadata.get("gen_target", ""),
        }

    pending = []
    for f in case_files:
        data = json.loads(f.read_text())
        case = DomainCase(**{kk: v for kk, v in data.items() if kk in DomainCase.model_fields})
        if case.case_id in done_ids:
            continue
        pending.append(case)

    click.echo(f"Building targets for {len(pending)} case(s), k={k} ...")
    with progress_path.open("a") as fh:
        for i, case in enumerate(pending, 1):
            row = await build_row(case)
            if row is not None:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
            if i % 10 == 0:
                click.echo(f"  {i}/{len(pending)}  {dict(stats)}")

    rows = [json.loads(l) for l in progress_path.read_text().splitlines() if l.strip()]
    if not rows:
        raise click.ClickException("No usable SFT rows were produced.")

    # Stratify the validation split by target so both halves keep the class mix.
    rng = random.Random(seed)
    by_target: dict[str, list] = {}
    for r in rows:
        by_target.setdefault(r["target"], []).append(r)
    train, valid = [], []
    for _target, group in by_target.items():
        rng.shuffle(group)
        n_valid = max(1, round(len(group) * valid_frac)) if len(group) > 2 else 0
        valid.extend(group[:n_valid])
        train.extend(group[n_valid:])
    rng.shuffle(train)

    for name, rowset in (("train", train), ("valid", valid)):
        (out / f"{name}.jsonl").write_text(
            "\n".join(json.dumps({"prompt": r["prompt"], "completion": r["completion"]})
                      for r in rowset) + "\n",
            encoding="utf-8",
        )

    click.echo(f"\nWrote {len(train)} train / {len(valid)} valid to {out}")
    click.echo(f"Sources: {dict(Counter(r['source'] for r in rows))}")
    click.echo("Class mix:")
    for target, group in sorted(by_target.items(), key=lambda kv: -len(kv[1])):
        srcs = Counter(r["source"] for r in group)
        click.echo(f"  {len(group):>3}  {target[:52]:<54} {dict(srcs)}")


if __name__ == "__main__":
    main()
