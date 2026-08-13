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

Generation runs **in-process and batched** via ``mlx_lm.batch_generate``. Measured on
this machine: 110s per case generating one at a time, 5s per case at batch size 8 -- a
20x difference that turns a 7-hour job into 25 minutes. Work is therefore organised as
whole passes over the case list (sample everything, keep what passes, re-sample the
rest) rather than case-by-case.

Usage:
    env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u DEEPSEEK_API_KEY \\
        uv run python scripts/mlx_build_sft.py --cases data/cases/mlx_train
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import seed_everything

BASE_MODEL = "mlx-community/Llama-3.1-8B-Instruct-4bit"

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
    "conclusion to support",
)


def _impressions_codes(text: str):
    """The scorer, verbatim: codes stated in Diagnostic Impressions."""
    from src.mh_research.evaluation.dsm_codes import find_codes
    from src.mh_research.evaluation.report_parsing import parse_report_sections

    parsed = parse_report_sections(text)
    section = parsed.get("diagnostic_impressions") or {}
    content = section.get("content", "") if isinstance(section, dict) else ""
    return find_codes(content), bool(content.strip())


def _accepts(text: str, gt_code: str, no_diagnosis_code: str) -> bool:
    """Whether a completion is a usable training target for this case."""
    from src.mh_research.training.mlx_prompt import is_no_diagnosis_label

    if any(m in text.lower() for m in _META_REFERENCES):
        return False

    codes, parsed_ok = _impressions_codes(text)
    if not parsed_ok:
        return False

    if is_no_diagnosis_label(gt_code):
        # Require the positive abstention token and no competing code. Accepting
        # "emitted no code" would let a truncated generation qualify as a correct
        # abstention -- the exact failure this class is meant to teach against.
        return bool(codes) and all(c == no_diagnosis_code for c in codes)

    return bool(codes) and codes[0] == gt_code


@click.command()
@click.option("--cases", default="data/cases/mlx_train", show_default=True)
@click.option("--out-dir", default="data/training/mlx_sft", show_default=True)
@click.option("--k", default=2, show_default=True, help="Rejection-sampling attempts")
@click.option("--valid-frac", default=0.15, show_default=True)
@click.option("--temperature", default=0.9, show_default=True)
@click.option("--max-tokens", default=1200, show_default=True)
@click.option("--limit", default=0, show_default=True,
              help="Cap cases, sampled round-robin across targets so the class mix "
                   "survives. 0 = all.")
@click.option("--seed", default=1337, show_default=True)
@click.option("--model", default=BASE_MODEL, show_default=True)
@click.option("--batch-size", default=8, show_default=True,
              help="Prompts per batch_generate call. 8 measured ~20x faster per case "
                   "than one-at-a-time on this hardware.")
def main(cases, out_dir, k, valid_frac, temperature, max_tokens, limit, seed, model,
         batch_size):
    seed_everything(seed)

    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    from src.mh_research.config.types import DomainCase
    from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata
    from src.mh_research.training.mlx_prompt import (
        NO_DIAGNOSIS_CODE,
        build_eval_messages,
        build_system_prompt,
    )

    case_files = sorted(Path(cases).glob("*.json"))
    if not case_files:
        raise click.ClickException(f"No cases in {cases}")

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "accepted.jsonl"

    # Resumable: this is an hour-plus of unattended compute and a crash must not
    # discard finished rows.
    done_ids = set()
    if progress_path.exists():
        for line in progress_path.read_text().splitlines():
            if line.strip():
                done_ids.add(json.loads(line)["case_id"])
        click.echo(f"Resuming: {len(done_ids)} row(s) already built")

    pending = []
    for f in case_files:
        data = json.loads(f.read_text())
        case = DomainCase(**{kk: v for kk, v in data.items() if kk in DomainCase.model_fields})
        if case.case_id not in done_ids:
            pending.append(case)

    if limit and len(pending) > limit:
        buckets: dict[str, list] = {}
        for c in pending:
            buckets.setdefault(c.metadata.get("gen_target", ""), []).append(c)
        ordered: list = []
        while len(ordered) < limit and any(buckets.values()):
            for key in list(buckets):
                if buckets[key] and len(ordered) < limit:
                    ordered.append(buckets[key].pop())
        pending = ordered
        click.echo(f"Capped to {len(pending)} case(s), balanced across targets")

    click.echo(f"Loading {model} ...")
    mlx_model, tokenizer = load(model)
    sampler = make_sampler(temp=temperature)
    stats = Counter()

    def _render(messages) -> str:
        return tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            add_generation_prompt=True, tokenize=False,
        )

    click.echo(f"Building targets for {len(pending)} case(s), k={k}, batch={batch_size} ...")
    started = time.time()

    def _encode(messages) -> list[int]:
        return tokenizer.apply_chat_template(
            [{"role": m.role, "content": m.content} for m in messages],
            add_generation_prompt=True,
        )

    def _run_batches(items, encode) -> dict:
        """Generate for every item, in batches. Returns {case_id: text}."""
        out_texts: dict = {}
        for start in range(0, len(items), batch_size):
            chunk = items[start:start + batch_size]
            prompts = [encode(c) for c in chunk]
            resp = batch_generate(mlx_model, tokenizer, prompts=prompts,
                                  max_tokens=max_tokens, sampler=sampler, verbose=False)
            texts = resp.texts if hasattr(resp, "texts") else list(resp)
            for case_obj, text in zip(chunk, texts):
                out_texts[case_obj.case_id] = text
            done = min(start + batch_size, len(items))
            click.echo(f"    {done}/{len(items)} generated "
                       f"({(time.time() - started) / max(done, 1):.1f}s/gen avg)")
        return out_texts

    truths = {c.case_id: ground_truth_from_metadata(c.metadata)["dsm5_code"] for c in pending}
    accepted_rows: dict = {}
    remaining = list(pending)

    # --- on-policy passes ---
    for attempt in range(k):
        if not remaining:
            break
        click.echo(f"  on-policy pass {attempt + 1}/{k} over {len(remaining)} case(s)")
        texts = _run_batches(remaining, lambda c: _encode(build_eval_messages(c)))
        still = []
        for case_obj in remaining:
            text = texts.get(case_obj.case_id, "")
            if _accepts(text, truths[case_obj.case_id], NO_DIAGNOSIS_CODE):
                accepted_rows[case_obj.case_id] = ("rejection", text)
                stats["rejection"] += 1
            else:
                still.append(case_obj)
        remaining = still

    # --- teacher-forced pass for whatever on-policy sampling could not reach ---
    if remaining:
        stats["rejection_exhausted"] = len(remaining)
        click.echo(f"  teacher-forced pass over {len(remaining)} case(s)")

        def _hinted(case_obj):
            truth = case_obj.metadata.get("ground_truth") or {}
            evidence = "\n".join(f"- {e}" for e in (truth.get("key_evidence") or []))
            system = (
                build_system_prompt()
                + "\n\nWrite the report as a clinician who has already reached the "
                "conclusion below. State it in Diagnostic Impressions with its code. "
                "Never mention that the conclusion was supplied to you and never refer "
                "to instructions -- write only the clinical report."
            )
            user = (
                f"{case_obj.raw_input}\n\n---\nCONCLUSION TO SUPPORT: "
                f"{truth.get('primary_diagnosis', '')} "
                f"(code {truths[case_obj.case_id] or NO_DIAGNOSIS_CODE})\n"
                f"KEY EVIDENCE:\n{evidence}"
            )
            return tokenizer.apply_chat_template(
                [{"role": "system", "content": system}, {"role": "user", "content": user}],
                add_generation_prompt=True,
            )

        texts = _run_batches(remaining, _hinted)
        for case_obj in remaining:
            text = texts.get(case_obj.case_id, "")
            if _accepts(text, truths[case_obj.case_id], NO_DIAGNOSIS_CODE):
                accepted_rows[case_obj.case_id] = ("teacher_forced", text)
                stats["teacher_forced"] += 1
            else:
                stats["failed"] += 1

    by_id = {c.case_id: c for c in pending}
    with progress_path.open("a") as fh:
        for case_id, (source, text) in accepted_rows.items():
            case_obj = by_id[case_id]
            # Paired with the ORDINARY eval prompt: the hinted one is discarded, so the
            # model never sees the answer in a training input.
            fh.write(json.dumps({
                "case_id": case_id,
                "prompt": tokenizer.apply_chat_template(
                    [{"role": m.role, "content": m.content}
                     for m in build_eval_messages(case_obj)],
                    add_generation_prompt=True, tokenize=False,
                ),
                "completion": text.strip(),
                "source": source,
                "gt_code": truths[case_id],
                "target": case_obj.metadata.get("gen_target", ""),
            }) + "\n")
    click.echo(f"  {dict(stats)}  in {(time.time() - started) / 60:.1f} min")

    rows = [json.loads(l) for l in progress_path.read_text().splitlines() if l.strip()]
    if not rows:
        raise click.ClickException("No usable SFT rows were produced.")

    rng = random.Random(seed)
    by_target: dict[str, list] = {}
    for r in rows:
        by_target.setdefault(r["target"], []).append(r)
    train, valid = [], []
    for _t, group in by_target.items():
        rng.shuffle(group)
        n_valid = max(1, round(len(group) * valid_frac)) if len(group) > 2 else 0
        valid.extend(group[:n_valid])
        train.extend(group[n_valid:])
    rng.shuffle(train)

    # Emit the CHAT format, not {"prompt","completion"}.
    #
    # mlx_lm's CompletionsDataset wraps the prompt in a *user* turn and then applies the
    # chat template to it. Our prompt is already a rendered chat template, so that path
    # double-templates -- training would see "<user><system>You are an expert...", text
    # that never occurs at inference. It also collapses the system turn into the user
    # turn, whereas the evaluator sends system and user separately.
    #
    # ChatDataset applies the template once over real roles, which is what makes the
    # training input byte-identical to the evaluation input.
    # Every case on disk, not just this run's pending set: accepted.jsonl accumulates
    # across resumed runs, and keying off `pending` silently dropped every row built by
    # an earlier invocation (87 accepted rows collapsed to 4 written).
    by_id_all = {}
    for f in case_files:
        data = json.loads(f.read_text())
        c = DomainCase(**{kk: v for kk, v in data.items() if kk in DomainCase.model_fields})
        by_id_all[c.case_id] = c
    for name, rowset in (("train", train), ("valid", valid)):
        lines = []
        for r in rowset:
            case_obj = by_id_all.get(r["case_id"])
            if case_obj is None:
                continue
            msgs = [{"role": m.role, "content": m.content}
                    for m in build_eval_messages(case_obj)]
            msgs.append({"role": "assistant", "content": r["completion"]})
            lines.append(json.dumps({"messages": msgs}))
        (out / f"{name}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    click.echo(f"\nWrote {len(train)} train / {len(valid)} valid to {out}")
    click.echo(f"Sources: {dict(Counter(r['source'] for r in rows))}")
    for target, group in sorted(by_target.items(), key=lambda kv: -len(kv[1])):
        click.echo(f"  {len(group):>3}  {target[:50]:<52} "
                   f"{dict(Counter(r['source'] for r in group))}")


if __name__ == "__main__":
    main()
