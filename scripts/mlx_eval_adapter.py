#!/usr/bin/env python3
"""Score base vs LoRA on held-out cases. Local only, no API calls.

Design notes that matter for interpreting the output
----------------------------------------------------
* Both arms get the *same* prompt from ``mlx_prompt.build_eval_messages`` -- including
  the abstention instruction. Offering Z03.89 only to the tuned model would rig the
  comparison.
* Abstention is scored on a **positive token**, not on the absence of a code. The corpus
  encodes "no diagnosable disorder" as an empty or "n/a" code, so scoring absence would
  mark a truncated or broken generation correct on exactly the class being taught.
  ``parse_failure_rate`` is reported alongside so degradation cannot masquerade as
  abstention.
* Every accuracy is reported split by whether the case narrative names its own
  diagnosis. **The non-leaked number is the honest one**: 8/10 of the original held-out
  cases state their own answer.
* Generation is greedy (temp 0) and the model is loaded once per arm, so the arms are
  paired case-by-case and a McNemar test is meaningful.

Usage:
    env -u OPENAI_API_KEY -u ANTHROPIC_API_KEY -u DEEPSEEK_API_KEY \\
        uv run python scripts/mlx_eval_adapter.py \\
            --cases data/cases/holdout --adapter adapters/neuro_lora
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import seed_everything

BASE_MODEL = "mlx-community/Llama-3.1-8B-Instruct-4bit"

#: The model's default wrong answer, and the true base rate of that code in a corpus
#: rotated uniformly over the 10 targets (331.83 is correct for 3 of them).
DEFAULT_CODE = "331.83"
DEFAULT_CODE_BASE_RATE = 0.30


def _load_cases(cases_dir: str):
    from src.mh_research.config.types import DomainCase

    out = []
    for f in sorted(Path(cases_dir).glob("*.json")):
        data = json.loads(f.read_text())
        out.append(DomainCase(**{k: v for k, v in data.items() if k in DomainCase.model_fields}))
    return out


def _predicted(text: str) -> tuple[str, bool]:
    """(code stated in Diagnostic Impressions, whether the section parsed at all)."""
    from src.mh_research.evaluation.dsm_codes import find_codes
    from src.mh_research.evaluation.report_parsing import parse_report_sections

    parsed = parse_report_sections(text)
    section = parsed.get("diagnostic_impressions") or {}
    content = section.get("content", "") if isinstance(section, dict) else ""
    if not content.strip():
        return "", False
    codes = find_codes(content)
    return (codes[0] if codes else ""), True


def _is_correct(pred: str, gt_code: str, parsed_ok: bool, no_dx: str) -> bool:
    """Correctness, with abstention scored positively.

    The no-diagnosis class is detected structurally rather than by string comparison:
    the corpora spell it "", "n/a" AND "no NCD", so matching literally would score every
    such case wrong regardless of the model's answer.
    """
    from src.mh_research.training.mlx_prompt import is_no_diagnosis_label

    if not is_no_diagnosis_label(gt_code):
        return pred == gt_code
    # Require the explicit token AND a section that actually parsed, so a truncated
    # generation cannot masquerade as a correct abstention.
    return parsed_ok and pred == no_dx


def _mcnemar(base_correct: list[bool], tuned_correct: list[bool]) -> dict:
    """Exact binomial McNemar. n is small; the chi-square approximation is not valid."""
    from math import comb

    b = sum(1 for x, y in zip(base_correct, tuned_correct) if x and not y)  # lost
    c = sum(1 for x, y in zip(base_correct, tuned_correct) if y and not x)  # gained
    n = b + c
    if n == 0:
        return {"gained": c, "lost": b, "p_value": 1.0, "note": "no discordant pairs"}
    tail = sum(comb(n, i) for i in range(min(b, c) + 1)) / (2 ** n)
    return {"gained": c, "lost": b, "p_value": min(1.0, 2 * tail)}


@click.command()
@click.option("--cases", default="data/cases/holdout", show_default=True)
@click.option("--adapter", default="adapters/neuro_lora", show_default=True)
@click.option("--base-model", default=BASE_MODEL, show_default=True)
@click.option("--max-tokens", default=1600, show_default=True)
@click.option("--output", default="data/results/lora_eval.json", show_default=True)
@click.option("--seed", default=1337, show_default=True)
@click.option("--skip-base", is_flag=True, help="Reuse a previous base-arm result")
@click.option("--batch-size", default=8, show_default=True)
def main(cases, adapter, base_model, max_tokens, output, seed, skip_base, batch_size):
    seed_everything(seed)

    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata
    from src.mh_research.training.mlx_prompt import (
        NO_DIAGNOSIS_CODE,
        build_eval_messages,
        is_leaked,
        is_no_diagnosis_label,
    )

    case_list = _load_cases(cases)
    if not case_list:
        raise click.ClickException(f"No cases in {cases}")
    click.echo(f"{len(case_list)} case(s) from {cases}")

    arms: dict[str, str | None] = {"base": None}
    if adapter and Path(adapter).exists():
        arms["lora"] = adapter
    else:
        click.echo(f"WARNING: adapter {adapter} not found; running base only", err=True)

    results: dict[str, list[dict]] = {}
    for arm, adapter_path in arms.items():
        if arm == "base" and skip_base:
            continue
        click.echo(f"\n--- arm: {arm} ---")
        model, tokenizer = load(base_model, adapter_path=adapter_path)
        # Greedy, so the arms are comparable case-by-case and the only difference
        # between them is the adapter.
        sampler = make_sampler(temp=0.0)

        # Batched: measured 5s per case at batch 8 versus ~110s one at a time, which is
        # the difference between a 3-hour evaluation and a 10-minute one.
        texts_by_id: dict[str, str] = {}
        for start in range(0, len(case_list), batch_size):
            chunk = case_list[start:start + batch_size]
            prompts = [
                tokenizer.apply_chat_template(
                    [{"role": m.role, "content": m.content}
                     for m in build_eval_messages(c)],
                    add_generation_prompt=True,
                )
                for c in chunk
            ]
            resp = batch_generate(model, tokenizer, prompts=prompts,
                                  max_tokens=max_tokens, sampler=sampler, verbose=False)
            out_texts = resp.texts if hasattr(resp, "texts") else list(resp)
            for c, t in zip(chunk, out_texts):
                texts_by_id[c.case_id] = t
            click.echo(f"    {min(start + batch_size, len(case_list))}/{len(case_list)}")

        rows = []
        for i, case in enumerate(case_list, 1):
            text = texts_by_id.get(case.case_id, "")
            gt = ground_truth_from_metadata(case.metadata)
            pred, parsed_ok = _predicted(text)
            rows.append({
                "case_id": case.case_id,
                "gt_code": gt["dsm5_code"],
                "gt_diagnosis": gt["diagnosis"],
                "predicted_code": pred,
                "parsed": parsed_ok,
                "leaked": is_leaked(case),
                "correct": _is_correct(pred, gt["dsm5_code"], parsed_ok, NO_DIAGNOSIS_CODE),
                "report_words": len(text.split()),
                # Persist the full generation. Prior runs stored only metrics, which is
                # why 2,345 earlier reports are unrecoverable and failures could not be
                # diagnosed without paying to re-run.
                "report_text": text,
            })
            mark = "OK " if rows[-1]["correct"] else "   "
            click.echo(f"  {mark}{case.case_id[-8:]}  gt={gt['dsm5_code'] or '(none)':<8} "
                       f"pred={pred or '(none)':<8}")
        results[arm] = rows
        del model, tokenizer

    summary = {}
    for arm, rows in results.items():
        n = len(rows)
        leaked = [r for r in rows if r["leaked"]]
        clean = [r for r in rows if not r["leaked"]]
        preds = [r["predicted_code"] for r in rows]
        summary[arm] = {
            "n": n,
            "exact_code_acc": sum(r["correct"] for r in rows) / n,
            "acc_leaked": (sum(r["correct"] for r in leaked) / len(leaked)) if leaked else None,
            "acc_nonleaked": (sum(r["correct"] for r in clean) / len(clean)) if clean else None,
            "n_leaked": len(leaked),
            "n_nonleaked": len(clean),
            "rate_331_83": preds.count(DEFAULT_CODE) / n,
            "over_diag_331": preds.count(DEFAULT_CODE) / n - DEFAULT_CODE_BASE_RATE,
            "recall_V65_2": sum(
                1 for r in rows if r["gt_code"] == "V65.2" and r["correct"]
            ),
            "n_V65_2": sum(1 for r in rows if r["gt_code"] == "V65.2"),
            "recall_no_diagnosis": sum(
                1 for r in rows if is_no_diagnosis_label(r["gt_code"]) and r["correct"]
            ),
            "n_no_diagnosis": sum(
                1 for r in rows if is_no_diagnosis_label(r["gt_code"])
            ),
            "parse_failure_rate": sum(1 for r in rows if not r["parsed"]) / n,
            "mean_report_words": sum(r["report_words"] for r in rows) / n,
            "prediction_histogram": dict(Counter(p or "(none)" for p in preds).most_common()),
        }

    if "base" in results and "lora" in results:
        summary["mcnemar"] = _mcnemar(
            [r["correct"] for r in results["base"]],
            [r["correct"] for r in results["lora"]],
        )

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(
        {"cases_dir": cases, "adapter": adapter, "base_model": base_model,
         "seed": seed, "summary": summary, "per_case": results},
        indent=2), encoding="utf-8")

    click.echo("\n=== SUMMARY ===")
    for arm, s in summary.items():
        if arm == "mcnemar":
            continue
        click.echo(
            f"  {arm:<6} acc={s['exact_code_acc']:.2f}  "
            f"nonleaked={s['acc_nonleaked'] if s['acc_nonleaked'] is None else round(s['acc_nonleaked'],2)}  "
            f"331.83_rate={s['rate_331_83']:.2f}  "
            f"V65.2={s['recall_V65_2']}/{s['n_V65_2']}  "
            f"noDx={s['recall_no_diagnosis']}/{s['n_no_diagnosis']}  "
            f"parse_fail={s['parse_failure_rate']:.2f}"
        )
    if "mcnemar" in summary:
        click.echo(f"  McNemar: {summary['mcnemar']}")
    click.echo(f"\nWritten: {out}")


if __name__ == "__main__":
    main()
