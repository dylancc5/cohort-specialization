#!/usr/bin/env python3
"""Fetch a real, licensed RAG corpus into data/raw/.

Why this dataset
----------------
The knowledge base was five synthetic paragraphs tagged ``source: synthetic_demo``
(~3.3 KB), which undercuts the project's central claim that RAG plus specialization
beats generic prompting.

zou-lab/MedCaseReasoning (MIT, derived from the PubMed Central Open Access subset) is
the best fit available without a data-use agreement: 14.5K real clinical cases, each
with a clinician-written ``diagnostic_reasoning`` trace and a ``final_diagnosis``.
No registration, no lead time, redistributable.

What it is NOT
--------------
It is general medicine, not neuropsychology, and its cases carry no standardized test
batteries (WAIS-IV, WMS-IV). It is therefore used here as *reference literature for
retrieval*, never as evaluation cases -- feeding a dermatology case report through a
NeuropsychReport schema would score near-zero for a structural reason and read like a
finding. Evaluation cases come from the synthetic generator, which produces the right
schema with known labels.

The --filter default narrows to neurological and psychiatric cases so retrieval is at
least topically adjacent to the domain.

Usage:
    python scripts/fetch_rag_corpus.py --limit 400
    python scripts/seed_rag.py --corpus data/raw
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

PARQUET_URL = (
    "https://huggingface.co/datasets/zou-lab/MedCaseReasoning/resolve/"
    "refs%2Fconvert%2Fparquet/default/{split}/0000.parquet"
)

#: Terms that mark a case as neurological/psychiatric. Matched against title +
#: diagnosis, not the full text, so an incidental mention does not pull in a case.
_DOMAIN_TERMS = (
    "brain", "neuro", "cerebr", "cognit", "dementia", "alzheimer", "parkinson",
    "epilep", "seizure", "stroke", "encephal", "meningi", "traumatic brain",
    "concussion", "memory", "aphasia", "psychiatr", "depress", "anxiety",
    "psychosis", "schizophren", "bipolar", "delirium", "multiple sclerosis",
    "myasthen", "neuropath", "headache", "migraine",
)


def _is_domain_relevant(row: dict) -> bool:
    haystack = f"{row.get('title', '')} {row.get('final_diagnosis', '')}".lower()
    return any(term in haystack for term in _DOMAIN_TERMS)


def _to_document(row: dict) -> str:
    """Render one case as a retrievable document.

    Keeps the clinician's reasoning: that is the part worth retrieving, since the
    pipeline is being asked to reason diagnostically rather than recall facts.
    """
    parts = [
        f"# {row.get('title', 'Untitled case')}",
        f"Source: PMC {row.get('pmcid', '')} ({row.get('journal', '')}, "
        f"{row.get('publication_date', '')})",
        f"URL: {row.get('article_link', '')}",
        "",
        "## Case Presentation",
        (row.get("case_prompt") or "").strip(),
        "",
        "## Diagnostic Reasoning",
        (row.get("diagnostic_reasoning") or "").strip(),
        "",
        "## Final Diagnosis",
        (row.get("final_diagnosis") or "").strip(),
    ]
    return "\n".join(parts).strip()


def _slug(text: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return (cleaned or fallback)[:60]


@click.command()
@click.option("--split", default="train", type=click.Choice(["train", "test", "val"]),
              show_default=True)
@click.option("--limit", default=400, show_default=True,
              help="Max documents to write (0 = no limit)")
@click.option("--output-dir", default="data/raw", show_default=True)
@click.option("--filter/--no-filter", "do_filter", default=True, show_default=True,
              help="Keep only neurological/psychiatric cases")
def main(split: str, limit: int, output_dir: str, do_filter: bool) -> None:
    try:
        import pandas as pd
    except ImportError:
        click.echo("pandas is required: uv pip install pandas pyarrow", err=True)
        sys.exit(1)

    url = PARQUET_URL.format(split=split)
    click.echo(f"Reading {url}")
    try:
        frame = pd.read_parquet(url)
    except Exception as exc:
        # A failed download must not look like an empty corpus.
        click.echo(f"Error: could not read the dataset: {exc}", err=True)
        click.echo("Set HF_TOKEN in .env if you are being rate limited.", err=True)
        sys.exit(1)

    rows = frame.to_dict("records")
    click.echo(f"  {len(rows)} rows in split '{split}'")

    if do_filter:
        rows = [r for r in rows if _is_domain_relevant(r)]
        click.echo(f"  {len(rows)} neurological/psychiatric after filtering")

    if not rows:
        click.echo("Error: no rows survived filtering; refusing to write an empty corpus.",
                   err=True)
        sys.exit(1)

    if limit:
        rows = rows[:limit]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written = 0
    for i, row in enumerate(rows):
        doc = _to_document(row)
        if len(doc.split()) < 50:
            continue
        name = f"pmc_{_slug(row.get('pmcid', ''), str(i))}.md"
        (out / name).write_text(doc, encoding="utf-8")
        written += 1

    manifest = {
        "source": "zou-lab/MedCaseReasoning",
        "license": "MIT",
        "provenance": "PubMed Central Open Access subset",
        "split": split,
        "filtered_to_neuro_psych": do_filter,
        "documents_written": written,
    }
    (out / "_corpus_manifest.json").write_text(json.dumps(manifest, indent=2))

    click.echo(f"Wrote {written} documents to {out}/")
    click.echo(f"Next: python scripts/seed_rag.py --corpus {out}")


if __name__ == "__main__":
    main()
