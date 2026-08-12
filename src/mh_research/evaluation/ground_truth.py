"""Ground-truth extraction from case metadata.

Case JSON stores the label under ``metadata.ground_truth_diagnosis``. Reading any
other key yields an empty dict, and :func:`diagnostic_accuracy` returns a constant
0.5 for an empty ground truth -- which looks like a real score rather than a missing
one. run_ablation.py read ``metadata.ground_truth`` (a key that has never existed in
any case file), so every ablation arm scored an identical 0.5 and the sweep appeared
to show that no component mattered.

This module is the single definition, so the evaluation and ablation paths cannot
drift apart again.
"""

from __future__ import annotations

import re

from src.mh_research.evaluation.dsm_codes import find_codes, find_first_code
_GROUND_TRUTH_KEY = "ground_truth_diagnosis"

# Stems, not whole words: the DSM's own names are "Major Depressive Disorder" and
# "Generalized Anxiety Disorder", so matching "depression" missed the canonical
# spelling of the diagnosis it was meant to catch and returned "unknown" -- which
# scores as a category miss against a correct answer.
_CATEGORY_KEYWORDS = {
    "neurocognitive": (
        "neurocognitive", "dementia", "alzheimer", "amnestic", "cognitive disorder",
    ),
    "psychiatric": (
        # "traumatic stress" rather than "post-traumatic stress" so the unhyphenated
        # "Posttraumatic" matches too. It stays clear of "traumatic brain injury".
        "depress", "anxi", "adhd", "attention-deficit", "ptsd", "traumatic stress",
        "bipolar", "psychotic", "schizophren", "somatic symptom",
    ),
    # diagnostic_accuracy has always scored a "normal" category, but infer_category
    # could never produce one, so a correct "no diagnosable disorder" finding had no
    # way to be marked correct.
    "normal": (
        "normal aging", "no diagnosable", "no diagnosis", "within normal limits",
        "no disorder", "not clinically significant",
    ),
}


def extract_dsm5_code(diagnosis_text: str) -> str:
    """Pull a DSM-5 code (e.g. ``331.83``, ``F02.80``) out of free-text diagnosis.

    Returns "" when the diagnosis carries no code. It used to fall back to the raw
    text, which put a whole sentence where a code belongs: a legitimately codeless
    label like "Normal aging with no diagnosable NCD" became the expected *code*,
    matched nothing, and skipped diagnostic_accuracy's category fallback -- scoring
    0.0 for a correct "no diagnosis" answer.
    """
    return find_first_code(diagnosis_text)


def infer_category(diagnosis_text: str) -> str:
    """Bucket a diagnosis into the coarse categories :mod:`metrics` scores against."""
    lowered = diagnosis_text.lower()
    for category, keywords in _CATEGORY_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return category
    return "unknown"


def _from_nested(metadata: dict) -> dict | None:
    """Read the nested ``metadata.ground_truth`` form, or None if absent.

    Two label schemas exist in this repo and both are legitimate. Hand-written
    neuropsychology cases use flat ``ground_truth_diagnosis`` /
    ``ground_truth_primary_findings``. The synthetic generator -- and the legal and
    financial cases -- nest a richer dict under ``ground_truth``:

        {"primary_diagnosis": ..., "dsm5_code": ..., "key_evidence": [...], ...}

    Reading only the flat form left every generated case unlabelled, and an unlabelled
    case scores the constant 0.5 in :func:`diagnostic_accuracy` -- which looks like a
    mediocre result rather than a missing one, and would have made a whole eval corpus
    silently worthless.
    """
    nested = metadata.get("ground_truth")
    if not isinstance(nested, dict) or not nested:
        return None

    diagnosis = str(nested.get("primary_diagnosis", "") or "")
    code = str(nested.get("dsm5_code", "") or "")
    if not diagnosis and not code:
        return None

    return {
        # Prefer the explicit code; fall back to digging one out of the text.
        "dsm5_code": code or extract_dsm5_code(diagnosis),
        "diagnosis": diagnosis,
        "category": infer_category(f"{diagnosis} {code}"),
        "primary_findings": nested.get("key_evidence", []) or [],
    }


def ground_truth_from_metadata(metadata: dict) -> dict:
    """Build the ground-truth dict :func:`compute_all_metrics` expects.

    Accepts either label schema (see :func:`_from_nested`). Returns empty strings
    rather than raising when the case carries no label; callers that need to
    distinguish labelled from unlabelled cases should use :func:`has_ground_truth`.
    """
    diagnosis = metadata.get(_GROUND_TRUTH_KEY, "") or ""
    if diagnosis:
        return {
            "dsm5_code": extract_dsm5_code(diagnosis),
            "diagnosis": diagnosis,
            "category": infer_category(diagnosis),
            "primary_findings": metadata.get("ground_truth_primary_findings", []),
        }

    nested = _from_nested(metadata)
    if nested is not None:
        return nested

    return {
        "dsm5_code": "",
        "diagnosis": "",
        "category": "unknown",
        "primary_findings": metadata.get("ground_truth_primary_findings", []),
    }


def has_ground_truth(metadata: dict) -> bool:
    """True when the case carries a usable diagnosis label, in either schema."""
    return bool(metadata.get(_GROUND_TRUTH_KEY)) or _from_nested(metadata) is not None
