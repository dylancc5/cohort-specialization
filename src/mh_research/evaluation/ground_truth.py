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

_GROUND_TRUTH_KEY = "ground_truth_diagnosis"

_CATEGORY_KEYWORDS = {
    "neurocognitive": ("neurocognitive", "dementia"),
    "psychiatric": ("depression", "anxiety", "adhd", "ptsd"),
}


def extract_dsm5_code(diagnosis_text: str) -> str:
    """Pull a DSM-5 code (e.g. ``331.83``, ``F02.80``) out of free-text diagnosis.

    Falls back to the raw text when no code is present, so keyword-based category
    matching downstream still has something to work with.
    """
    match = re.search(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", diagnosis_text)
    return match.group(0) if match else diagnosis_text


def infer_category(diagnosis_text: str) -> str:
    """Bucket a diagnosis into the coarse categories :mod:`metrics` scores against."""
    lowered = diagnosis_text.lower()
    for category, keywords in _CATEGORY_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return category
    return "unknown"


def ground_truth_from_metadata(metadata: dict) -> dict:
    """Build the ground-truth dict :func:`compute_all_metrics` expects.

    Returns empty strings rather than raising when the case carries no label; callers
    that need to distinguish labelled from unlabelled cases should use
    :func:`has_ground_truth`.
    """
    diagnosis = metadata.get(_GROUND_TRUTH_KEY, "") or ""
    return {
        "dsm5_code": extract_dsm5_code(diagnosis),
        "diagnosis": diagnosis,
        "category": infer_category(diagnosis),
        "primary_findings": metadata.get("ground_truth_primary_findings", []),
    }


def has_ground_truth(metadata: dict) -> bool:
    """True when the case carries a usable diagnosis label."""
    return bool(metadata.get(_GROUND_TRUTH_KEY))
