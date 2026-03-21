"""Utility for comparing clinical position strings by word-overlap similarity."""
from __future__ import annotations


def positions_agree(pos_a: str, pos_b: str, threshold: float = 0.60) -> bool:
    """Return True if two position strings share enough word overlap to be considered agreement.

    Uses Jaccard similarity on word sets. A threshold of 0.60 means 60% of the
    combined vocabulary must be shared.
    """
    words_a = set(pos_a.lower().split())
    words_b = set(pos_b.lower().split())
    if not words_a or not words_b:
        return False
    intersection = len(words_a & words_b)
    union = len(words_a | words_b)
    return (intersection / union) >= threshold if union > 0 else False
