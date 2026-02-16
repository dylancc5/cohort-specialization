"""STUB: EHRSHOT benchmark adapter."""

from __future__ import annotations


class EHRSHOTAdapter:
    """STUB: EHRSHOT adapter. Requires dataset download."""

    def load_cases(self, *args, **kwargs):
        raise NotImplementedError(
            "EHRSHOT dataset requires download and preprocessing. "
            "See: https://huggingface.co/datasets/StanfordShahLab/ehrshot-benchmark"
        )
