"""STUB: MedAlign benchmark adapter."""

from __future__ import annotations


class MedAlignAdapter:
    """STUB: MedAlign adapter. Requires dataset download."""

    def load_cases(self, *args, **kwargs):
        raise NotImplementedError(
            "MedAlign dataset requires download and preprocessing. "
            "See: https://github.com/som-shahlab/medalign"
        )
