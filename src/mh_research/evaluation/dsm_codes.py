"""One definition of what a DSM-5 / ICD diagnostic code looks like.

The pattern was ``[A-Z]?\\d{2,3}\\.\\d{1,2}``, which allows a two-digit stem and an
optional letter. Every neuropsychological report is dense with decimals that fit it:

    "Trail Making A = 36.5 seconds"  -> 36.5
    "TMT-B 82.0 seconds"             -> 82.0
    "PHQ-9 = 11.5"                   -> 11.5

So report.dsm5_codes was polluted with test scores, guideline_adherence awarded its
"cites DSM-5 codes" quarter-point to any report mentioning a Trail Making time, and
any consumer taking the *first* extracted code got a reaction time instead of a
diagnosis.

Real codes have one of two shapes:
  * ICD-9-CM / DSM-5 numeric: three digits, then one or two decimals -- 331.83, 294.11
  * ICD-10 / V-codes: a letter, two digits, optionally decimals -- F07.81, V65.2

Two-digit numeric stems do not occur, which is what makes the false positives
avoidable.
"""

from __future__ import annotations

import re

#: Matches 331.83, 294.11, 315.00, F07.81, F41.1, V65.2 -- and not 36.5 or 82.0.
DSM_CODE_PATTERN = r"\b(?:[A-Z]\d{2}(?:\.\d{1,2})?|\d{3}\.\d{1,2})\b"

_DSM_CODE_RE = re.compile(DSM_CODE_PATTERN)


def find_codes(text: str) -> list[str]:
    """Return every diagnostic code in ``text``, in order, deduplicated."""
    return list(dict.fromkeys(_DSM_CODE_RE.findall(text or "")))


def find_first_code(text: str) -> str:
    """Return the first diagnostic code in ``text``, or "" when there is none."""
    match = _DSM_CODE_RE.search(text or "")
    return match.group(0) if match else ""
