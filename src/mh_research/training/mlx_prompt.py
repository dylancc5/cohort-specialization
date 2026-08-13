"""The one prompt used for both SFT-target generation and evaluation.

Why this module exists
----------------------
If the training prompt and the evaluation prompt differ at all, a fine-tune is
measuring prompt transfer rather than learning, and the result is uninterpretable.
Both sides import :func:`build_eval_messages` so they cannot drift.

It also owns the leak detector. An audit of the existing corpora found that the case
narrative names the case's own diagnosis in **10/10** dev cases and **8/10** held-out
cases -- the malingering case reads "the diagnostic impression points clearly towards
malingering, with no other differential diagnoses necessary". Those cases measure
reading comprehension far more than diagnosis, and a model fine-tuned on them can
learn to copy a leaked phrase. Every result computed from a corpus must therefore be
reported split by :func:`is_leaked`.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from src.mh_research.config.types import ChatMessage
from src.mh_research.evaluation.report_parsing import required_sections_instruction

if TYPE_CHECKING:
    from src.mh_research.config.types import DomainCase

#: ICD-10 Z03.89, "encounter for observation for other suspected diseases and
#: conditions ruled out". A *positive* token for "no diagnosable disorder".
#:
#: The corpus encodes that class with an empty or "n/a" code, which makes "correct"
#: mean "emitted no code at all" -- a truncated or broken model then scores correct on
#: exactly the class this experiment is trying to teach. Requiring an explicit token
#: makes abstention falsifiable, and it must be offered to every arm including the
#: untuned baseline, or the comparison is rigged.
NO_DIAGNOSIS_CODE = "Z03.89"

_ABSTENTION_INSTRUCTION = (
    "If the findings do not support any diagnosable disorder, say so explicitly in "
    f"Diagnostic Impressions and use code {NO_DIAGNOSIS_CODE}."
)

#: Phrases that assert a diagnosis *about this patient*. A hit only counts when the
#: phrase also appears in that case's own ground truth -- a differential list mentioning
#: "malingering" in a TBI case is legitimate clinical reasoning, not a leak.
#:
#: Bare etiology words ("vascular", "alzheimer") are deliberately absent. A vascular-NCD
#: case cannot be written without describing vascular risk factors, and "family history
#: of vascular dementia in her maternal grandmother" is context a real referral would
#: carry. Counting those as leaks rejected correctly-blinded generated cases.
_CONCLUSION_TERMS: tuple[str, ...] = (
    "malinger",
    "feign",
    "normal aging",
    "no diagnosable",
    "post-concussion syndrome",
    "postconcussion syndrome",
    "attention-deficit",
    "adhd",
    "learning disorder",
    "dyslex",
    "neurocognitive disorder",
    "major depressive disorder",
)

#: A diagnosis attributed to a relative is history, not the answer to this case.
_FAMILY_CONTEXT = re.compile(
    r"(family history|maternal|paternal|grandmother|grandfather|"
    r"\bmother\b|\bfather\b|sibling|\baunt\b|\buncle\b)[^.]{0,80}$",
    re.IGNORECASE,
)


def is_no_diagnosis_label(gt_code: str | None) -> bool:
    """Whether a ground-truth label means "no diagnosable disorder".

    That class is not written consistently anywhere in this project: the corpora
    contain ``""``, ``"n/a"`` and ``"no NCD"`` for it. Comparing a prediction against
    those strings literally can never succeed, so every normal-aging case would score
    zero no matter what the model produced -- silently, and precisely on the class this
    experiment exists to teach.

    The robust test is structural: if the label carries no parseable diagnostic code,
    it is the no-diagnosis class.
    """
    from src.mh_research.evaluation.dsm_codes import find_codes

    return not find_codes(str(gt_code or ""))


def build_system_prompt() -> str:
    """The system prompt shared by every arm and by SFT-target generation."""
    return (
        "You are an expert neuropsychologist. Analyze the case and produce a complete "
        "neuropsychological evaluation report.\n\n"
        + required_sections_instruction()
        + "\n\n"
        + _ABSTENTION_INSTRUCTION
    )


def build_eval_messages(case: "DomainCase") -> list[ChatMessage]:
    """Messages for one case.

    The user turn is ``case.raw_input`` and nothing else. ``structured_data`` is never
    included: it carries ``ground_truth`` inline, so serialising it into a prompt hands
    the model the answer.
    """
    return [
        ChatMessage(role="system", content=build_system_prompt()),
        ChatMessage(role="user", content=case.raw_input),
    ]


def diagnosis_leak_terms(case: "DomainCase") -> list[str]:
    """Terms from the case's own diagnosis that the narrative asserts about the patient.

    Empty means the narrative does not name its own answer. Mentions attributed to a
    relative are excluded -- they are history a real referral would carry, not a leak.
    """
    metadata = case.metadata or {}
    truth = metadata.get("ground_truth") or {}
    diagnosis = str(truth.get("primary_diagnosis") or "").lower()
    if not diagnosis:
        diagnosis = str(metadata.get("ground_truth_diagnosis") or "").lower()
    if not diagnosis:
        return []

    narrative = case.raw_input or ""
    lowered = narrative.lower()

    found: list[str] = []
    for term in _CONCLUSION_TERMS:
        if term not in diagnosis:
            continue
        for match in re.finditer(re.escape(term), lowered):
            if _FAMILY_CONTEXT.search(narrative[: match.start()]):
                continue  # attributed to a relative
            found.append(term)
            break
    return found


def is_leaked(case: "DomainCase") -> bool:
    """True when the case narrative names its own diagnosis."""
    return bool(diagnosis_leak_terms(case))
