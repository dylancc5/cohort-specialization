"""The train prompt and the eval prompt must be the same prompt.

If they differ at all, a fine-tune measures prompt transfer rather than learning.
These tests also pin the leak detector, because an audit found the case narrative
names its own diagnosis in 10/10 dev and 8/10 held-out cases.
"""

import glob
import json

import pytest

from src.mh_research.config.types import DomainCase
from src.mh_research.training.mlx_prompt import (
    NO_DIAGNOSIS_CODE,
    build_eval_messages,
    build_system_prompt,
    diagnosis_leak_terms,
    is_leaked,
)


def _load(path):
    data = json.loads(open(path).read())
    return DomainCase(**{k: v for k, v in data.items() if k in DomainCase.model_fields})


def _all_cases(pattern):
    return [_load(f) for f in sorted(glob.glob(pattern))]


class TestNoAnswerLeakage:
    def test_prompt_never_contains_structured_data_or_ground_truth(self):
        """structured_data carries ground_truth inline -- including it hands over the answer."""
        for case in _all_cases("data/cases/holdout/*.json"):
            rendered = " ".join(m.content for m in build_eval_messages(case))
            assert "ground_truth" not in rendered
            assert "primary_diagnosis" not in rendered
            assert "key_evidence" not in rendered
            # The user turn is the narrative verbatim, nothing appended.
            assert build_eval_messages(case)[1].content == case.raw_input

    def test_abstention_is_offered_to_every_arm(self):
        """The baseline must be told it may abstain, or the comparison is rigged."""
        assert NO_DIAGNOSIS_CODE in build_system_prompt()

    def test_system_prompt_is_stable(self):
        """Both callers import this; drift between calls would silently break pairing."""
        assert build_system_prompt() == build_system_prompt()


class TestLeakDetector:
    def test_detects_the_known_malingering_leak(self):
        case = _load(
            "data/cases/holdout/synthetic_neuropsychology_488bd056.json"
        )
        terms = diagnosis_leak_terms(case)
        assert "malinger" in terms
        assert is_leaked(case)

    def test_flags_the_documented_corpus_rates(self):
        """Pins the audit: 8/10 holdout, 10/10 dev name their own diagnosis."""
        holdout = _all_cases("data/cases/holdout/*.json")
        dev = _all_cases("data/cases/synthetic/*.json")
        assert sum(is_leaked(c) for c in holdout) == 8
        assert sum(is_leaked(c) for c in dev) == 10

    def test_a_term_not_in_this_case_s_diagnosis_is_not_a_leak(self):
        """Mentioning malingering while ruling it out is clinical reasoning, not a leak."""
        case = DomainCase(
            case_id="C", domain="neuropsychology",
            raw_input="Malingering was considered and excluded; TOMM 48/50.",
            metadata={"ground_truth": {"primary_diagnosis": "Mild Neurocognitive Disorder due to TBI"}},
        )
        assert "malinger" not in diagnosis_leak_terms(case)

    def test_unlabelled_case_is_not_leaked(self):
        case = DomainCase(case_id="C", domain="neuropsychology",
                          raw_input="malingering", metadata={})
        assert not is_leaked(case)

    def test_family_history_is_not_a_leak(self):
        """A relative's diagnosis is history a real referral carries, not the answer.

        The first blinded generation run was rejected on "family history of vascular
        dementia in her maternal grandmother" -- the model had correctly withheld the
        diagnosis and the detector threw the case away anyway.
        """
        case = DomainCase(
            case_id="C", domain="neuropsychology",
            raw_input=(
                "62-year-old with hypertension and hyperlipidemia, mild word-finding "
                "difficulty, and a family history of vascular dementia in her maternal "
                "grandmother. No premorbid cognitive concerns."
            ),
            metadata={"ground_truth": {
                "primary_diagnosis": "Vascular Neurocognitive Disorder, Mild"}},
        )
        assert diagnosis_leak_terms(case) == []
        assert not is_leaked(case)

    def test_the_patient_s_own_diagnosis_is_still_a_leak(self):
        case = DomainCase(
            case_id="C", domain="neuropsychology",
            raw_input="Findings are consistent with a mild neurocognitive disorder.",
            metadata={"ground_truth": {
                "primary_diagnosis": "Vascular Neurocognitive Disorder, Mild"}},
        )
        assert "neurocognitive disorder" in diagnosis_leak_terms(case)
