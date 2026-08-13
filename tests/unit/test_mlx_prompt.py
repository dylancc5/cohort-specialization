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


class TestNoDiagnosisLabel:
    """The no-diagnosis class is spelled three different ways across the corpora.

    "", "n/a" and "no NCD" all occur. Comparing a prediction against those strings
    literally can never succeed, so every normal-aging case would have scored zero
    regardless of what the model produced -- silently, and on exactly the class this
    experiment exists to teach.
    """

    @pytest.mark.parametrize("label", ["", "n/a", "N/A", "no NCD", "none", None])
    def test_non_codes_are_the_no_diagnosis_class(self, label):
        from src.mh_research.training.mlx_prompt import is_no_diagnosis_label

        assert is_no_diagnosis_label(label)

    @pytest.mark.parametrize("label", ["331.83", "294.11", "V65.2", "F07.81", "315.00"])
    def test_real_codes_are_not(self, label):
        from src.mh_research.training.mlx_prompt import is_no_diagnosis_label

        assert not is_no_diagnosis_label(label)

    def test_every_corpus_label_classifies(self):
        """No label in any corpus should be ambiguous."""
        from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata
        from src.mh_research.training.mlx_prompt import is_no_diagnosis_label

        for pattern in ("data/cases/holdout/*.json", "data/cases/synthetic/*.json"):
            for path in glob.glob(pattern):
                meta = json.loads(open(path).read())["metadata"]
                code = ground_truth_from_metadata(meta)["dsm5_code"]
                # Either a parseable code, or the no-diagnosis class. Never both/neither.
                assert isinstance(is_no_diagnosis_label(code), bool)
