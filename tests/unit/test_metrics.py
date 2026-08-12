import pytest
from src.mh_research.config.types import PipelineOutput, AgentDraft, ConsensusResult, AgentVote
from src.mh_research.evaluation.metrics import (
    diagnostic_accuracy, report_completeness, hallucination_rate,
    guideline_adherence, consensus_stability, compute_all_metrics
)

@pytest.fixture
def sample_output(five_agent_drafts, agent_votes):
    from src.mh_research.config.types import ConsensusResult
    consensus = ConsensusResult(
        reached=True, agreement_score=0.87, rounds_taken=2, stability_score=0.8,
        final_draft=five_agent_drafts[0], all_votes=agent_votes, requires_escalation=False,
    )
    return PipelineOutput(
        case_id="TEST-001",
        domain="neuropsychology",
        report={
            "referral_reason": {"content": "Post-TBI evaluation referred by neurologist. " * 15},
            "background_history": {"content": "45yo attorney, 8 months post mild TBI. " * 15},
            "behavioral_observations": {"content": "Cooperative, punctual, mild word-finding. " * 15},
            "tests_administered": {"content": "WAIS-IV WMS-IV TMT BNT verbal fluency. " * 15},
            "cognitive_functioning": {"content": "WMI=92 (30th pct) PSI=88 (21st pct) FSIQ=108. " * 15},
            "memory_functioning": {"content": "AMI=95 VMI=98 average range. " * 15},
            "language_functioning": {"content": "BNT 52/60 mild anomia. " * 15},
            "attention_executive": {"content": "TMT-B 82s 16th pct mild slowing. " * 15},
            "emotional_behavioral": {"content": "PHQ-9=11 moderate depression PCL-5=28. " * 15},
            "diagnostic_impressions": {"content": "Mild NCD DSM-5 331.83 following TBI. " * 15},
            "recommendations": {"content": "Cognitive rehab sleep eval follow-up 3 months. " * 15},
            "dsm5_codes": ["331.83"],
            "primary_diagnosis": "Mild NCD following TBI",
        },
        consensus=consensus,
        confidence=0.85,
    )

REQUIRED_SECTIONS = [
    "referral_reason", "background_history", "behavioral_observations",
    "tests_administered", "cognitive_functioning", "memory_functioning",
    "language_functioning", "attention_executive", "emotional_behavioral",
    "diagnostic_impressions", "recommendations"
]

class TestMetrics:
    def test_diagnostic_accuracy_exact_match(self, sample_output):
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD following TBI", "category": "neurocognitive"}
        score = diagnostic_accuracy(sample_output, gt)
        assert score == 1.0

    def test_diagnostic_accuracy_wrong_category(self, sample_output):
        gt = {"dsm5_code": "296.22", "diagnosis": "MDD", "category": "psychiatric"}
        score = diagnostic_accuracy(sample_output, gt)
        assert score == 0.0

    def test_report_completeness_all_sections(self, sample_output):
        score = report_completeness(sample_output, REQUIRED_SECTIONS)
        assert score == 1.0

    def test_report_completeness_missing_section(self, sample_output):
        report_copy = dict(sample_output.report)
        del report_copy["recommendations"]
        output2 = sample_output.model_copy(update={"report": report_copy})
        score = report_completeness(output2, REQUIRED_SECTIONS)
        assert score < 1.0

    def test_report_completeness_enforces_documented_50_word_bar(self, sample_output):
        """A 20-word section must not count as complete.

        The docstring always documented >= 50 words; the code checked >= 10, so
        completeness was scored against a bar four-fifths lower than the published one.
        """
        report = dict(sample_output.report)
        report["recommendations"] = {"content": "word " * 20}
        thin = sample_output.model_copy(update={"report": report})
        assert report_completeness(thin, REQUIRED_SECTIONS) < 1.0
        # Explicitly opting into the old leniency still works.
        assert report_completeness(thin, REQUIRED_SECTIONS, min_section_words=10) == 1.0

    def test_hallucination_rate_no_fabrications(self, sample_output):
        # Reference must cover every score the report cites -- the fixture previously
        # listed only 5 of them and passed solely because the old substring check
        # counted any digit appearing anywhere as support.
        reference = {
            "test_scores": {
                "WMI": 92, "PSI": 88, "FSIQ": 108, "AMI": 95, "VMI": 98,
                "BNT": 52, "TMT": 82, "PHQ": 11, "PCL": 28,
            },
            "percentiles": [30, 21, 16],
            "dsm5_codes": ["331.83"],
            "counts": [60, 5, 9],
        }
        rate = hallucination_rate(sample_output, reference)
        assert rate == 0.0

    def test_hallucination_rate_catches_fabricated_score(self, sample_output):
        """A score absent from the reference must count as unsupported.

        The previous _claim_supported did `n in ref_text`, so a fabricated "WMI=192"
        was 'supported' by the substring "92" inside it, and any number at all was
        supported by a reference containing a year or a longer number.
        """
        report = dict(sample_output.report)
        report["cognitive_functioning"] = {"content": "WMI=777 far outside any reference. " * 4}
        fabricated = sample_output.model_copy(update={"report": report})
        reference = {"test_scores": {"WMI": 92, "PSI": 88, "FSIQ": 108}}
        assert hallucination_rate(fabricated, reference) > 0.0

    def test_claim_not_supported_by_substring_of_longer_number(self):
        """"8" must not be supported by a reference containing only "2018"."""
        from src.mh_research.evaluation.metrics import _claim_supported
        assert not _claim_supported("WMI 8", "assessment completed in 2018 by WMI")
        assert _claim_supported("WMI 8", "WMI score of 8 recorded")

    def test_consensus_stability(self, sample_output):
        score = consensus_stability(sample_output)
        # Guard first: the metric returns None when undefined, and `0.0 <= None`
        # raises rather than failing informatively.
        assert score is not None
        assert 0.0 <= score <= 1.0
        assert score == sample_output.consensus.stability_score

    def test_stability_undefined_for_single_round_multi_agent(self, sample_output):
        """The 1_round ablation arm has 5 raters but nothing to be stable across.

        It previously scored 0.0, which reads as maximally unstable rather than
        not-applicable, penalising the arm for a property never measurable in it.
        """
        from src.mh_research.evaluation.metrics import (
            has_multi_round_debate,
            is_single_shot,
        )
        one_round = sample_output.model_copy(
            update={"consensus": sample_output.consensus.model_copy(update={"rounds_taken": 1})}
        )
        assert not has_multi_round_debate(one_round)
        # Still multi-rater, so not "single shot" -- the two exclusions differ.
        assert not is_single_shot(one_round)
        assert consensus_stability(one_round) is None

    def test_consensus_stability_undefined_for_single_shot(self, sample_output):
        """Single-shot baselines set stability_score=1.0 as filler, not as a measurement.

        Reporting that filler credited every baseline with perfect stability it never
        demonstrated, and fed it into the composite score against the pipeline.
        """
        from src.mh_research.evaluation.metrics import (
            is_single_shot,
            mean_consensus_stability,
        )
        single = sample_output.model_copy(
            update={
                "consensus": sample_output.consensus.model_copy(
                    update={
                        "rounds_taken": 1,
                        "all_votes": sample_output.consensus.all_votes[:1],
                        "stability_score": 1.0,
                    }
                )
            }
        )
        assert is_single_shot(single)
        assert consensus_stability(single) is None
        assert mean_consensus_stability([single]) is None
        # The multi-round pipeline output is still measured.
        assert not is_single_shot(sample_output)
        assert mean_consensus_stability([sample_output]) == sample_output.consensus.stability_score

    def test_single_shot_composite_excludes_stability_weight(self, sample_output):
        """Undefined stability is redistributed, not scored as 0.0."""
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD", "category": "neurocognitive"}
        single = sample_output.model_copy(
            update={
                "consensus": sample_output.consensus.model_copy(
                    update={"rounds_taken": 1, "all_votes": sample_output.consensus.all_votes[:1]}
                )
            }
        )
        result = compute_all_metrics(single, gt, REQUIRED_SECTIONS)
        assert result.consensus_stability is None
        # Weight redistribution keeps the composite on a 0-1 scale rather than
        # capping it at 0.90 the way a dropped 0.10 term would.
        assert 0.0 <= result.overall_score <= 1.0
        assert "consensus_stability" not in result.summary

    def test_corpus_calibration_error_needs_a_corpus(self, sample_output):
        """ECE from a single prediction is degenerate; return None instead of a number."""
        from src.mh_research.evaluation.metrics import corpus_calibration_error
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD", "category": "neurocognitive"}
        assert corpus_calibration_error([sample_output], [gt]) is None
        outputs = [sample_output] * 12
        assert corpus_calibration_error(outputs, [gt] * 12) is not None

    def test_compute_all_metrics(self, sample_output):
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD", "category": "neurocognitive"}
        result = compute_all_metrics(sample_output, gt, REQUIRED_SECTIONS)
        assert 0 <= result.diagnostic_accuracy <= 1
        assert 0 <= result.report_completeness <= 1
        assert 0 <= result.overall_score <= 1


class TestDeterminism:
    """The repo previously had no RNG seeding at all, so no run was reproducible."""

    def test_same_seed_reproduces_sampling(self):
        import random
        from src.mh_research.utils.determinism import seed_everything

        def draw():
            return [random.random() for _ in range(10)]

        seed_everything(42)
        first = draw()
        seed_everything(42)
        assert draw() == first
        seed_everything(43)
        assert draw() != first

    def test_seeds_numpy_when_available(self):
        from src.mh_research.utils.determinism import seed_everything

        np = pytest.importorskip("numpy")
        seed_everything(7)
        first = np.random.rand(5).tolist()
        seed_everything(7)
        assert np.random.rand(5).tolist() == first


class TestMeanDefined:
    """Undefined metrics must never reach a `sum()`.

    Five call sites average metrics -- harness, reporter, stats, ablation and
    run_manifest. Introducing optional metrics broke reporter.py, which no unit test
    covered; only a full run_evaluation surfaced it. They now share one helper.
    """

    def _results(self, values):
        return [
            compute_all_metrics.__globals__["MetricsResult"](
                diagnostic_accuracy=0.5,
                report_completeness=0.5,
                guideline_adherence=0.5,
                hallucination_rate=0.0,
                explainability_quality=0.5,
                consensus_stability=v,
                overall_score=0.5,
            )
            for v in values
        ]

    def test_skips_undefined_values(self):
        from src.mh_research.evaluation.metrics import mean_defined

        assert mean_defined(self._results([0.4, None, 0.6]), "consensus_stability") == 0.5

    def test_returns_none_when_all_undefined(self):
        from src.mh_research.evaluation.metrics import mean_defined

        assert mean_defined(self._results([None, None]), "consensus_stability") is None

    def test_returns_none_for_unknown_key(self):
        from src.mh_research.evaluation.metrics import mean_defined

        assert mean_defined(self._results([0.5]), "not_a_metric") is None

    def test_reporter_handles_undefined_metrics(self, capsys):
        """reporter.print_summary raised TypeError on a None metric."""
        from src.mh_research.evaluation.harness import ComparisonReport
        from src.mh_research.evaluation.reporter import ResultsReporter

        report = ComparisonReport(
            results={"single_shot": self._results([None, None])},
            system_names=["single_shot"],
        )
        ResultsReporter().print_summary(report)


class TestGroundTruthSchemas:
    """Both label schemas in this repo must produce a usable ground truth.

    Hand-written neuropsych cases use flat ground_truth_diagnosis. The synthetic
    generator and the legal/financial cases nest a richer dict under ground_truth.
    Reading only the flat form left every generated case unlabelled, and an
    unlabelled case scores the constant 0.5 -- which reads as a mediocre result
    rather than a missing label, and would make a whole eval corpus worthless.
    """

    def test_flat_schema(self):
        from src.mh_research.evaluation.ground_truth import (
            ground_truth_from_metadata, has_ground_truth,
        )
        md = {
            "ground_truth_diagnosis": "Mild Neurocognitive Disorder (DSM-5 331.83) after TBI",
            "ground_truth_primary_findings": ["PSI=74"],
        }
        gt = ground_truth_from_metadata(md)
        assert gt["dsm5_code"] == "331.83"
        assert gt["category"] == "neurocognitive"
        assert has_ground_truth(md)

    def test_nested_generator_schema(self):
        from src.mh_research.evaluation.ground_truth import (
            ground_truth_from_metadata, has_ground_truth,
        )
        md = {
            "ground_truth": {
                "primary_diagnosis": "Mild Neurocognitive Disorder due to TBI",
                "dsm5_code": "331.83",
                "key_evidence": ["PSI=74 (4th %ile)", "WMI=82"],
            }
        }
        gt = ground_truth_from_metadata(md)
        assert gt["dsm5_code"] == "331.83"
        assert gt["diagnosis"].startswith("Mild Neurocognitive Disorder")
        assert gt["category"] == "neurocognitive"
        assert gt["primary_findings"] == ["PSI=74 (4th %ile)", "WMI=82"]
        assert has_ground_truth(md)

    def test_unlabelled_case_is_reported_as_unlabelled(self):
        from src.mh_research.evaluation.ground_truth import (
            ground_truth_from_metadata, has_ground_truth,
        )
        assert not has_ground_truth({})
        assert not has_ground_truth({"ground_truth": {}})
        assert ground_truth_from_metadata({})["diagnosis"] == ""

    def test_generated_case_carries_both_forms(self):
        """A generated case must be labelled identically however it is read."""
        from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata

        metadata = {
            "ground_truth": {"primary_diagnosis": "Major Depressive Disorder",
                             "dsm5_code": "296.22", "key_evidence": ["PHQ-9=18"]},
            "ground_truth_diagnosis": "Major Depressive Disorder (DSM-5 296.22)",
            "ground_truth_primary_findings": ["PHQ-9=18"],
        }
        gt = ground_truth_from_metadata(metadata)
        assert gt["dsm5_code"] == "296.22"
        assert gt["category"] == "psychiatric"

    def test_canonical_dsm_names_are_categorised(self):
        """The DSM's own wording must match; "depression" alone missed "Depressive"."""
        from src.mh_research.evaluation.ground_truth import infer_category

        assert infer_category("Major Depressive Disorder") == "psychiatric"
        assert infer_category("Generalized Anxiety Disorder") == "psychiatric"
        assert infer_category("Posttraumatic Stress Disorder") == "psychiatric"
        assert infer_category("Mild Neurocognitive Disorder due to TBI") == "neurocognitive"
        assert infer_category("Alzheimer's disease") == "neurocognitive"
        assert infer_category("Phototoxic drug reaction") == "unknown"

    def test_codeless_label_is_scored_not_treated_as_missing(self):
        """"Normal aging, no diagnosable NCD" is a real label with no DSM-5 code.

        It used to hit diagnostic_accuracy's unlabelled sentinel and score a flat
        0.5 however the pipeline answered, making the negative controls in a corpus
        unscoreable in both directions.
        """
        from src.mh_research.config.types import (
            AgentDraft, ConsensusResult, PipelineOutput,
        )
        from src.mh_research.evaluation.ground_truth import ground_truth_from_metadata

        gt = ground_truth_from_metadata(
            {"ground_truth_diagnosis": "Normal aging with no diagnosable NCD"}
        )
        assert gt["dsm5_code"] == ""
        assert gt["category"] == "normal"

        def _output(diagnosis_text):
            draft = AgentDraft(agent_id="a", agent_role="analytical_reasoner",
                               content="x", confidence=0.8, round_number=1)
            consensus = ConsensusResult(
                reached=True, agreement_score=0.9, rounds_taken=2,
                stability_score=0.8, final_draft=draft, all_votes=[],
                requires_escalation=False,
            )
            return PipelineOutput(
                case_id="C", domain="neuropsychology",
                report={"primary_diagnosis": diagnosis_text, "dsm5_codes": []},
                consensus=consensus, confidence=0.8,
            )

        correct = diagnostic_accuracy(_output("Findings are within normal limits"), gt)
        wrong = diagnostic_accuracy(_output("Major Neurocognitive Disorder, severe"), gt)
        assert correct > wrong
        assert wrong == 0.0

    def test_truly_unlabelled_case_still_returns_the_sentinel(self):
        from src.mh_research.config.types import (
            AgentDraft, ConsensusResult, PipelineOutput,
        )
        draft = AgentDraft(agent_id="a", agent_role="analytical_reasoner",
                           content="x", confidence=0.8, round_number=1)
        consensus = ConsensusResult(
            reached=True, agreement_score=0.9, rounds_taken=2, stability_score=0.8,
            final_draft=draft, all_votes=[], requires_escalation=False,
        )
        out = PipelineOutput(case_id="C", domain="neuropsychology",
                             report={"primary_diagnosis": "anything", "dsm5_codes": []},
                             consensus=consensus, confidence=0.8)
        assert diagnostic_accuracy(out, {"dsm5_code": "", "category": "unknown"}) == 0.5


class TestHallucinationIsNotCircular:
    """The metric must not accept the report's own claims as evidence for themselves.

    ref_text was unconditionally topped up with the report's data sections, so a score
    invented in cognitive_functioning and restated in diagnostic_impressions counted as
    supported. A real 10-case run scored 0.000 hallucinations that way.
    """

    def _output(self, invented_score):
        from src.mh_research.config.types import (
            AgentDraft, ConsensusResult, PipelineOutput,
        )
        draft = AgentDraft(agent_id="a", agent_role="analytical_reasoner",
                           content="x", confidence=0.8, round_number=1)
        consensus = ConsensusResult(
            reached=True, agreement_score=0.9, rounds_taken=2, stability_score=0.8,
            final_draft=draft, all_votes=[], requires_escalation=False,
        )
        return PipelineOutput(
            case_id="C", domain="neuropsychology",
            report={
                # The fabricated score appears in BOTH a data section and the synthesis.
                "cognitive_functioning": {"content": f"WMI = {invented_score} recorded."},
                "diagnostic_impressions": {"content": f"Given WMI = {invented_score}, "
                                                      "a diagnosis is supported."},
            },
            consensus=consensus, confidence=0.8,
        )

    def test_score_absent_from_the_case_counts_as_fabricated(self):
        case_data = {"test_scores": {"WMI": 92, "PSI": 88}}
        assert hallucination_rate(self._output(777), case_data) > 0.0

    def test_score_present_in_the_case_is_supported(self):
        case_data = {"test_scores": {"WMI": 92, "PSI": 88}}
        assert hallucination_rate(self._output(92), case_data) == 0.0

    def test_opting_into_self_reference_reproduces_the_old_blind_spot(self):
        case_data = {"test_scores": {"WMI": 92}}
        assert hallucination_rate(
            self._output(777), case_data, trust_report_data_sections=True
        ) == 0.0

    def test_case_reference_data_carries_scores_and_raw_input(self):
        from src.mh_research.config.types import DomainCase
        from src.mh_research.evaluation.metrics import case_reference_data

        case = DomainCase(case_id="C", domain="neuropsychology",
                          raw_input="WAIS-IV FSIQ = 108",
                          structured_data={"test_battery": {"WMI": 92}}, metadata={})
        ref = case_reference_data(case)
        assert ref["test_battery"] == {"WMI": 92}
        assert "108" in ref["_raw_input"]


class TestDsmCodeExtraction:
    """Test scores must not be mistaken for diagnostic codes.

    The pattern allowed a two-digit stem, so "Trail Making A = 36.5 seconds" and
    "PHQ-9 = 11.5" parsed as DSM-5 codes. Every neuropsychological report is dense
    with such decimals, so report.dsm5_codes was polluted with reaction times and
    guideline_adherence awarded its "cites DSM-5 codes" quarter-point to any report
    that mentioned one.
    """

    def test_reaction_times_are_not_codes(self):
        from src.mh_research.evaluation.dsm_codes import find_codes

        assert find_codes("Trail Making A = 36.5 seconds, Part B = 82.0 seconds") == []
        assert find_codes("PHQ-9 = 11.5 and PCL-5 = 28") == []

    def test_real_codes_are_found(self):
        from src.mh_research.evaluation.dsm_codes import find_codes

        assert find_codes("Mild NCD 331.83") == ["331.83"]
        assert find_codes("Major NCD due to TBI 294.11") == ["294.11"]
        assert find_codes("Specific Learning Disorder 315.00") == ["315.00"]
        assert find_codes("PTSD F43.10") == ["F43.10"]
        assert find_codes("Malingering V65.2") == ["V65.2"]

    def test_a_report_full_of_scores_yields_only_the_diagnosis(self):
        text = (
            "Cognitive Functioning\nWMI = 92, PSI = 88, FSIQ = 108. "
            "Trail Making B 82.0 seconds, 16th percentile. PHQ-9 = 11.5.\n"
            "Diagnostic Impressions\nMild Neurocognitive Disorder due to TBI (331.83)."
        )
        from src.mh_research.evaluation.dsm_codes import find_codes

        assert find_codes(text) == ["331.83"]

    def test_guideline_adherence_no_longer_rewards_a_reaction_time(self):
        from src.mh_research.config.types import (
            AgentDraft, ConsensusResult, PipelineOutput,
        )
        draft = AgentDraft(agent_id="a", agent_role="analytical_reasoner",
                           content="x", confidence=0.8, round_number=1)
        consensus = ConsensusResult(
            reached=True, agreement_score=0.9, rounds_taken=1, stability_score=1.0,
            final_draft=draft, all_votes=[], requires_escalation=False,
        )
        out = PipelineOutput(
            case_id="C", domain="neuropsychology",
            report={"cognitive_functioning": {
                "content": "Trail Making B was 82.0 seconds. No diagnosis is offered."}},
            consensus=consensus, confidence=0.8,
        )
        # No real code present, so the DSM-5-citation quarter-point must not be awarded.
        assert guideline_adherence(out, {}) < 0.25
