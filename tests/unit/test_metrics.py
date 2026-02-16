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
            "referral_reason": {"content": "Post-TBI evaluation referred by neurologist. " * 5},
            "background_history": {"content": "45yo attorney, 8 months post mild TBI. " * 5},
            "behavioral_observations": {"content": "Cooperative, punctual, mild word-finding. " * 5},
            "tests_administered": {"content": "WAIS-IV WMS-IV TMT BNT verbal fluency. " * 3},
            "cognitive_functioning": {"content": "WMI=92 (30th pct) PSI=88 (21st pct) FSIQ=108. " * 4},
            "memory_functioning": {"content": "AMI=95 VMI=98 average range. " * 5},
            "language_functioning": {"content": "BNT 52/60 mild anomia. " * 6},
            "attention_executive": {"content": "TMT-B 82s 16th pct mild slowing. " * 5},
            "emotional_behavioral": {"content": "PHQ-9=11 moderate depression PCL-5=28. " * 5},
            "diagnostic_impressions": {"content": "Mild NCD DSM-5 331.83 following TBI. " * 5},
            "recommendations": {"content": "Cognitive rehab sleep eval follow-up 3 months. " * 5},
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

    def test_hallucination_rate_no_fabrications(self, sample_output):
        # All cited scores are real
        reference = {"test_scores": {"WMI": 92, "PSI": 88, "FSIQ": 108, "AMI": 95, "VMI": 98}}
        rate = hallucination_rate(sample_output, reference)
        assert rate == 0.0

    def test_consensus_stability(self, sample_output):
        score = consensus_stability(sample_output)
        assert 0.0 <= score <= 1.0
        assert score == sample_output.consensus.stability_score

    def test_compute_all_metrics(self, sample_output):
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD", "category": "neurocognitive"}
        result = compute_all_metrics(sample_output, gt, REQUIRED_SECTIONS)
        assert 0 <= result.diagnostic_accuracy <= 1
        assert 0 <= result.report_completeness <= 1
        assert 0 <= result.overall_score <= 1
