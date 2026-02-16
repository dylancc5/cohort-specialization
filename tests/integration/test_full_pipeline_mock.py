import pytest
import asyncio

@pytest.mark.asyncio
async def test_full_pipeline_mock_end_to_end(sample_case, mock_config):
    """
    Complete end-to-end pipeline run with mock clients.
    Verifies: agents draft → debate → consensus → report → output.
    Zero API keys required.
    """
    from src.mh_research.orchestration import PipelineRunner

    runner = PipelineRunner.from_config(mock_config)
    output = await runner.run(sample_case)

    # Basic output structure
    assert output.case_id == sample_case.case_id
    assert output.domain == "neuropsychology"
    assert output.confidence > 0.0
    assert output.processing_time_ms > 0.0

    # Consensus result
    assert output.consensus is not None
    assert output.consensus.rounds_taken >= 1
    assert output.consensus.rounds_taken <= mock_config.consensus.max_rounds
    assert 0.0 <= output.consensus.agreement_score <= 1.0

    # Report structure
    assert isinstance(output.report, dict)

    # Either consensus reached or escalated — must be one
    assert output.consensus.reached or output.consensus.requires_escalation

    print(f"\nPipeline output:")
    print(f"  Case: {output.case_id}")
    print(f"  Confidence: {output.confidence:.2f}")
    print(f"  Consensus: {'reached' if output.consensus.reached else 'escalated'}")
    print(f"  Agreement: {output.consensus.agreement_score:.1%}")
    print(f"  Rounds: {output.consensus.rounds_taken}")

@pytest.mark.asyncio
async def test_audit_trail_populated(sample_case, mock_config, tmp_path):
    """Audit trail must contain events after a pipeline run."""
    from src.mh_research.orchestration import PipelineRunner
    from src.mh_research.quality import AuditTrail

    runner = PipelineRunner.from_config(mock_config)
    # Override audit trail to use tmp_path
    runner._audit = AuditTrail(output_dir=str(tmp_path / "audit"))
    output = await runner.run(sample_case)

    events = runner._audit.replay(sample_case.case_id)
    assert len(events) >= 3  # at least: case_start, drafting_start, report_generated

    event_types = [e.event_type for e in events]
    assert "case_start" in event_types
    assert "report_generated" in event_types

@pytest.mark.asyncio
async def test_parallel_drafting(mock_cohort, sample_case):
    """All 5 agents produce drafts in parallel with non-empty content."""
    drafts = await mock_cohort.parallel_draft(sample_case)
    assert len(drafts) == 5
    for draft in drafts:
        assert len(draft.content) > 20, f"Draft from {draft.agent_id} too short"
        assert draft.position_hash != ""
        assert 0.0 <= draft.confidence <= 1.0

@pytest.mark.asyncio
async def test_rag_retrieval_returns_results(graph_rag, sample_case):
    """GraphRAG retrieves chunks for a neuropsychology query."""
    result = graph_rag.retrieve("TBI working memory deficit", "neuropsychology")
    assert len(result.chunks) >= 1

def test_report_formatter_validates_complete_report():
    """ReportFormatter accepts a complete NeuropsychReport passed as a dict."""
    from src.mh_research.quality import ReportFormatter
    from src.mh_research.domains.neuropsychology import NeuropsychologyDomain

    formatter = ReportFormatter(NeuropsychologyDomain())

    def section(text: str, repeat: int = 12) -> dict:
        return {"content": (text + " ") * repeat, "citations": [], "confidence": 0.85}

    report_dict = {
        "referral_reason": section("Post-TBI neuropsychological evaluation referred by neurologist"),
        "background_history": section("45-year-old attorney 8 months post mild traumatic brain injury"),
        "behavioral_observations": section("Cooperative well-groomed punctual appropriate affect mild word-finding"),
        "tests_administered": section("WAIS-IV WMS-IV Trail Making Test Boston Naming Test verbal fluency"),
        "cognitive_functioning": section("WMI 92 30th percentile PSI 88 21st percentile FSIQ 108 70th"),
        "memory_functioning": section("Auditory Memory Index 95 Visual Memory Index 98 average range"),
        "language_functioning": section("Boston Naming Test 52 of 60 mild anomia verbal fluency intact"),
        "attention_executive": section("Trail Making Test B 82 seconds 16th percentile mild executive slowing"),
        "emotional_behavioral": section("PHQ-9 score 11 moderate depression PCL-5 28 subclinical PTSD"),
        "diagnostic_impressions": section("Mild Neurocognitive Disorder DSM-5 code 331.83 following mild TBI"),
        "recommendations": section("Cognitive rehabilitation sleep evaluation neuropsychological follow-up three months"),
        "dsm5_codes": ["331.83"],
        "primary_diagnosis": "Mild Neurocognitive Disorder following mild TBI",
        "case_id": "TEST-001",
    }
    report = formatter.validate_and_format(report_dict, case_id="TEST-001")
    assert isinstance(report, dict)
