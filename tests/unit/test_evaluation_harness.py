"""Tests for EvaluationHarness."""
from __future__ import annotations

import pytest

from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.evaluation.harness import ComparisonReport, EvaluationHarness


def _make_output(case_id: str, diagnosis: str = "mild_ncd") -> PipelineOutput:
    draft = AgentDraft(
        agent_id="test",
        agent_role="test",
        round_number=1,
        content="test content",
        confidence=0.8,
    )
    vote = AgentVote(
        agent_id="test",
        vote_weight=1.0,
        position="test",
        confidence=0.8,
    )
    return PipelineOutput(
        case_id=case_id,
        domain="neuropsychology",
        report={"diagnosis": diagnosis, "content": "Analysis"},
        consensus=ConsensusResult(
            reached=True,
            agreement_score=0.85,
            rounds_taken=2,
            final_draft=draft,
            all_votes=[vote],
            stability_score=0.9,
        ),
        confidence=0.85,
    )


class _MockRunner:
    async def run(self, case: DomainCase) -> PipelineOutput:
        return _make_output(case.case_id)


class TestEvaluationHarness:
    @pytest.fixture
    def harness(self, mock_config, mock_registry, tmp_vector_store):
        return EvaluationHarness(mock_config, tmp_vector_store, mock_registry)

    @pytest.mark.asyncio
    async def test_run_returns_comparison_report(self, harness):
        cases = [DomainCase(case_id="T-001", domain="neuropsychology", raw_input="test")]
        ground_truths = [{"diagnosis": "mild_ncd"}]
        report = await harness.run(cases, ground_truths, _MockRunner())
        assert isinstance(report, ComparisonReport)

    @pytest.mark.asyncio
    async def test_report_has_system_names(self, harness):
        cases = [DomainCase(case_id="T-001", domain="neuropsychology", raw_input="test")]
        ground_truths = [{"diagnosis": "mild_ncd"}]
        report = await harness.run(cases, ground_truths, _MockRunner())
        assert len(report.system_names) > 0

    @pytest.mark.asyncio
    async def test_empty_cases_gives_empty_results(self, harness):
        report = await harness.run([], [], _MockRunner())
        for system_results in report.results.values():
            assert system_results == []

    def test_comparison_report_model(self):
        report = ComparisonReport(results={}, system_names=[])
        assert report.system_names == []
        assert report.results == {}
