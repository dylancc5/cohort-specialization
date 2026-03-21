"""Fine-tuning-only baseline: domain-adapted model without RAG or debate."""
from __future__ import annotations

import structlog

from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.evaluation.baselines.base_baseline import BaseBaseline

logger = structlog.get_logger()


class FineTuningOnlyBaseline(BaseBaseline):
    """Single fine-tuned model without retrieval augmentation or multi-agent."""

    def __init__(
        self,
        model_name: str = "gpt-3.5-turbo",
        mock_mode: bool = True,
    ) -> None:
        self._model_name = model_name
        self._mock_mode = mock_mode

    @property
    def name(self) -> str:
        return "finetuning_only"

    async def run(self, case: DomainCase) -> PipelineOutput:
        if self._mock_mode:
            content = (
                f"Fine-tuning baseline ({self._model_name}) for {case.case_id}. "
                "Domain-adapted single-model assessment: Mild NCD due to TBI (stub). "
                "No retrieval augmentation used."
            )
            confidence = 0.60
        else:
            logger.warning(
                "finetuning_baseline_real_not_implemented", case_id=case.case_id,
            )
            content = f"Fine-tuning analysis for {case.case_id} (real mode not implemented)"
            confidence = 0.60

        draft = AgentDraft(
            agent_id="finetuning_baseline",
            agent_role="finetuning_only",
            round_number=1,
            content=content,
            confidence=confidence,
        )
        vote = AgentVote(
            agent_id="finetuning_baseline",
            vote_weight=1.0,
            position=content[:50],
            confidence=confidence,
        )
        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report={"content": content, "method": "finetuning_only"},
            consensus=ConsensusResult(
                reached=True,
                agreement_score=confidence,
                rounds_taken=1,
                final_draft=draft,
                all_votes=[vote],
                stability_score=1.0,
            ),
            confidence=confidence,
        )
