"""Chain-of-thought baseline: single-model CoT without multi-agent debate."""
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

_MOCK_COT_RESPONSE = (
    "Step 1: Identify the key presenting features.\n"
    "Step 2: Apply diagnostic criteria.\n"
    "Step 3: Consider differential diagnoses.\n"
    "Step 4: Evaluate confounding factors.\n"
    "Step 5: Reach a conclusion.\n\n"
    "Assessment: Mild NCD due to TBI (single-model CoT stub). Confidence: 0.70."
)


class CoTBaseline(BaseBaseline):
    """Single-model GPT-4 chain-of-thought without multi-agent consensus."""

    def __init__(
        self,
        model_name: str = "gpt-4o",
        mock_mode: bool = True,
    ) -> None:
        self._model_name = model_name
        self._mock_mode = mock_mode

    @property
    def name(self) -> str:
        return "cot_single_model"

    async def run(self, case: DomainCase) -> PipelineOutput:
        if self._mock_mode:
            content = _MOCK_COT_RESPONSE
            confidence = 0.70
        else:
            logger.warning("cot_baseline_real_not_implemented", case_id=case.case_id)
            content = f"CoT analysis for {case.case_id} (real mode not implemented)"
            confidence = 0.70

        draft = AgentDraft(
            agent_id="cot_baseline",
            agent_role="chain_of_thought",
            round_number=1,
            content=content,
            confidence=confidence,
        )
        vote = AgentVote(
            agent_id="cot_baseline",
            vote_weight=1.0,
            position=content[:50],
            confidence=confidence,
        )
        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report={"content": content, "method": "cot_single_model"},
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
