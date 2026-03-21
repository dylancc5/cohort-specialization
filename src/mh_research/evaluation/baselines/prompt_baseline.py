"""Prompt engineering baseline: zero-shot + few-shot GPT-4 without fine-tuning or RAG."""
from __future__ import annotations

from typing import Literal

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

_FEW_SHOT_EXAMPLE = (
    "Example — Case: 45-year-old with 8 months post-mTBI, WMI=92, PSI=88, VCI=118.\n"
    "Assessment: Mild NCD due to TBI (DSM-5 331.83). WMI/PSI decrement with preserved "
    "VCI is characteristic of diffuse axonal injury. Confidence: 0.85."
)


class PromptEngineeringBaseline(BaseBaseline):
    """Zero-shot or few-shot prompt engineering without fine-tuning or RAG."""

    def __init__(
        self,
        mode: Literal["zero_shot", "few_shot"] = "few_shot",
        mock_mode: bool = True,
    ) -> None:
        self._mode = mode
        self._mock_mode = mock_mode

    @property
    def name(self) -> str:
        return f"prompt_{self._mode}"

    async def run(self, case: DomainCase) -> PipelineOutput:
        if self._mock_mode:
            content = (
                f"Prompt engineering baseline ({self._mode}) for {case.case_id}. "
                "Assessment: Mild NCD due to TBI based on domain instructions (stub). "
                f"Mode: {self._mode}."
            )
            confidence = 0.55
        else:
            prompt = self._build_prompt(case)
            logger.warning(
                "prompt_baseline_real_not_implemented",
                case_id=case.case_id,
                prompt_len=len(prompt),
            )
            content = f"Prompt engineering analysis for {case.case_id} (real mode not implemented)"
            confidence = 0.55

        draft = AgentDraft(
            agent_id=f"prompt_{self._mode}_baseline",
            agent_role="prompt_engineering",
            round_number=1,
            content=content,
            confidence=confidence,
        )
        vote = AgentVote(
            agent_id=f"prompt_{self._mode}_baseline",
            vote_weight=1.0,
            position=content[:50],
            confidence=confidence,
        )
        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report={"content": content, "method": self.name},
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

    def _build_prompt(self, case: DomainCase) -> str:
        system = (
            f"You are a specialist in {case.domain}. "
            "Analyze the following case and provide a structured assessment."
        )
        if self._mode == "few_shot":
            return f"{system}\n\n{_FEW_SHOT_EXAMPLE}\n\nNow analyze:\n{case.raw_input}"
        return f"{system}\n\nCase:\n{case.raw_input}"
