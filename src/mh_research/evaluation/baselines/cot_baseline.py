"""Baseline 4: chain-of-thought — single-model CoT without multi-agent debate.

This is the comparison that isolates the value of debate: same model, same case,
same report format, but one reasoning pass instead of a five-agent consensus cycle.
"""
from __future__ import annotations

import time

import structlog

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ChatMessage,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.evaluation.baselines.base_baseline import BaseBaseline
from src.mh_research.evaluation.report_parsing import (
    parse_report_sections,
    required_sections_instruction,
)
from src.mh_research.models import BaseLLMClient

logger = structlog.get_logger()

_MOCK_COT_RESPONSE = (
    "Step 1: Identify the key presenting features.\n"
    "Step 2: Apply diagnostic criteria.\n"
    "Step 3: Consider differential diagnoses.\n"
    "Step 4: Evaluate confounding factors.\n"
    "Step 5: Reach a conclusion.\n\n"
    "Assessment: Mild NCD due to TBI (single-model CoT stub). Confidence: 0.70."
)

# Fixed self-reported confidence, matching the other three baselines (rag_only and
# finetune_only use 0.7, prompt_eng 0.65/0.72). A single-shot system reports no
# calibrated confidence of its own; this constant carries no model signal and is why
# per-case ECE is degenerate for every baseline.
_DEFAULT_CONFIDENCE = 0.70


class CoTBaseline(BaseBaseline):
    """Single-model chain-of-thought without multi-agent consensus.

    One LLM call with an explicit step-by-step reasoning instruction, producing the
    same 11-section report the pipeline produces so that the same metrics apply.
    """

    def __init__(
        self,
        config: PipelineConfig,
        llm_client: BaseLLMClient | None = None,
        mock_mode: bool = True,
    ) -> None:
        self._config = config
        self._llm = llm_client
        self._mock_mode = mock_mode
        if not mock_mode and llm_client is None:
            raise ValueError(
                "CoTBaseline requires an llm_client in real mode. Pass the same client "
                "the other baselines receive, or set mock_mode=True."
            )

    @property
    def name(self) -> str:
        return "cot_single_model"

    async def run(self, case: DomainCase) -> PipelineOutput:
        start = time.monotonic()

        if self._mock_mode:
            content = _MOCK_COT_RESPONSE
            confidence = _DEFAULT_CONFIDENCE
            agent_id = "cot_baseline"
        else:
            response = await self._llm.complete_with_retry(self._build_prompt(case))
            content = response.content
            confidence = _DEFAULT_CONFIDENCE
            agent_id = self._llm.model_name

        elapsed_ms = (time.monotonic() - start) * 1000.0

        draft = AgentDraft(
            agent_id=agent_id,
            agent_role="chain_of_thought",
            round_number=1,
            content=content,
            reasoning_trace=["Single-model chain-of-thought pass; no debate"],
            confidence=confidence,
        )
        vote = AgentVote(
            agent_id=agent_id,
            vote_weight=1.0,
            position=content[:200],
            confidence=confidence,
        )
        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=parse_report_sections(content),
            consensus=ConsensusResult(
                reached=True,
                agreement_score=1.0,
                rounds_taken=1,
                final_draft=draft,
                all_votes=[vote],
                # Single-shot systems have no rounds to be stable across. This 1.0 is a
                # placeholder matching the other three baselines; metrics.py excludes
                # single-shot baselines from stability and inter-rater reporting rather
                # than treating this as a measurement.
                stability_score=1.0,
            ),
            confidence=confidence,
            processing_time_ms=elapsed_ms,
        )

    def _build_prompt(self, case: DomainCase) -> list[ChatMessage]:
        """Build the chain-of-thought prompt.

        Deliberately gives no retrieved context and no debate — only an instruction to
        reason step by step, so the contrast with the pipeline is the reasoning
        structure rather than the information available.
        """
        return [
            ChatMessage(
                role="system",
                content=(
                    "You are an expert neuropsychologist. Think through the case step by "
                    "step before committing to any conclusion: first identify the key "
                    "presenting features, then apply the relevant diagnostic criteria, "
                    "then consider differential diagnoses, then evaluate confounding "
                    "factors, and only then state your conclusion.\n\n"
                    "After your reasoning, provide a complete neuropsychological "
                    "evaluation report.\n\n"
                    + required_sections_instruction()
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    "Reason step by step through the following case, then generate the "
                    "complete report:\n\n" + case.raw_input
                ),
            ),
        ]
