"""Baseline 2: Fine-tuning only — domain-adapted GPT-3.5-turbo without RAG."""

from __future__ import annotations

import time

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ChatMessage,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.models import BaseLLMClient

from src.mh_research.evaluation.baselines.rag_only import _parse_report_sections


class FinetuneOnlyBaseline:
    """Baseline 2: Fine-tuning only — domain-adapted GPT-3.5-turbo without RAG.

    The fine-tuning step is stubbed (uses mock_mode or a pre-recorded checkpoint).
    In mock_mode: uses MockLLMClient with baseline-specific scripted responses.
    """

    name = "finetune_only"

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient):
        self._config = config
        self._llm = llm_client  # Should be fine-tuned GPT-3.5 in real mode

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """Single LLM call with no RAG context.

        Only the model's fine-tuned parameters provide domain knowledge.
        """
        start = time.monotonic()

        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a domain-specialized neuropsychologist trained on hundreds of "
                    "evaluation reports. Provide a complete 11-section neuropsychological "
                    "evaluation report based solely on your training."
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    "Please analyze the following case and generate a complete "
                    "neuropsychological evaluation report:\n\n" + case.raw_input
                ),
            ),
        ]

        response = await self._llm.complete(messages)
        elapsed_ms = (time.monotonic() - start) * 1000.0

        draft = AgentDraft(
            agent_id=self._llm.model_name,
            agent_role="finetune_only_baseline",
            round_number=1,
            content=response.content,
            reasoning_trace=[
                "Applied fine-tuned domain knowledge",
                "Generated report without external retrieval",
            ],
            confidence=0.65,
        )
        vote = AgentVote(
            agent_id=self._llm.model_name,
            vote_weight=1.0,
            position=response.content[:200],
            confidence=0.65,
            supporting_arguments=["Fine-tuned model parameters"],
            dissenting_arguments=[],
        )
        consensus = ConsensusResult(
            reached=True,
            agreement_score=1.0,
            rounds_taken=1,
            stability_score=1.0,
            final_draft=draft,
            all_votes=[vote],
            requires_escalation=False,
        )

        report = _parse_report_sections(response.content)

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report,
            consensus=consensus,
            confidence=0.65,
            processing_time_ms=elapsed_ms,
        )
