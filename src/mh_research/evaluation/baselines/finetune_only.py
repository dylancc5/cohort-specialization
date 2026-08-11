"""Baseline 2: domain-adapted single model without RAG.

Not fine-tuned unless handed a fine-tuned model -- see FinetuneOnlyBaseline.
"""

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
import structlog

from src.mh_research.models import BaseLLMClient

from src.mh_research.evaluation.report_parsing import (
    parse_report_sections,
    required_sections_instruction,
)

logger = structlog.get_logger()


class FinetuneOnlyBaseline:
    """Baseline 2: domain-adapted model without RAG — one call, no retrieval, no debate.

    IMPORTANT: this baseline is only a fine-tuning baseline if it is handed a
    fine-tuned model. It never trains one and never loads a checkpoint; it applies a
    domain-expert system prompt to whatever client it receives. The harness passes the
    same plain GPT-4 client the other baselines get, so by default this differs from
    ``rag_only`` in prompt and absence of retrieval, not in model weights.

    Producing a genuinely fine-tuned model is a paid job via
    :func:`training.api_finetuner.fine_tune_openai` (which is real, working code);
    pass the resulting ``ft:...`` model id here to make this the baseline it is named
    for. Until then :attr:`name` reports ``finetune_only[not_finetuned]`` in real runs
    so the distinction cannot be lost between here and a results table.
    """

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient):
        self._config = config
        self._llm = llm_client
        if not config.mock_mode and not self.is_finetuned:
            logger.warning(
                "finetune_baseline_not_finetuned",
                model=getattr(llm_client, "model_name", "unknown"),
                detail=(
                    "finetune_only is running on a base model, so it is a prompted "
                    "baseline rather than a fine-tuned one. Pass a fine-tuned model id "
                    "(ft:...) or descope this baseline in the writeup."
                ),
            )

    @property
    def is_finetuned(self) -> bool:
        """True when the injected client points at a fine-tuned checkpoint.

        OpenAI fine-tuned models are addressed as ``ft:<base>:<org>::<id>``; local
        adapters are marked by the client exposing an adapter.

        Reads ``model_config.model_id``, not ``model_name`` -- the latter is the short
        config label ("gpt4"), which never carries the ft: prefix.
        """
        config = getattr(self._llm, "model_config", None)
        model_id = str(getattr(config, "model_id", "") or "")
        if model_id.startswith("ft:"):
            return True
        return bool(getattr(self._llm, "active_adapter", None))

    @property
    def name(self) -> str:
        if self._config.mock_mode or self.is_finetuned:
            return "finetune_only"
        return "finetune_only[not_finetuned]"

    async def run(self, case: DomainCase) -> PipelineOutput:
        """Single LLM call with no RAG context.

        Domain knowledge comes from the model's parameters plus the system prompt --
        from fine-tuning only when a fine-tuned model was supplied.
        """
        start = time.monotonic()

        messages = [
            ChatMessage(
                role="system",
                content=(
                    "You are a domain-specialized neuropsychologist trained on hundreds of "
                    "evaluation reports. Provide a complete neuropsychological "
                    "evaluation report based solely on your training.\n\n"
                    + required_sections_instruction()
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

        response = await self._llm.complete_with_retry(messages)
        elapsed_ms = (time.monotonic() - start) * 1000.0

        draft = AgentDraft(
            agent_id=self._llm.model_name,
            agent_role="finetune_only_baseline",
            round_number=1,
            content=response.content,
            reasoning_trace=[
                "Applied fine-tuned domain knowledge"
                if self.is_finetuned
                else "Applied domain-expert prompt to a base model (not fine-tuned)",
                "Generated report without external retrieval",
            ],
            confidence=0.65,
        )
        vote = AgentVote(
            agent_id=self._llm.model_name,
            vote_weight=1.0,
            position=response.content[:200],
            confidence=0.65,
            supporting_arguments=[
                "Fine-tuned model parameters"
                if self.is_finetuned
                else "Base model parameters with a domain-expert prompt"
            ],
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

        report = parse_report_sections(response.content)

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report,
            consensus=consensus,
            confidence=0.65,
            processing_time_ms=elapsed_ms,
        )
