"""Anthropic Claude client via LiteLLM."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse
from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()


class ClaudeClient(BaseLLMClient):
    """Anthropic Claude client via LiteLLM."""

    def __init__(self, model_config: "ModelConfig"):
        super().__init__(model_config)
        import os
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError(
                "ANTHROPIC_API_KEY environment variable is not set. "
                "Set it with: export ANTHROPIC_API_KEY=sk-ant-... "
                "Or run with mock_mode=True to skip API calls."
            )

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        import litellm
        start = time.time()
        # LiteLLM requires "anthropic/" prefix for Claude models
        model_id = self.model_config.model_id
        if not model_id.startswith("anthropic/"):
            model_id = f"anthropic/{model_id}"
        resp = await litellm.acompletion(
            model=model_id,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature if temperature is not None else self.model_config.temperature,
            max_tokens=max_tokens or self.model_config.max_tokens,
        )
        latency = (time.time() - start) * 1000
        log.info("claude_complete", model=model_id, latency_ms=round(latency, 1))
        return LLMResponse(
            content=resp.choices[0].message.content,
            model=self.model_config.model_id,
            usage={
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            },
            latency_ms=latency,
        )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        log.info(
            "anthropic_finetune_not_available",
            model=self.model_config.model_id,
            dataset=dataset.name,
            note=(
                "Anthropic fine-tuning API not yet public. "
                "Monitor https://docs.anthropic.com for availability. "
                "Falling back to prompt-engineering specialization."
            ),
        )
        return FineTuneJob(
            job_id=f"anthropic-unavailable-{dataset.name}",
            model_name=self.model_config.model_id,
            status="not_available",
            error="Anthropic fine-tuning API not yet available.",
        )
