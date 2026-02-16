"""Abstract base class for all LLM provider clients."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()


class BaseLLMClient(ABC):
    """Abstract base for all LLM provider clients."""

    def __init__(self, model_config: "ModelConfig"):
        self.model_config = model_config
        self.model_name = model_config.name

    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion. Async."""

    @abstractmethod
    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        """Initiate or stub a fine-tune job."""

    def supports_local_peft(self) -> bool:
        """Return True only for local models (LLaMA, Mixtral)."""
        return False

    async def complete_with_retry(
        self,
        messages: list[ChatMessage],
        max_retries: int = 3,
        **kwargs,
    ) -> LLMResponse:
        """Wrapper that applies exponential backoff on rate limit errors."""
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                return await self.complete(messages, **kwargs)
            except Exception as exc:
                last_exc = exc
                wait = 2 ** attempt
                log.warning(
                    "llm_retry",
                    model=self.model_name,
                    attempt=attempt + 1,
                    max_retries=max_retries,
                    error=str(exc),
                    wait_seconds=wait,
                )
                if attempt < max_retries - 1:
                    await asyncio.sleep(wait)
        raise RuntimeError(
            f"All {max_retries} attempts failed for {self.model_name}"
        ) from last_exc
