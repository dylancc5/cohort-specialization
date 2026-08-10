"""Abstract base class for all LLM provider clients."""

from __future__ import annotations

import asyncio
import functools
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()


class BaseLLMClient(ABC):
    """Abstract base for all LLM provider clients.

    Every subclass's ``complete`` is automatically instrumented for cost tracking (see
    :meth:`__init_subclass__`). CostTracker.record() previously existed with complete
    pricing and aggregation logic but was never called anywhere outside tests, so every
    cost report read 0 tokens / $0.00. Instrumenting here rather than at each provider
    means a new provider cannot silently go uncounted -- which is how that happened.
    """

    def __init__(self, model_config: "ModelConfig"):
        self.model_config = model_config
        self.model_name = model_config.name
        #: Set via ModelRegistry.attach_cost_tracker(). None means usage is not recorded.
        self.cost_tracker: Any | None = None
        #: Labels applied to recorded usage, set by whoever is driving the call.
        self.cost_phase: str = ""
        self.cost_round: int = 0

    def __init_subclass__(cls, **kwargs) -> None:
        """Wrap each subclass's ``complete`` so usage is recorded automatically."""
        super().__init_subclass__(**kwargs)
        impl = cls.__dict__.get("complete")
        # Subclasses that inherit complete (e.g. MLXClient from VLLMClient) are already
        # covered by the parent's wrapper, so skip them rather than double-wrapping.
        if impl is None or getattr(impl, "_cost_instrumented", False):
            return

        @functools.wraps(impl)
        async def complete_with_cost_tracking(self, *args, **kwargs) -> LLMResponse:
            response = await impl(self, *args, **kwargs)
            self._record_usage(response)
            return response

        complete_with_cost_tracking._cost_instrumented = True
        cls.complete = complete_with_cost_tracking

    def _record_usage(self, response: LLMResponse) -> None:
        """Record one call's usage against the attached tracker, if any."""
        tracker = getattr(self, "cost_tracker", None)
        if tracker is None:
            return
        try:
            tracker.record(
                model=self.model_name,
                usage=response.usage or {},
                latency_ms=response.latency_ms,
                phase=self.cost_phase,
                round_number=self.cost_round,
                provider=getattr(self.model_config, "provider", ""),
            )
        except Exception as exc:  # never let accounting break a run
            log.warning("cost_record_failed", model=self.model_name, error=str(exc))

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
