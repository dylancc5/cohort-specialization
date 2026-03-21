"""DeepSeek client via DeepSeek API (OpenAI-compatible)."""
from __future__ import annotations

import os
import time
from typing import TYPE_CHECKING

import structlog

from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig
    from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse

log = structlog.get_logger()


class DeepSeekClient(BaseLLMClient):
    """
    DeepSeek via api.deepseek.com (OpenAI-compatible endpoint).

    Env vars required:
        DEEPSEEK_API_KEY

    Supported model IDs:
        deepseek-reasoner     — DeepSeek-R1: has native <think> CoT blocks
        deepseek-chat         — DeepSeek-V3: fast, cheap, strong general reasoning

    KEY FEATURE: deepseek-reasoner returns reasoning_content field alongside
    content in the API response. This is wired into AgentDraft.reasoning_trace
    via [REASONING]...[/REASONING] sentinel blocks that _parse_draft() extracts.
    """

    BASE_URL = "https://api.deepseek.com/v1"

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        self._api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not self._api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY not found. Set it or use mock_mode=True."
            )

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion via DeepSeek OpenAI-compatible endpoint.

        For deepseek-reasoner, extracts native reasoning_content and wraps it
        in [REASONING]...[/REASONING] blocks so downstream _parse_draft() can
        extract it into AgentDraft.reasoning_trace.
        """
        import openai
        from src.mh_research.config.types import LLMResponse

        temp = temperature if temperature is not None else self.model_config.temperature
        tokens = max_tokens if max_tokens is not None else self.model_config.max_tokens

        formatted = [{"role": m.role, "content": m.content} for m in messages]

        client = openai.AsyncOpenAI(api_key=self._api_key, base_url=self.BASE_URL)

        start = time.monotonic()
        try:
            response = await client.chat.completions.create(
                model=self.model_config.model_id,
                messages=formatted,
                temperature=temp,
                max_tokens=tokens,
            )
        except openai.AuthenticationError:
            raise RuntimeError(
                "DEEPSEEK_API_KEY not valid. Set it or use mock_mode=True"
            )
        except openai.RateLimitError as exc:
            raise RuntimeError(f"DeepSeek rate limit hit: {exc}") from exc
        except openai.APIError as exc:
            raise RuntimeError(f"DeepSeek API error: {exc}") from exc
        elapsed_ms = (time.monotonic() - start) * 1000

        choice = response.choices[0]

        # DeepSeek-R1 returns reasoning_content as a separate field
        reasoning = getattr(choice.message, "reasoning_content", None) or ""
        content = choice.message.content or ""

        # Wrap native reasoning in sentinel blocks for _parse_draft()
        if reasoning:
            full_content = f"[REASONING]\n{reasoning}\n[/REASONING]\n\n{content}"
        else:
            full_content = content

        usage = response.usage
        log.info(
            "deepseek_complete",
            model=self.model_config.model_id,
            latency_ms=round(elapsed_ms, 1),
            has_reasoning=bool(reasoning),
        )

        return LLMResponse(
            content=full_content,
            model=response.model or self.model_config.model_id,
            usage={
                "prompt_tokens": usage.prompt_tokens or 0,
                "completion_tokens": usage.completion_tokens or 0,
            },
            latency_ms=elapsed_ms,
        )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        """DeepSeek does not currently offer a public fine-tuning API."""
        from src.mh_research.config.types import FineTuneJob

        log.info("deepseek_fine_tune_unavailable", model=self.model_name)
        return FineTuneJob(
            job_id=f"deepseek-unavailable-{dataset.name}",
            model_name=self.model_name,
            status="unavailable",
            error="DeepSeek does not currently offer a public fine-tuning API.",
        )
