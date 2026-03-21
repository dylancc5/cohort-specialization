"""Qwen2.5 client via DashScope / OpenAI-compatible API."""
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


class QwenClient(BaseLLMClient):
    """
    Qwen2.5 via Alibaba DashScope API (OpenAI-compatible endpoint).

    Env vars required:
        DASHSCOPE_API_KEY  (also accepts QWEN_API_KEY as alias)

    Supported model IDs:
        qwen2.5-72b-instruct      (recommended — best reasoning)
        qwen2.5-32b-instruct
        qwen2.5-7b-instruct       (fastest/cheapest)
        qwen-max                  (flagship)
        qwen-plus
        qwen-turbo
    """

    BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    def __init__(self, model_config: ModelConfig) -> None:
        super().__init__(model_config)
        self._api_key = os.environ.get("DASHSCOPE_API_KEY") or os.environ.get("QWEN_API_KEY")
        if not self._api_key:
            raise RuntimeError(
                "Qwen/DashScope API key not found. "
                "Set DASHSCOPE_API_KEY or QWEN_API_KEY, or use mock_mode=True."
            )

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion via DashScope OpenAI-compatible endpoint."""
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
                "DASHSCOPE_API_KEY/QWEN_API_KEY not valid. Set it or use mock_mode=True"
            )
        except openai.RateLimitError as exc:
            raise RuntimeError(f"Qwen/DashScope rate limit hit: {exc}") from exc
        except openai.APIError as exc:
            raise RuntimeError(f"Qwen/DashScope API error: {exc}") from exc
        elapsed_ms = (time.monotonic() - start) * 1000

        usage = response.usage
        log.info("qwen_complete", model=self.model_config.model_id, latency_ms=round(elapsed_ms, 1))

        return LLMResponse(
            content=response.choices[0].message.content or "",
            model=response.model or self.model_config.model_id,
            usage={
                "prompt_tokens": usage.prompt_tokens or 0,
                "completion_tokens": usage.completion_tokens or 0,
            },
            latency_ms=elapsed_ms,
        )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        """DashScope fine-tuning — stub with documentation.

        DashScope provides a fine-tuning API for Qwen models.
        See: https://help.aliyun.com/zh/model-studio/developer-reference/fine-tuning
        """
        from src.mh_research.config.types import FineTuneJob

        log.info("qwen_fine_tune_stub", model=self.model_name, dataset=dataset.name)
        return FineTuneJob(
            job_id=f"qwen-stub-{dataset.name}",
            model_name=self.model_name,
            status="stub",
            error=(
                "DashScope fine-tuning not yet implemented. "
                "See https://help.aliyun.com/zh/model-studio/developer-reference/fine-tuning"
            ),
        )
