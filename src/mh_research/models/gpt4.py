"""OpenAI GPT-4 client via LiteLLM."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse
from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()


class GPT4Client(BaseLLMClient):
    """OpenAI GPT-4 client via LiteLLM."""

    def __init__(self, model_config: "ModelConfig"):
        super().__init__(model_config)
        import os
        if not os.environ.get("OPENAI_API_KEY"):
            raise RuntimeError(
                "OPENAI_API_KEY environment variable is not set. "
                "Set it with: export OPENAI_API_KEY=sk-... "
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
        resp = await litellm.acompletion(
            model=self.model_config.model_id,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature if temperature is not None else self.model_config.temperature,
            max_tokens=max_tokens or self.model_config.max_tokens,
        )
        latency = (time.time() - start) * 1000
        log.info("gpt4_complete", model=self.model_config.model_id, latency_ms=round(latency, 1))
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
        """Initiate OpenAI fine-tuning job."""
        import os
        import openai

        client = openai.AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

        log.info("gpt4_fine_tune_upload", dataset=dataset.name, path=dataset.path)
        with open(dataset.path, "rb") as f:
            file_resp = await client.files.create(file=f, purpose="fine-tune")

        job = await client.fine_tuning.jobs.create(
            training_file=file_resp.id,
            model=self.model_config.model_id,
        )
        log.info("gpt4_fine_tune_started", job_id=job.id, status=job.status)
        return FineTuneJob(
            job_id=job.id,
            model_name=self.model_name,
            status="pending",
            metadata={"openai_status": job.status},
        )
