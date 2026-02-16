"""Mixtral client via Ollama (LiteLLM Ollama provider)."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse
from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()


class MixtralClient(BaseLLMClient):
    """Mixtral via Ollama using LiteLLM's Ollama provider."""

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        import litellm
        model_id = self.model_config.model_id  # expected: "ollama/mixtral"
        if not model_id.startswith("ollama/"):
            model_id = f"ollama/{model_id}"
        start = time.time()
        try:
            resp = await litellm.acompletion(
                model=model_id,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=temperature if temperature is not None else self.model_config.temperature,
                max_tokens=max_tokens or self.model_config.max_tokens,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Ollama Mixtral call failed. Is Ollama running? "
                f"Start with: ollama serve && ollama pull mixtral "
                f"Original error: {exc}"
            ) from exc
        latency = (time.time() - start) * 1000
        log.info("mixtral_complete", model=model_id, latency_ms=round(latency, 1))
        return LLMResponse(
            content=resp.choices[0].message.content,
            model=self.model_config.model_id,
            usage={
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            },
            latency_ms=latency,
        )

    def supports_local_peft(self) -> bool:
        return True  # Mixtral supports LoRA training

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        log.info(
            "mixtral_fine_tune_stub",
            dataset=dataset.name,
            note="Run scripts/run_training.py --model mixtral for actual LoRA training",
        )
        return FineTuneJob(
            job_id=f"local-mixtral-{dataset.name}",
            model_name="mixtral",
            status="stub",
            adapter_path=f"data/adapters/mixtral_{dataset.name}",
        )
