"""Local model client via vLLM's OpenAI-compatible API.

vLLM serves models locally (no data egress) and supports hot-loading LoRA adapters.

Setup:
    pip install mh-research[serving]
    python -m vllm.entrypoints.openai.api_server \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --enable-lora \\
        --port 8000
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse
from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()

_DEFAULT_API_BASE = "http://localhost:8000/v1"


class VLLMClient(BaseLLMClient):
    """Local model inference via vLLM's OpenAI-compatible REST API.

    Supports LoRA adapter hot-loading via vLLM's /v1/load_lora_adapter endpoint.
    api_base can be overridden via model_config.metadata["api_base"] to support
    SSH-tunnelled HPC nodes (e.g. ssh -L 8000:localhost:8000 user@hpc-node).
    """

    def __init__(self, model_config: "ModelConfig"):
        super().__init__(model_config)
        self._api_base = (model_config.metadata.get("api_base", _DEFAULT_API_BASE)).rstrip("/")

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        import litellm

        model_id = self.model_config.model_id
        # LiteLLM routes to an OpenAI-compatible endpoint when given api_base
        litellm_model = f"openai/{model_id}"
        start = time.time()
        try:
            resp = await litellm.acompletion(
                model=litellm_model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=temperature if temperature is not None else self.model_config.temperature,
                max_tokens=max_tokens or self.model_config.max_tokens,
                api_base=self._api_base,
                api_key="EMPTY",  # vLLM doesn't require a key
            )
        except Exception as exc:
            raise RuntimeError(
                f"vLLM call failed for model '{model_id}'. "
                f"Is vLLM running at {self._api_base}? "
                f"Start with: python -m vllm.entrypoints.openai.api_server "
                f"--model {model_id} --enable-lora "
                f"Original error: {exc}"
            ) from exc

        latency = (time.time() - start) * 1000
        log.info("vllm_complete", model=model_id, latency_ms=round(latency, 1))
        return LLMResponse(
            content=resp.choices[0].message.content,
            model=model_id,
            usage={
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            },
            latency_ms=latency,
        )

    def supports_local_peft(self) -> bool:
        return True

    def load_adapter(self, adapter_path: str, adapter_name: str) -> None:
        """Hot-load a LoRA adapter into the running vLLM server.

        Requires vLLM started with --enable-lora.
        Safe to call after training — logs a warning if the server is unreachable
        rather than crashing (training runs may not have vLLM running).
        """
        import urllib.error
        import urllib.request
        import json

        payload = json.dumps({
            "lora_name": adapter_name,
            "lora_path": adapter_path,
        }).encode("utf-8")
        url = f"{self._api_base}/load_lora_adapter"
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                log.info(
                    "vllm_adapter_loaded",
                    model=self.model_config.model_id,
                    adapter_name=adapter_name,
                    adapter_path=adapter_path,
                    status=response.status,
                )
        except urllib.error.URLError as exc:
            log.warning(
                "vllm_adapter_load_failed",
                model=self.model_config.model_id,
                adapter_name=adapter_name,
                adapter_path=adapter_path,
                error=str(exc),
                note="vLLM server may not be running. Adapter will need to be loaded manually.",
            )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        log.info(
            "vllm_fine_tune_stub",
            dataset=dataset.name,
            note="Fine-tuning for vLLM-served models is handled by PEFTTrainer. "
                 "Run scripts/run_training.py to produce a LoRA adapter, "
                 "then load it with load_adapter().",
        )
        return FineTuneJob(
            job_id=f"vllm-stub-{dataset.name}",
            model_name=self.model_config.model_id,
            status="stub",
            adapter_path=f"data/adapters/{self.model_config.name}_{dataset.name}",
        )
