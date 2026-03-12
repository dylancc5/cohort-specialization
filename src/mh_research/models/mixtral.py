"""Mixtral client — delegates to VLLMClient for local GPU inference."""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.mh_research.models.vllm_client import VLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig


class MixtralClient(VLLMClient):
    """Mixtral inference via vLLM (fully local, no data egress, supports LoRA adapters)."""

    def __init__(self, model_config: "ModelConfig"):
        super().__init__(model_config)
