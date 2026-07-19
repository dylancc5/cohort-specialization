"""MLX client — local Apple Silicon inference via mlx_lm.server's OpenAI-compatible API.

mlx_lm.server exposes the same OpenAI-compatible chat-completions API that vLLM
does, so this reuses VLLMClient's litellm-based completion logic unchanged —
only the default local port differs (mlx_lm.server defaults to 8080, vLLM to 8000).

Unlike vLLM (CUDA-only), this runs natively on Apple Silicon via Metal — no
SSH tunnel to a remote GPU host needed.

Setup:
    pip install mh-research[mlx-serving]
    mlx_lm.server --model mlx-community/Llama-3.1-8B-Instruct-4bit --port 8080
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from src.mh_research.models.vllm_client import VLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

_DEFAULT_MLX_API_BASE = "http://localhost:8080/v1"


class MLXClient(VLLMClient):
    """Local Apple Silicon inference via mlx_lm.server (Metal-backed, no CUDA required)."""

    def __init__(self, model_config: "ModelConfig"):
        super().__init__(model_config)
        if "api_base" not in model_config.metadata:
            self._api_base = _DEFAULT_MLX_API_BASE

    def supports_local_peft(self) -> bool:
        # mlx_lm.server has no LoRA hot-load endpoint equivalent to vLLM's.
        return False

    def load_adapter(self, adapter_path: str, adapter_name: str) -> None:
        raise NotImplementedError(
            "mlx_lm.server does not support hot-loading LoRA adapters. "
            "Fuse the adapter into the model weights with `mlx_lm.fuse` and "
            "restart the server instead."
        )
