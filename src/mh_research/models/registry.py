"""ModelRegistry — factory for LLM clients that respects mock_mode."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from src.mh_research.models.base import BaseLLMClient
from src.mh_research.models.mock import MockLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig, PipelineConfig

log = structlog.get_logger()


class ModelRegistry:
    """Factory for LLM clients. Respects mock_mode to swap all clients to MockLLMClient."""

    def __init__(self, config: "PipelineConfig"):
        self._config = config
        self._clients: dict[str, BaseLLMClient] = {}
        self._cost_tracker = None

    def attach_cost_tracker(self, tracker) -> None:
        """Route every client's token usage into ``tracker``.

        Applies to clients already built and to any built later, so attaching once
        after constructing the registry covers the whole run. Without this, a
        CostTracker records nothing and cost_report() reads 0 tokens / $0.00.
        """
        self._cost_tracker = tracker
        for client in self._clients.values():
            client.cost_tracker = tracker

    def set_cost_labels(self, phase: str = "", round_number: int = 0) -> None:
        """Label subsequently recorded usage, for the per-phase/per-round breakdowns."""
        for client in self._clients.values():
            client.cost_phase = phase
            client.cost_round = round_number

    def get_client(self, model_name: str) -> BaseLLMClient:
        """Return (cached) client for the given model name."""
        if model_name not in self._clients:
            client = self._build_client(model_name)
            client.cost_tracker = self._cost_tracker
            self._clients[model_name] = client
        return self._clients[model_name]

    def get_controller_client(self, preferred: str = "gpt4") -> BaseLLMClient:
        """Client for orchestration duties (controller nudge, baselines).

        PipelineRunner and EvaluationHarness both hardcoded get_client("gpt4"), so the
        whole pipeline refused to run unless a model was literally named "gpt4" --
        which a local-only or renamed cohort never is. Falls back to the first
        configured model.
        """
        names = [m.name for m in self._config.models]
        if not names:
            raise ValueError("No models configured; cannot build a controller client.")
        chosen = preferred if preferred in names else names[0]
        if chosen != preferred:
            log.info(
                "controller_model_fallback",
                preferred=preferred,
                chosen=chosen,
                note="No model named after the preferred controller; using the first configured model.",
            )
        return self.get_client(chosen)

    def get_all_clients(self) -> dict[str, BaseLLMClient]:
        """Return clients for all configured models."""
        return {m.name: self.get_client(m.name) for m in self._config.models}

    @staticmethod
    def _resolve_local_backend(model_cfg, local_map: dict) -> str:
        """Pick the client class for a local model.

        Selection used to be by the config entry's *name*, so a local model had to be
        literally named "llama", "mixtral" or "mlx". That made a multi-agent local
        cohort impossible -- five MLX agents need five distinct names, and every name
        but one would fail. Name is now the last resort, behind an explicit
        `metadata.backend` and inference from model_id.
        """
        backend = str(model_cfg.metadata.get("backend", "")).lower()
        if backend:
            if backend not in local_map:
                raise ValueError(
                    f"Unknown local backend {backend!r} for model "
                    f"{model_cfg.name!r}. Supported: {sorted(local_map)}"
                )
            return backend

        if model_cfg.name in local_map:
            return model_cfg.name

        model_id = str(model_cfg.model_id or "").lower()
        for candidate in ("mlx", "mixtral", "llama"):
            if candidate in model_id:
                return candidate

        raise ValueError(
            f"Cannot determine the local backend for model {model_cfg.name!r} "
            f"(model_id={model_cfg.model_id!r}). Set metadata.backend to one of "
            f"{sorted(local_map)}."
        )

    def _build_client(self, model_name: str) -> BaseLLMClient:
        try:
            model_cfg = next(m for m in self._config.models if m.name == model_name)
        except StopIteration:
            raise ValueError(
                f"Model '{model_name}' not found in pipeline config. "
                f"Available: {[m.name for m in self._config.models]}"
            )

        if self._config.mock_mode or model_cfg.is_mock:
            log.debug("model_registry_mock", model=model_name)
            return MockLLMClient(model_cfg)

        # Lazy imports — only load provider clients when actually needed
        from src.mh_research.models.claude import ClaudeClient
        from src.mh_research.models.deepseek import DeepSeekClient
        from src.mh_research.models.gemini import GeminiClient
        from src.mh_research.models.gpt4 import GPT4Client
        from src.mh_research.models.llama import LlamaClient
        from src.mh_research.models.mixtral import MixtralClient
        from src.mh_research.models.mlx_client import MLXClient
        from src.mh_research.models.qwen import QwenClient

        provider_map = {
            "openai": GPT4Client,
            "anthropic": ClaudeClient,
            "google": GeminiClient,
            "qwen": QwenClient,
            "deepseek": DeepSeekClient,
        }
        local_map = {
            "llama": LlamaClient,
            "mixtral": MixtralClient,
            "mlx": MLXClient,
        }

        if model_cfg.provider == "local":
            backend = self._resolve_local_backend(model_cfg, local_map)
            log.info(
                "model_registry_build", model=model_name, provider="local", backend=backend
            )
            return local_map[backend](model_cfg)

        if model_cfg.provider not in provider_map:
            raise ValueError(
                f"Unknown provider '{model_cfg.provider}' for model '{model_name}'. "
                f"Supported providers: {list(provider_map.keys())} + 'local'"
            )

        log.info("model_registry_build", model=model_name, provider=model_cfg.provider)
        return provider_map[model_cfg.provider](model_cfg)
