"""YAML config loader with env var overrides and Pydantic validation."""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import structlog
import yaml

from .models import (
    ConsensusConfig,
    ModelConfig,
    PipelineConfig,
    RAGConfig,
    TrainingConfig,
)

log = structlog.get_logger()

# Explicit mapping from MH_ env vars to flat config keys.
# Values are (nested_key_path, cast_fn) tuples.
_ENV_OVERRIDES: dict[str, tuple[list[str], type]] = {
    "MH_MOCK_MODE": (["mock_mode"], lambda v: v.lower() in ("1", "true", "yes")),
    "MH_DOMAIN": (["domain"], str),
    "MH_EXPERIMENT_NAME": (["experiment_name"], str),
    "MH_CONSENSUS_THRESHOLD": (["consensus", "threshold"], float),
    "MH_MAX_ROUNDS": (["consensus", "max_rounds"], int),
}


def _apply_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Apply MH_ environment variable overrides to the raw config dict."""
    data = copy.deepcopy(data)
    for env_key, (path, cast) in _ENV_OVERRIDES.items():
        value = os.environ.get(env_key)
        if value is not None:
            node = data
            for part in path[:-1]:
                node = node.setdefault(part, {})
            node[path[-1]] = cast(value)
    return data


def _merge_domain_overrides(base: dict[str, Any], domain: dict[str, Any]) -> dict[str, Any]:
    """Shallow-merge domain overrides into base config.

    For list fields (e.g. models), domain overrides are applied per-name.
    For scalar/dict fields, domain values win over base values.

    Domain values winning means an explicitly-passed experiment config cannot lower a
    value its domain file also sets -- configs/mlx_local.yaml asking for max_rounds: 2
    silently ran 5 rounds because configs/domains/neuropsychology.yaml sets 5. The
    precedence is deliberate (domain specialization is the point), but a silent
    discard is not, so every replacement of an explicitly-set value is logged.
    """
    result = copy.deepcopy(base)

    for key, value in domain.items():
        if key == "models" and isinstance(value, list):
            # Merge per-model overrides by name
            base_models = {m["name"]: m for m in result.get("models", [])}
            for override in value:
                name = override.get("name")
                if name and name in base_models:
                    base_models[name].update(override)
            result["models"] = list(base_models.values())
        elif isinstance(value, dict) and isinstance(result.get(key), dict):
            for sub_key, sub_value in value.items():
                _log_replacement(f"{key}.{sub_key}", result[key].get(sub_key), sub_value)
            result[key] = {**result.get(key, {}), **value}
        else:
            _log_replacement(key, result.get(key), value)
            result[key] = value

    return result


def _log_replacement(key: str, old: Any, new: Any) -> None:
    """Warn when a domain file discards a value the passed config explicitly set."""
    if old is not None and old != new:
        log.warning(
            "config_domain_override",
            key=key,
            config_value=old,
            domain_value=new,
            note="The domain file wins; set this in configs/domains/<domain>.yaml instead.",
        )


def load_config(
    config_path: str | Path = "configs/default.yaml",
    domain_override: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """Load and validate the pipeline configuration.

    Resolution order (later wins):
    1. configs/default.yaml
    2. configs/domains/<domain>.yaml (if present)
    3. MH_ environment variables
    4. explicit ``overrides`` dict
    """
    # Load .env if present (best-effort)
    try:
        from dotenv import load_dotenv

        load_dotenv(dotenv_path=Path(".env"), override=False)
    except ImportError:
        pass

    config_path = Path(config_path)
    with config_path.open() as fh:
        data: dict[str, Any] = yaml.safe_load(fh) or {}

    # Determine domain
    domain = domain_override or data.get("domain", "neuropsychology")
    data["domain"] = domain

    # Load domain config if: (a) domain_override was passed, OR (b) config's own domain field is set
    effective_domain = domain_override or data.get("domain")
    if effective_domain and effective_domain != "default":
        domain_config_path = Path("configs/domains") / f"{effective_domain}.yaml"
        if domain_config_path.exists():
            with domain_config_path.open() as fh:
                domain_data: dict[str, Any] = yaml.safe_load(fh) or {}
            data = _merge_domain_overrides(data, domain_data)

    # Apply env var overrides
    data = _apply_env_overrides(data)

    # Apply explicit overrides
    if overrides:
        data.update(overrides)

    # Strip keys not in PipelineConfig (e.g. report, evaluation)
    known_keys = PipelineConfig.model_fields.keys()
    data = {k: v for k, v in data.items() if k in known_keys}

    return PipelineConfig.model_validate(data)


def get_mock_config() -> PipelineConfig:
    """Return a minimal valid PipelineConfig with mock_mode=True and all 5 models."""
    return PipelineConfig(
        domain="neuropsychology",
        experiment_name="mock",
        mock_mode=True,
        models=[
            ModelConfig(
                name="gpt4",
                provider="openai",
                model_id="gpt-4o",
                role="analytical_reasoner",
                is_mock=True,
            ),
            ModelConfig(
                name="claude",
                provider="anthropic",
                model_id="claude-sonnet-4-5-20250929",
                role="cautious_synthesizer",
                is_mock=True,
            ),
            ModelConfig(
                name="gemini",
                provider="google",
                model_id="gemini-1.5-pro",
                role="multimodal_integrator",
                is_mock=True,
            ),
            ModelConfig(
                name="llama",
                provider="local",
                model_id="ollama/llama3.1",
                role="pattern_matcher",
                is_mock=True,
            ),
            ModelConfig(
                name="mixtral",
                provider="local",
                model_id="ollama/mixtral",
                role="ensemble_thinker",
                is_mock=True,
            ),
        ],
        training=TrainingConfig(),
        consensus=ConsensusConfig(),
        rag=RAGConfig(),
    )
