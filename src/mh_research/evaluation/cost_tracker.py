"""Token usage aggregation and cost calculation with configurable pricing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel


class ModelPricing(BaseModel):
    """Per-model token pricing (USD per 1M tokens)."""
    input_per_1m: float = 0.0
    output_per_1m: float = 0.0


FREE_MODEL_PREFIXES = ("mlx", "llama", "mixtral", "local", "mock")


class PricingConfig(BaseModel):
    """Pricing configuration loaded from YAML."""
    models: dict[str, ModelPricing] = {}
    default: ModelPricing = ModelPricing(input_per_1m=10.0, output_per_1m=30.0)

    def for_model(self, model: str, provider: str = "") -> ModelPricing:
        """Price a model, treating locally-served ones as free.

        Lookup used to be an exact dict hit falling through to the $10/$30 default, so
        a free local cohort named mlx_analytical_reasoner et al. was billed at paid-API
        rates -- a 5-agent MLX run on this machine reported $2.27 of spend that never
        happened. Anything served locally costs nothing but electricity.

        ``provider`` is the reliable discriminator; the name-prefix fallback only
        applies when the caller could not supply one, and is deliberately narrower
        than "looks local" because a hosted Llama (Together, Groq) does cost money.
        """
        if model in self.models:
            return self.models[model]
        if provider == "local" or (not provider and model.lower().startswith(FREE_MODEL_PREFIXES)):
            return ModelPricing(input_per_1m=0.0, output_per_1m=0.0)
        return self.default


@dataclass
class UsageRecord:
    """Single LLM call usage record."""
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    phase: str = ""
    round_number: int = 0
    provider: str = ""


@dataclass
class CostReport:
    """Aggregated cost report for a pipeline run."""
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    per_model: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_phase: dict[str, dict[str, Any]] = field(default_factory=dict)
    per_round: dict[int, dict[str, Any]] = field(default_factory=dict)
    num_calls: int = 0


class CostTracker:
    """Aggregates token usage across a pipeline run and computes costs."""

    def __init__(self, pricing_config: PricingConfig | None = None):
        self._pricing = pricing_config or PricingConfig()
        self._records: list[UsageRecord] = []

    @classmethod
    def from_yaml(cls, path: str | Path = "configs/pricing.yaml") -> "CostTracker":
        """Load pricing from YAML config file."""
        path = Path(path)
        if path.exists():
            with open(path) as f:
                data = yaml.safe_load(f) or {}
            pricing = PricingConfig(**data)
        else:
            pricing = PricingConfig()
        return cls(pricing)

    def record(self, model: str, usage: dict[str, int], latency_ms: float,
               phase: str = "", round_number: int = 0, provider: str = "") -> None:
        """Record a single LLM call's usage.

        ``provider`` lets locally-served models price at zero without guessing from
        the model's name.
        """
        self._records.append(UsageRecord(
            model=model,
            provider=provider,
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            phase=phase,
            round_number=round_number,
        ))

    def get_total_tokens(self) -> int:
        """Return total tokens used so far."""
        return sum(r.prompt_tokens + r.completion_tokens for r in self._records)

    def report(self) -> CostReport:
        """Generate aggregated cost report."""
        cost_report = CostReport()
        for r in self._records:
            cost_report.total_prompt_tokens += r.prompt_tokens
            cost_report.total_completion_tokens += r.completion_tokens
            cost_report.total_latency_ms += r.latency_ms
            cost_report.num_calls += 1

            if r.model not in cost_report.per_model:
                cost_report.per_model[r.model] = {
                    "prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0,
                    "calls": 0, "provider": r.provider,
                }
            cost_report.per_model[r.model]["prompt_tokens"] += r.prompt_tokens
            cost_report.per_model[r.model]["completion_tokens"] += r.completion_tokens
            cost_report.per_model[r.model]["calls"] += 1

            if r.phase:
                if r.phase not in cost_report.per_phase:
                    cost_report.per_phase[r.phase] = {
                        "prompt_tokens": 0, "completion_tokens": 0, "calls": 0
                    }
                cost_report.per_phase[r.phase]["prompt_tokens"] += r.prompt_tokens
                cost_report.per_phase[r.phase]["completion_tokens"] += r.completion_tokens
                cost_report.per_phase[r.phase]["calls"] += 1

            if r.round_number > 0:
                if r.round_number not in cost_report.per_round:
                    cost_report.per_round[r.round_number] = {
                        "prompt_tokens": 0, "completion_tokens": 0, "calls": 0
                    }
                cost_report.per_round[r.round_number]["prompt_tokens"] += r.prompt_tokens
                cost_report.per_round[r.round_number]["completion_tokens"] += r.completion_tokens
                cost_report.per_round[r.round_number]["calls"] += 1

        cost_report.total_tokens = cost_report.total_prompt_tokens + cost_report.total_completion_tokens

        for model, stats in cost_report.per_model.items():
            pricing = self._pricing.for_model(model, stats.get("provider", ""))
            cost = (stats["prompt_tokens"] / 1_000_000 * pricing.input_per_1m +
                    stats["completion_tokens"] / 1_000_000 * pricing.output_per_1m)
            stats["cost_usd"] = cost
            cost_report.total_cost_usd += cost

        return cost_report

    def reset(self) -> None:
        """Clear all recorded usage."""
        self._records.clear()
