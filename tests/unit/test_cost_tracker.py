"""Tests for CostTracker token aggregation and cost computation."""
import pytest
from src.mh_research.evaluation.cost_tracker import CostTracker, PricingConfig, ModelPricing


def test_record_and_total_tokens():
    tracker = CostTracker()
    tracker.record("gpt4", {"prompt_tokens": 100, "completion_tokens": 50}, latency_ms=200.0)
    tracker.record("claude", {"prompt_tokens": 80, "completion_tokens": 40}, latency_ms=150.0)
    assert tracker.get_total_tokens() == 270


def test_cost_report_aggregation():
    pricing = PricingConfig(
        models={"gpt4": ModelPricing(input_per_1m=30.0, output_per_1m=60.0)},
        default=ModelPricing(input_per_1m=10.0, output_per_1m=30.0),
    )
    tracker = CostTracker(pricing)
    tracker.record("gpt4", {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000},
                   latency_ms=1000.0, phase="collaborative", round_number=1)

    report = tracker.report()
    assert report.total_tokens == 2_000_000
    assert report.per_model["gpt4"]["cost_usd"] == pytest.approx(90.0)
    assert "collaborative" in report.per_phase
    assert 1 in report.per_round


def test_empty_tracker():
    tracker = CostTracker()
    report = tracker.report()
    assert report.total_tokens == 0
    assert report.total_cost_usd == 0.0
    assert report.num_calls == 0


def test_reset():
    tracker = CostTracker()
    tracker.record("gpt4", {"prompt_tokens": 100, "completion_tokens": 50}, latency_ms=100.0)
    tracker.reset()
    assert tracker.get_total_tokens() == 0


class TestLocalModelsAreFree:
    """A free local run must not report paid-API spend.

    Pricing was an exact dict lookup falling through to the $10/$30 default, so the
    five-agent MLX cohort (mlx_analytical_reasoner et al., none of them keys in
    pricing.yaml) reported $2.27 for a run that cost nothing.
    """

    def test_unlisted_local_model_prices_at_zero(self):
        from src.mh_research.evaluation.cost_tracker import CostTracker, PricingConfig

        tracker = CostTracker(PricingConfig())
        tracker.record("mlx_analytical_reasoner",
                       {"prompt_tokens": 100_000, "completion_tokens": 100_000}, 0.0)
        assert tracker.report().total_cost_usd == 0.0
        assert tracker.report().total_tokens == 200_000

    def test_unlisted_paid_model_still_uses_the_default(self):
        from src.mh_research.evaluation.cost_tracker import CostTracker, PricingConfig

        tracker = CostTracker(PricingConfig())
        tracker.record("some_new_frontier_model",
                       {"prompt_tokens": 100_000, "completion_tokens": 100_000}, 0.0)
        assert tracker.report().total_cost_usd > 0.0

    def test_explicit_pricing_entry_wins_over_the_prefix_rule(self):
        from src.mh_research.evaluation.cost_tracker import (
            CostTracker, ModelPricing, PricingConfig,
        )

        cfg = PricingConfig(models={"llama": ModelPricing(input_per_1m=1.0, output_per_1m=1.0)})
        tracker = CostTracker(cfg)
        tracker.record("llama", {"prompt_tokens": 1_000_000, "completion_tokens": 0}, 0.0)
        assert tracker.report().total_cost_usd == 1.0

    def test_provider_local_is_free_regardless_of_name(self):
        """provider is the honest discriminator; the name prefix is only a fallback."""
        from src.mh_research.evaluation.cost_tracker import CostTracker, PricingConfig

        tracker = CostTracker(PricingConfig())
        tracker.record("some_local_finetune", {"prompt_tokens": 1_000_000,
                                               "completion_tokens": 0}, 0.0,
                       provider="local")
        assert tracker.report().total_cost_usd == 0.0

    def test_hosted_llama_still_costs_money(self):
        """A hosted Llama (Together/Groq) is not free just because of its name."""
        from src.mh_research.evaluation.cost_tracker import CostTracker, PricingConfig

        tracker = CostTracker(PricingConfig())
        tracker.record("llama_3_70b", {"prompt_tokens": 1_000_000,
                                       "completion_tokens": 0}, 0.0,
                       provider="together")
        assert tracker.report().total_cost_usd > 0.0
