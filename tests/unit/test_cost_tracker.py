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
