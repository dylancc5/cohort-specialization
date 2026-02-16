import pytest
from src.mh_research.consensus import WeightTracker

AGENTS = ["gpt4", "claude", "gemini", "llama", "mixtral"]

class TestWeightTracker:
    def test_initial_weights_equal(self):
        wt = WeightTracker(AGENTS)
        weights = wt.get_weights()
        assert len(weights) == 5
        values = list(weights.values())
        assert all(abs(v - values[0]) < 1e-6 for v in values)

    def test_weights_sum_to_one(self):
        wt = WeightTracker(AGENTS)
        assert abs(sum(wt.get_weights().values()) - 1.0) < 1e-6

    def test_update_shifts_weights(self):
        wt = WeightTracker(AGENTS)
        before = wt.get_weights()["gpt4"]
        wt.update("gpt4", accuracy_delta=0.5)
        after = wt.get_weights()["gpt4"]
        assert after > before

    def test_weights_still_sum_to_one_after_update(self):
        wt = WeightTracker(AGENTS)
        wt.update("gpt4", accuracy_delta=0.5)
        wt.update("claude", accuracy_delta=-0.3)
        assert abs(sum(wt.get_weights().values()) - 1.0) < 1e-6

    def test_unknown_agent_raises(self):
        wt = WeightTracker(AGENTS)
        with pytest.raises(ValueError):
            wt.update("unknown_model", accuracy_delta=0.1)

    def test_reset(self):
        wt = WeightTracker(AGENTS)
        wt.update("gpt4", accuracy_delta=1.0)
        wt.reset()
        weights = wt.get_weights()
        values = list(weights.values())
        assert all(abs(v - values[0]) < 1e-6 for v in values)

    def test_serialization_roundtrip(self):
        wt = WeightTracker(AGENTS)
        wt.update("gpt4", accuracy_delta=0.3)
        d = wt.to_dict()
        wt2 = WeightTracker.from_dict(d)
        assert abs(wt.get_weights()["gpt4"] - wt2.get_weights()["gpt4"]) < 1e-6
