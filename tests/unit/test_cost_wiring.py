"""CostTracker must actually receive usage from real client calls.

The tracker, its pricing YAML and its aggregation logic were all complete, but
.record() was never called anywhere outside tests -- so every cost report read
0 tokens / $0.00 and the cost-vs-quality comparison was meaningless.
"""

import asyncio

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import ChatMessage
from src.mh_research.evaluation.cost_tracker import CostTracker
from src.mh_research.models import ModelRegistry


def _mock_registry():
    cfg = load_config("configs/default.yaml").model_copy(update={"mock_mode": True})
    return ModelRegistry(cfg)


def test_client_calls_are_recorded():
    registry = _mock_registry()
    tracker = CostTracker.from_yaml("configs/pricing.yaml")
    registry.attach_cost_tracker(tracker)

    async def go():
        for name in ("gpt4", "claude", "llama"):
            await registry.get_client(name).complete(
                [ChatMessage(role="user", content="hi")]
            )

    asyncio.run(go())
    report = tracker.report()

    assert report.num_calls == 3
    assert report.total_prompt_tokens > 0
    assert report.total_completion_tokens > 0
    assert report.total_cost_usd > 0
    assert set(report.per_model) == {"gpt4", "claude", "llama"}


def test_clients_built_after_attach_are_also_tracked():
    """Attaching once must cover clients created later, not just existing ones."""
    registry = _mock_registry()
    tracker = CostTracker.from_yaml("configs/pricing.yaml")
    registry.attach_cost_tracker(tracker)

    # gemini has not been built yet at attach time.
    asyncio.run(registry.get_client("gemini").complete([ChatMessage(role="user", content="hi")]))
    assert tracker.report().num_calls == 1


def test_untracked_registry_records_nothing_and_does_not_crash():
    registry = _mock_registry()
    asyncio.run(registry.get_client("gpt4").complete([ChatMessage(role="user", content="hi")]))
    # No tracker attached: the call still succeeds.


def test_inherited_complete_is_not_double_counted():
    """MLXClient inherits VLLMClient.complete; the wrapper must not stack."""
    from src.mh_research.models.mlx_client import MLXClient
    from src.mh_research.models.vllm_client import VLLMClient

    assert MLXClient.complete is VLLMClient.complete
