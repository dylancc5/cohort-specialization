"""generate_batch must bound concurrency, or a real batch trips provider rate limits."""

import asyncio
from unittest.mock import patch

from src.mh_research.training.synthetic_case_generator import SyntheticCaseGenerator


def _tracking_generate_case(counters):
    async def fake(self, difficulty="intermediate", diagnosis_target=None, demographic_seed=None):
        counters["live"] += 1
        counters["peak"] = max(counters["peak"], counters["live"])
        await asyncio.sleep(0.01)
        counters["live"] -= 1
        return ("case", ["trace"])

    return fake


def test_generate_batch_respects_max_concurrency():
    """Previously fired all n requests at once via a bare asyncio.gather."""
    counters = {"live": 0, "peak": 0}
    with patch.object(SyntheticCaseGenerator, "generate_case", _tracking_generate_case(counters)):
        generator = SyntheticCaseGenerator(client=None, max_concurrency=3)
        results = asyncio.run(generator.generate_batch(20))

    assert len(results) == 20
    assert counters["peak"] <= 3


def test_generate_batch_concurrency_is_configurable():
    counters = {"live": 0, "peak": 0}
    with patch.object(SyntheticCaseGenerator, "generate_case", _tracking_generate_case(counters)):
        generator = SyntheticCaseGenerator(client=None, max_concurrency=10)
        asyncio.run(generator.generate_batch(20))

    assert counters["peak"] <= 10
    # Confirms the bound is the semaphore doing work, not incidental scheduling.
    assert counters["peak"] > 3
