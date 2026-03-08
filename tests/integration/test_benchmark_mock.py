"""Integration test: run benchmark end-to-end in mock mode."""
import asyncio
import pytest
from src.mh_research.config.loader import load_config
from src.mh_research.evaluation.harness import EvaluationHarness
from src.mh_research.config.types import DomainCase
from src.mh_research.models import ModelRegistry
from src.mh_research.rag import VectorStore


@pytest.mark.asyncio
async def test_benchmark_mock_mode():
    """Full benchmark runs in mock mode with a synthetic case."""
    config = load_config("configs/default.yaml")
    config = config.model_copy(update={"mock_mode": True})
    registry = ModelRegistry(config)
    vs = VectorStore(config.rag, persist_dir="/tmp/mh_test_benchmark")

    harness = EvaluationHarness(config, vs, registry)

    case = DomainCase(
        case_id="TEST-001",
        domain="neuropsychology",
        raw_input="Test case content " * 50,
        structured_data={"test_scores": {"FSIQ": 108, "WMI": 92}},
    )
    gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD", "category": "neurocognitive"}

    report = await harness.run([case], [gt])

    assert len(report.system_names) >= 4
    for system in report.system_names:
        assert len(report.results[system]) == 1
        assert report.results[system][0].overall_score >= 0.0
