"""
Real-mode integration tests.
Requires: OPENAI_API_KEY, ANTHROPIC_API_KEY

Run with:
    pytest tests/integration/test_real_mode.py -v -m integration

Skip in CI unless keys are available.
"""
import asyncio
import os

import pytest

SKIP_IF_NO_OPENAI = pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="OPENAI_API_KEY not set",
)
SKIP_IF_NO_ANTHROPIC = pytest.mark.skipif(
    not os.environ.get("ANTHROPIC_API_KEY"),
    reason="ANTHROPIC_API_KEY not set",
)


@SKIP_IF_NO_OPENAI
@pytest.mark.integration
def test_gpt4_real_inference():
    """GPT-4 client runs a single completion in real mode."""
    from src.mh_research.config.loader import get_mock_config
    from src.mh_research.models import ModelRegistry
    from src.mh_research.config.types import ChatMessage

    cfg = get_mock_config().model_copy(update={"mock_mode": False})
    gpt4_models = [m for m in cfg.models if m.name == "gpt4"]
    cfg = cfg.model_copy(update={"models": gpt4_models})
    registry = ModelRegistry(cfg)
    client = registry.get_client("gpt4")

    response = asyncio.run(client.complete([
        ChatMessage(role="user", content="Say 'integration test OK' and nothing else.")
    ]))
    assert "integration test" in response.content.lower() or "ok" in response.content.lower()


@SKIP_IF_NO_ANTHROPIC
@pytest.mark.integration
def test_claude_real_inference():
    """Claude client runs a single completion in real mode."""
    from src.mh_research.config.loader import get_mock_config
    from src.mh_research.models import ModelRegistry
    from src.mh_research.config.types import ChatMessage

    cfg = get_mock_config().model_copy(update={"mock_mode": False})
    claude_models = [m for m in cfg.models if m.name == "claude"]
    cfg = cfg.model_copy(update={"models": claude_models})
    registry = ModelRegistry(cfg)
    client = registry.get_client("claude")

    response = asyncio.run(client.complete([
        ChatMessage(role="user", content="Say 'integration test OK' and nothing else.")
    ]))
    assert response.content is not None


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"),
    reason="Pipeline integration test requires OPENAI_API_KEY",
)
@pytest.mark.integration
def test_full_pipeline_real_mode_single_case():
    """Full pipeline runs on a single synthetic case in real mode."""
    from src.mh_research.config.loader import get_mock_config
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner
    from src.mh_research.config.types import DomainCase

    cfg = get_mock_config().model_copy(update={"mock_mode": False})
    runner = PipelineRunner.from_config(cfg)
    case = DomainCase(
        case_id="integration_test_001",
        domain="neuropsychology",
        raw_input=(
            "Patient: 72yo female. Chief complaint: memory difficulties. "
            "MMSE: 22/30. Family reports increasing forgetfulness over 18 months."
        ),
    )
    output = asyncio.run(runner.run(case))
    assert output.case_id == "integration_test_001"
    assert output.confidence >= 0.0
    assert output.report is not None
