"""Tests for multi-turn debate round and token budget cap."""
import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock

from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus.debate_round import DebateRound


@pytest.fixture
def mock_case():
    return DomainCase(case_id="TEST-001", domain="neuropsychology", raw_input="Test case content " * 20)


@pytest.fixture
def mock_drafts():
    return [
        AgentDraft(agent_id=f"agent_{i}", agent_role="test", round_number=1, content=f"Draft {i}")
        for i in range(3)
    ]


@pytest.mark.asyncio
async def test_single_turn_default(mock_case, mock_drafts):
    """With turns=1 (default), each phase runs exactly once."""
    config = ConsensusConfig()
    # Phases return (drafts, tokens) so debate spend reaches the token budget.
    collab = MagicMock()
    collab.run = AsyncMock(return_value=(mock_drafts, 100))
    adversarial = MagicMock()
    adversarial.run = AsyncMock(return_value=(mock_drafts, 50))
    controller = MagicMock()

    dr = DebateRound(collab, adversarial, controller, config)
    result, summary, tokens = await dr.run(mock_drafts, mock_case, {}, 1)

    assert collab.run.call_count == 1
    assert adversarial.run.call_count == 1
    assert tokens == 150


@pytest.mark.asyncio
async def test_multi_turn(mock_case, mock_drafts):
    """With turns=3, each phase runs 3 times per round."""
    config = ConsensusConfig(collaborative_turns=3, adversarial_turns=2)
    collab = MagicMock()
    collab.run = AsyncMock(return_value=(mock_drafts, 100))
    adversarial = MagicMock()
    adversarial.run = AsyncMock(return_value=(mock_drafts, 50))
    controller = MagicMock()

    dr = DebateRound(collab, adversarial, controller, config)
    result, summary, tokens = await dr.run(mock_drafts, mock_case, {}, 1)

    assert collab.run.call_count == 3
    assert adversarial.run.call_count == 2
    # Every turn is counted, not just the last: 3x100 + 2x50.
    assert tokens == 400
    assert "3 collab" in summary
    assert "2 adversarial" in summary


@pytest.mark.asyncio
async def test_skip_nudge(mock_case, mock_drafts):
    """With skip_nudge=True, controller is never called even when previous_agreement > 0."""
    config = ConsensusConfig(skip_nudge=True)
    collab = MagicMock()
    collab.run = AsyncMock(return_value=(mock_drafts, 100))
    adversarial = MagicMock()
    adversarial.run = AsyncMock(return_value=(mock_drafts, 50))
    controller = MagicMock()
    controller.complete = AsyncMock()

    dr = DebateRound(collab, adversarial, controller, config)
    await dr.run(mock_drafts, mock_case, {}, 2, previous_agreement=0.6)

    controller.complete.assert_not_called()
