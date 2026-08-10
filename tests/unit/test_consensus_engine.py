import pytest
import asyncio
from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import AgentDraft, DomainCase, AgentVote

class TestConsensusEngine:
    """
    Tests for ConsensusEngine using fully mocked debate components.
    The key behaviors to test:
    - Reaches consensus when agreement >= threshold
    - Escalates when max_rounds exceeded
    - Stability detection works correctly
    """

    @pytest.fixture
    def agreeing_drafts(self):
        """5 drafts with identical positions — should reach consensus in round 1."""
        diagnosis = "Mild NCD (DSM-5 331.83) following TBI."
        return [
            AgentDraft(agent_id=name, agent_role="analytical_reasoner",
                       round_number=1, content=diagnosis, confidence=0.88)
            for name in ["gpt4", "claude", "gemini", "llama", "mixtral"]
        ]

    @pytest.fixture
    def disagreeing_drafts(self):
        """5 drafts with different positions — will NOT reach consensus."""
        positions = [
            "Mild NCD following TBI.",
            "Major depressive disorder causing apparent cognitive impairment.",
            "Normal cognitive functioning within expected variation.",
            "Mild NCD following TBI with significant depression comorbidity.",
            "Post-concussive syndrome without formal NCD criteria met.",
        ]
        return [
            AgentDraft(agent_id=name, agent_role="analytical_reasoner",
                       round_number=1, content=pos, confidence=0.70)
            for name, pos in zip(["gpt4", "claude", "gemini", "llama", "mixtral"], positions)
        ]

    def test_consensus_reached_when_all_agree(self, agreeing_drafts, consensus_config,
                                               weight_tracker):
        """VoteCollector.compute_agreement returns >=threshold when all agents share a position."""
        from src.mh_research.consensus import VoteCollector

        vote_collector = VoteCollector(weight_tracker)

        # Build votes with identical positions
        position = "Mild NCD 331.83 following TBI"
        votes = [
            AgentVote(
                agent_id=name,
                vote_weight=0.2,
                position=position,
                confidence=0.88,
                supporting_arguments=["WMI deficit", "PSI deficit"],
                dissenting_arguments=[],
            )
            for name in ["gpt4", "claude", "gemini", "llama", "mixtral"]
        ]

        agreement_score = vote_collector.compute_agreement(votes)
        assert agreement_score >= consensus_config.threshold
        assert agreement_score > 0.9  # All 5 agents agree → full weight

    @pytest.mark.asyncio
    async def test_escalation_when_no_consensus(self, disagreeing_drafts, simple_case,
                                                 weight_tracker):
        """When agents can't agree in 2 rounds (using max_rounds=2), escalation is triggered."""
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import ConsensusEngine, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        # Use max_rounds=2 so this test runs fast
        tight_config = ConsensusConfig(threshold=0.99, max_rounds=2)

        mock_clients = {
            name: MockLLMClient(ModelConfig(
                name=name, provider="openai", model_id="gpt-4o", role="analytical_reasoner"
            ))
            for name in ["gpt4", "claude", "gemini", "llama", "mixtral"]
        }

        collab = CollaborativePhase()
        adversarial = AdversarialPhase()
        debate = DebateRound(collab, adversarial, mock_clients["gpt4"], tight_config)
        vote_collector = VoteCollector(weight_tracker)
        engine = ConsensusEngine(tight_config, weight_tracker, debate, vote_collector)

        result = await engine.run(disagreeing_drafts, simple_case, mock_clients)

        assert result.requires_escalation is True
        assert result.rounds_taken == 2

    def test_stability_check_no_change(self, agreeing_drafts):
        """Stability check returns True when position hashes don't change."""
        from src.mh_research.consensus.consensus_engine import ConsensusEngine
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import WeightTracker, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        wt = WeightTracker(["gpt4", "claude", "gemini", "llama", "mixtral"])
        mock_client = MockLLMClient(ModelConfig(name="gpt4", provider="openai",
                                                 model_id="gpt-4o", role="analytical_reasoner"))
        engine = ConsensusEngine(
            ConsensusConfig(),
            wt,
            DebateRound(CollaborativePhase(), AdversarialPhase(), mock_client, ConsensusConfig()),
            VoteCollector(wt),
        )

        # History stores each draft's full model_dump(), so build it that way rather
        # than hand-rolling a hash-only dict -- stability now reads content.
        history = [{"drafts": [d.model_dump() for d in agreeing_drafts]}]
        stable = engine._check_stability(agreeing_drafts, history)
        assert stable is True

    def test_stability_tolerates_rewording_of_the_same_position(self, agreeing_drafts):
        """Stability compared md5 of the whole draft, so temperature > 0 broke it.

        Any real model rewords its draft each round, the hash always changed,
        stability_counter never reached stability_window, and consensus was
        unreachable -- an MLX run hit agreement 1.0 and still ran all 5 rounds.
        """
        from src.mh_research.consensus.consensus_engine import ConsensusEngine
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import WeightTracker, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        wt = WeightTracker([d.agent_id for d in agreeing_drafts])
        mock_client = MockLLMClient(ModelConfig(name="gpt4", provider="openai",
                                                model_id="gpt-4o", role="analytical_reasoner"))
        engine = ConsensusEngine(
            ConsensusConfig(), wt,
            DebateRound(CollaborativePhase(), AdversarialPhase(), mock_client, ConsensusConfig()),
            VoteCollector(wt),
        )

        base = ("The claimant presents with mild neurocognitive disorder following "
                "traumatic brain injury with processing speed deficits noted")
        reworded = ("The claimant presents with mild neurocognitive disorder following "
                    "traumatic brain injury and processing speed deficits are noted")
        moved = "No cognitive impairment is present and all scores fall within normal limits"

        previous = [d.model_copy(update={"content": base}) for d in agreeing_drafts]
        history = [{"drafts": [d.model_dump() for d in previous]}]

        same = [d.model_copy(update={"content": reworded}) for d in agreeing_drafts]
        assert engine._check_stability(same, history) is True

        # A genuine change of position must still register as unstable.
        changed = list(same)
        changed[0] = changed[0].model_copy(update={"content": moved})
        assert engine._check_stability(changed, history) is False

    def test_stability_check_with_change(self, agreeing_drafts):
        """Stability check returns False when position changes."""
        from src.mh_research.consensus.consensus_engine import ConsensusEngine
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import WeightTracker, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        wt = WeightTracker(["gpt4", "claude", "gemini", "llama", "mixtral"])
        mock_client = MockLLMClient(ModelConfig(name="gpt4", provider="openai",
                                                 model_id="gpt-4o", role="analytical_reasoner"))
        engine = ConsensusEngine(
            ConsensusConfig(),
            wt,
            DebateRound(CollaborativePhase(), AdversarialPhase(), mock_client, ConsensusConfig()),
            VoteCollector(wt),
        )

        # History has different hashes than current
        history = [{"drafts": [{"agent_id": d.agent_id, "position_hash": "old_hash_" + d.agent_id}
                                for d in agreeing_drafts]}]
        stable = engine._check_stability(agreeing_drafts, history)
        assert stable is False
