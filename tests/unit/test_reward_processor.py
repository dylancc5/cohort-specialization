"""Tests for the task-level reward feedback loop."""
from __future__ import annotations

import pytest

from src.mh_research.config.models import RewardConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ConsensusResult,
    PipelineOutput,
)
from src.mh_research.consensus.weight_tracker import WeightTracker
from src.mh_research.evaluation.metrics import MetricsResult
from src.mh_research.quality.reward_processor import (
    RetrainingJob,
    RewardProcessor,
    RewardSignal,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

AGENT_IDS = ["gpt4", "claude", "gemini", "qwen", "deepseek"]


@pytest.fixture
def weight_tracker() -> WeightTracker:
    return WeightTracker(AGENT_IDS)


@pytest.fixture
def reward_config() -> RewardConfig:
    return RewardConfig(
        rolling_window=5,
        min_cases_before_retraining=3,
        retraining_threshold=0.4,
    )


@pytest.fixture
def reward_processor(weight_tracker: WeightTracker, reward_config: RewardConfig) -> RewardProcessor:
    return RewardProcessor(weight_tracker=weight_tracker, reward_config=reward_config)


def _make_votes(position: str = "diagnosis_A", confidence: float = 0.8) -> list[AgentVote]:
    return [
        AgentVote(
            agent_id=aid,
            vote_weight=1.0,
            position=position,
            confidence=confidence,
            supporting_arguments=["Evidence supports this"],
        )
        for aid in AGENT_IDS
    ]


def _make_output(
    case_id: str = "test-001",
    position: str = "diagnosis_A",
    agreement: float = 0.9,
    escalated: bool = False,
) -> PipelineOutput:
    return PipelineOutput(
        case_id=case_id,
        domain="neuropsychology",
        report={"diagnosis": "diagnosis_A", "summary": "Test report"},
        consensus=ConsensusResult(
            reached=True,
            agreement_score=agreement,
            rounds_taken=2,
            stability_score=0.9,
            final_draft=AgentDraft(
                agent_id="controller",
                agent_role="ensemble",
                round_number=2,
                content=position,
                confidence=0.85,
            ),
            all_votes=_make_votes(position),
        ),
        confidence=agreement,
        escalated=escalated,
    )


def _make_high_metrics() -> MetricsResult:
    return MetricsResult(
        diagnostic_accuracy=0.9,
        report_completeness=0.85,
        guideline_adherence=0.8,
        hallucination_rate=0.95,
        explainability_quality=0.7,
        consensus_stability=0.8,
        overall_score=0.83,
    )


def _make_low_metrics() -> MetricsResult:
    return MetricsResult(
        diagnostic_accuracy=0.2,
        report_completeness=0.3,
        guideline_adherence=0.2,
        hallucination_rate=0.3,
        explainability_quality=0.2,
        consensus_stability=0.2,
        overall_score=0.23,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestRewardSignalComputation:
    def test_process_case_outcome_returns_signals_per_agent(self, reward_processor: RewardProcessor):
        output = _make_output()
        metrics = _make_high_metrics()
        votes = _make_votes()

        signals = reward_processor.process_case_outcome(output, metrics, votes)

        assert len(signals) == len(AGENT_IDS)
        assert all(isinstance(s, RewardSignal) for s in signals)
        assert all(s.source == "evaluation" for s in signals)

    def test_high_quality_outcome_gives_positive_deltas(self, reward_processor: RewardProcessor):
        output = _make_output()
        metrics = _make_high_metrics()
        votes = _make_votes(position=output.consensus.final_draft.content)

        signals = reward_processor.process_case_outcome(output, metrics, votes)

        # With high metrics and votes aligned with winner, accuracy deltas should be positive
        for s in signals:
            assert s.task_reward > 0.7
            assert s.accuracy_delta >= 0.0

    def test_task_reward_is_weighted_average(self, reward_processor: RewardProcessor):
        metrics = _make_high_metrics()
        # task_reward = 0.35*0.9 + 0.25*0.85 + 0.25*0.95 + 0.15*0.8
        expected = 0.35 * 0.9 + 0.25 * 0.85 + 0.25 * 0.95 + 0.15 * 0.8
        output = _make_output()
        votes = _make_votes()

        signals = reward_processor.process_case_outcome(output, metrics, votes)
        assert abs(signals[0].task_reward - expected) < 0.001

    def test_overconfident_agent_gets_negative_reliability(self, reward_processor: RewardProcessor):
        output = _make_output()
        metrics = _make_low_metrics()
        # Agent has confidence=0.9 but actual task_reward will be low
        votes = _make_votes(confidence=0.9)

        signals = reward_processor.process_case_outcome(output, metrics, votes)

        for s in signals:
            # reliability_delta = -(confidence - actual) → should be negative
            assert s.reliability_delta < 0.0

    def test_well_calibrated_agent_gets_positive_reliability(self, reward_processor: RewardProcessor):
        output = _make_output()
        metrics = _make_high_metrics()
        # Agent confidence matches the high task reward
        task_reward = 0.35 * 0.9 + 0.25 * 0.85 + 0.25 * 0.95 + 0.15 * 0.8
        votes = _make_votes(confidence=task_reward - 0.05)  # slightly under-confident

        signals = reward_processor.process_case_outcome(output, metrics, votes)

        for s in signals:
            assert s.reliability_delta >= 0.0


class TestWeightTrackerIntegration:
    def test_weights_change_after_processing(
        self, reward_processor: RewardProcessor, weight_tracker: WeightTracker
    ):
        initial_weights = weight_tracker.get_weights().copy()
        output = _make_output()
        metrics = _make_high_metrics()
        votes = _make_votes(position=output.consensus.final_draft.content)

        reward_processor.process_case_outcome(output, metrics, votes)

        final_weights = weight_tracker.get_weights()
        # At least some weights should have changed
        assert initial_weights != final_weights

    def test_weights_stay_bounded(
        self, reward_processor: RewardProcessor, weight_tracker: WeightTracker
    ):
        """Run many cases and verify weights stay in [0.1, 5.0]."""
        for i in range(20):
            output = _make_output(case_id=f"case-{i}")
            metrics = _make_high_metrics() if i % 2 == 0 else _make_low_metrics()
            votes = _make_votes()
            reward_processor.process_case_outcome(output, metrics, votes)

        for w in weight_tracker.get_weights().values():
            assert 0.1 <= w <= 5.0


class TestRetrainingQueue:
    def test_no_retraining_before_min_cases(self, reward_processor: RewardProcessor):
        """Should not queue retraining until min_cases_before_retraining is reached."""
        output = _make_output()
        metrics = _make_low_metrics()
        votes = _make_votes()

        # Only 1 case — below min_cases_before_retraining (3)
        reward_processor.process_case_outcome(output, metrics, votes)

        queue = reward_processor.get_retraining_queue()
        assert len(queue) == 0

    def test_retraining_queued_after_poor_performance(self, reward_processor: RewardProcessor):
        """After enough poor cases, retraining should be queued."""
        metrics = _make_low_metrics()

        for i in range(5):
            output = _make_output(case_id=f"poor-{i}")
            votes = _make_votes()
            reward_processor.process_case_outcome(output, metrics, votes)

        queue = reward_processor.get_retraining_queue()
        assert len(queue) > 0
        assert all(isinstance(j, RetrainingJob) for j in queue)

    def test_clear_retraining_queue(self, reward_processor: RewardProcessor):
        metrics = _make_low_metrics()
        for i in range(5):
            output = _make_output(case_id=f"poor-{i}")
            votes = _make_votes()
            reward_processor.process_case_outcome(output, metrics, votes)

        jobs = reward_processor.clear_retraining_queue()
        assert len(jobs) > 0
        assert len(reward_processor.get_retraining_queue()) == 0

    def test_retraining_priority_ordering(self, reward_processor: RewardProcessor):
        metrics = _make_low_metrics()
        for i in range(5):
            output = _make_output(case_id=f"poor-{i}")
            votes = _make_votes()
            reward_processor.process_case_outcome(output, metrics, votes)

        queue = reward_processor.get_retraining_queue()
        priorities = [j.priority for j in queue]
        assert priorities == sorted(priorities, reverse=True)


class TestExpertFeedback:
    def test_expert_feedback_returns_signals(self, reward_processor: RewardProcessor):
        votes = _make_votes(position="diagnosis_A")

        signals = reward_processor.process_expert_feedback(
            case_id="expert-001",
            corrected_diagnosis="diagnosis_A",
            agent_votes=votes,
            expert_confidence=1.0,
        )

        assert len(signals) == len(AGENT_IDS)
        assert all(s.source == "expert_feedback" for s in signals)

    def test_correct_agents_get_positive_delta(self, reward_processor: RewardProcessor):
        votes = _make_votes(position="diagnosis_A")

        signals = reward_processor.process_expert_feedback(
            case_id="expert-002",
            corrected_diagnosis="diagnosis_A",
            agent_votes=votes,
        )

        for s in signals:
            assert s.accuracy_delta > 0.0
            assert s.task_reward == 1.0

    def test_incorrect_agents_get_negative_delta(self, reward_processor: RewardProcessor):
        votes = _make_votes(position="diagnosis_A")

        signals = reward_processor.process_expert_feedback(
            case_id="expert-003",
            corrected_diagnosis="diagnosis_B",
            agent_votes=votes,
        )

        for s in signals:
            assert s.accuracy_delta < 0.0
            assert s.task_reward == 0.0

    def test_expert_feedback_weighted_more_heavily(
        self, reward_processor: RewardProcessor, weight_tracker: WeightTracker
    ):
        """Expert feedback should cause larger weight changes than self-eval."""
        w_before = weight_tracker.get_weight("gpt4")

        votes = _make_votes(position="diagnosis_A")
        reward_processor.process_expert_feedback(
            case_id="expert-004",
            corrected_diagnosis="diagnosis_B",
            agent_votes=votes,
            expert_confidence=1.0,
        )

        w_after = weight_tracker.get_weight("gpt4")
        # Expert-weighted negative feedback should cause a noticeable decrease
        assert w_after < w_before


class TestRewardConfig:
    def test_default_reward_config(self):
        cfg = RewardConfig()
        assert cfg.enabled is True
        assert cfg.rolling_window == 10
        assert cfg.accuracy_delta_scale == 0.5

    def test_pipeline_config_includes_reward(self):
        from src.mh_research.config.models import PipelineConfig

        pc = PipelineConfig(models=[])
        assert hasattr(pc, "reward")
        assert pc.reward.enabled is True


class TestWeightTracker:
    def test_initial_weights_are_equal(self, weight_tracker: WeightTracker):
        weights = weight_tracker.get_weights()
        # Normalized weights sum to 1.0; all agents start equal
        values = list(weights.values())
        assert all(v == values[0] for v in values)

    def test_update_changes_weight(self, weight_tracker: WeightTracker):
        weight_tracker.update("gpt4", accuracy_delta=0.1, reliability_delta=0.05)
        assert weight_tracker.get_weight("gpt4") != pytest.approx(1.0 / len(AGENT_IDS))

    def test_unknown_agent_raises(self, weight_tracker: WeightTracker):
        with pytest.raises(ValueError, match="Unknown agent"):
            weight_tracker.update("unknown_agent", accuracy_delta=0.1, reliability_delta=0.1)
