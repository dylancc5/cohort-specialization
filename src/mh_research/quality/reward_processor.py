"""RewardProcessor: translates task-level evaluation outcomes into agent
weight updates (WeightTracker) and retraining signals (RetrainingQueue).

Design principle (from Notion spec Source 4):
  - Task-level rewards > intermediate module-level rewards
  - Only use intermediate rewards for specific failure modes
    (verbosity, malformed output, excessive decomposition)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import structlog

from src.mh_research.config.types import AgentVote, AuditEvent, PipelineOutput
from src.mh_research.consensus.weight_tracker import WeightTracker
from src.mh_research.evaluation.metrics import MetricsResult

logger = structlog.get_logger(__name__)


@dataclass
class RewardSignal:
    """The reward signal computed for a single case outcome."""

    case_id: str
    agent_id: str
    accuracy_delta: float  # [-1.0, +1.0] — did this agent's vote align with outcome?
    reliability_delta: float  # [-1.0, +1.0] — was confidence well-calibrated?
    task_reward: float  # [0.0, 1.0] — overall task success score
    source: str  # "evaluation", "expert_feedback", "consensus"


@dataclass
class RetrainingJob:
    """A queued request to retrain an agent due to consistently poor performance."""

    agent_id: str
    phase: int  # Which training phase to re-run (3=reasoning, 4=calibration)
    reason: str
    priority: float  # Higher = more urgent


class RewardProcessor:
    """Translates evaluation metrics into weight updates and retraining signals."""

    def __init__(
        self,
        weight_tracker: WeightTracker,
        reward_config: Any,  # RewardConfig from config/models.py
        audit_trail: Any | None = None,
    ) -> None:
        self._wt = weight_tracker
        self._cfg = reward_config
        self._audit = audit_trail
        self._retraining_queue: list[RetrainingJob] = []
        self._agent_history: dict[str, list[float]] = {}
        self._log = logger

    def process_case_outcome(
        self,
        output: PipelineOutput,
        metrics: MetricsResult,
        votes: list[AgentVote],
    ) -> list[RewardSignal]:
        """Main entry point. Called after every completed case.

        1. Compute per-agent reward signals from metrics + votes
        2. Update WeightTracker with accuracy/reliability deltas
        3. Update rolling reward history
        4. Check if any agent crosses retraining threshold
        5. Log to audit trail
        Returns list of RewardSignals (one per agent).
        """
        task_reward = self._compute_task_reward(metrics)
        winning_position = output.consensus.final_draft.content
        signals: list[RewardSignal] = []

        for vote in votes:
            accuracy_delta = self._compute_agent_accuracy_delta(
                agent_id=vote.agent_id,
                vote=vote,
                metrics=metrics,
                task_reward=task_reward,
                winning_position=winning_position,
                all_votes=votes,
            )
            reliability_delta = self._compute_reliability_delta(vote, task_reward)

            signal = RewardSignal(
                case_id=output.case_id,
                agent_id=vote.agent_id,
                accuracy_delta=accuracy_delta,
                reliability_delta=reliability_delta,
                task_reward=task_reward,
                source="evaluation",
            )
            signals.append(signal)

            # Update weight tracker
            self._wt.update(vote.agent_id, accuracy_delta, reliability_delta)

            # Update rolling history
            self._agent_history.setdefault(vote.agent_id, []).append(task_reward)

            # Check retraining threshold
            should_retrain, phase, reason = self._should_queue_retraining(vote.agent_id)
            if should_retrain:
                job = RetrainingJob(
                    agent_id=vote.agent_id,
                    phase=phase,
                    reason=reason,
                    priority=1.0 - (sum(self._agent_history[vote.agent_id][-self._cfg.rolling_window:])
                                    / len(self._agent_history[vote.agent_id][-self._cfg.rolling_window:])),
                )
                self._retraining_queue.append(job)
                self._log.info(
                    "retraining_queued",
                    agent_id=vote.agent_id,
                    phase=phase,
                    reason=reason,
                )

        # Log to audit trail
        if self._audit:
            self._audit.log(AuditEvent(
                case_id=output.case_id,
                event_type="reward_signals_computed",
                payload={
                    "task_reward": task_reward,
                    "signal_count": len(signals),
                    "weights_after": self._wt.get_weights(),
                },
            ))

        self._log.info(
            "case_outcome_processed",
            case_id=output.case_id,
            task_reward=round(task_reward, 3),
            signals=len(signals),
        )
        return signals

    def process_expert_feedback(
        self,
        case_id: str,
        corrected_diagnosis: str,
        agent_votes: list[AgentVote],
        expert_confidence: float = 1.0,
    ) -> list[RewardSignal]:
        """Process expert validation of an escalated case.

        Expert feedback is a high-quality reward signal — weight it more heavily
        than self-evaluation. Uses expert_confidence as a signal quality multiplier.
        """
        signals: list[RewardSignal] = []
        weight_multiplier = self._cfg.expert_feedback_weight * expert_confidence

        for vote in agent_votes:
            # Did this agent's position match the expert's corrected diagnosis?
            position_correct = (
                corrected_diagnosis.lower() in vote.position.lower()
                or vote.position.lower() in corrected_diagnosis.lower()
            )

            if position_correct:
                accuracy_delta = self._cfg.accuracy_delta_scale * weight_multiplier
            else:
                accuracy_delta = -self._cfg.accuracy_delta_scale * weight_multiplier

            # Clamp to valid range
            accuracy_delta = max(-1.0, min(1.0, accuracy_delta))

            # Expert feedback gives perfect calibration signal
            actual_accuracy = 1.0 if position_correct else 0.0
            reliability_delta = self._compute_reliability_delta(vote, actual_accuracy)
            reliability_delta *= weight_multiplier
            reliability_delta = max(-1.0, min(1.0, reliability_delta))

            task_reward = 1.0 if position_correct else 0.0

            signal = RewardSignal(
                case_id=case_id,
                agent_id=vote.agent_id,
                accuracy_delta=accuracy_delta,
                reliability_delta=reliability_delta,
                task_reward=task_reward,
                source="expert_feedback",
            )
            signals.append(signal)

            # Update weight tracker
            self._wt.update(vote.agent_id, accuracy_delta, reliability_delta)

            # Expert signal counts extra in rolling history (append multiple times)
            history_entries = max(1, int(weight_multiplier))
            self._agent_history.setdefault(vote.agent_id, []).extend(
                [task_reward] * history_entries
            )

            # Check retraining
            should_retrain, phase, reason = self._should_queue_retraining(vote.agent_id)
            if should_retrain:
                recent = self._agent_history[vote.agent_id][-self._cfg.rolling_window:]
                job = RetrainingJob(
                    agent_id=vote.agent_id,
                    phase=phase,
                    reason=f"expert_feedback: {reason}",
                    priority=1.0 - (sum(recent) / len(recent)),
                )
                self._retraining_queue.append(job)

        if self._audit:
            self._audit.log(AuditEvent(
                case_id=case_id,
                event_type="expert_feedback_processed",
                payload={
                    "corrected_diagnosis": corrected_diagnosis,
                    "expert_confidence": expert_confidence,
                    "signal_count": len(signals),
                },
            ))

        self._log.info(
            "expert_feedback_processed",
            case_id=case_id,
            signals=len(signals),
            weight_multiplier=round(weight_multiplier, 2),
        )
        return signals

    def get_retraining_queue(self) -> list[RetrainingJob]:
        """Returns pending retraining jobs, sorted by priority (highest first)."""
        return sorted(self._retraining_queue, key=lambda j: -j.priority)

    def clear_retraining_queue(self) -> list[RetrainingJob]:
        """Returns and clears the queue (call after jobs are dispatched)."""
        jobs = self.get_retraining_queue()
        self._retraining_queue.clear()
        return jobs

    def get_agent_history(self, agent_id: str) -> list[float]:
        """Return rolling reward history for an agent."""
        return list(self._agent_history.get(agent_id, []))

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_task_reward(self, metrics: MetricsResult) -> float:
        """Compute overall task success score as weighted average of metrics."""
        return (
            0.35 * metrics.diagnostic_accuracy
            + 0.25 * metrics.report_completeness
            + 0.25 * metrics.hallucination_rate
            + 0.15 * metrics.consensus_stability
        )

    def _compute_agent_accuracy_delta(
        self,
        agent_id: str,
        vote: AgentVote,
        metrics: MetricsResult,
        task_reward: float,
        winning_position: str,
        all_votes: list[AgentVote],
    ) -> float:
        """Compute accuracy delta for a single agent.

        Logic:
        - If task_reward > 0.7 AND agent voted for the winning position:
          → positive delta (+scale * task_reward)
        - If task_reward < 0.3 AND agent was the only dissenter:
          → positive delta (agent was right to dissent)
        - If agent confidence >> actual accuracy:
          → negative delta (over-confident)
        - Otherwise: 0.0
        """
        scale = self._cfg.accuracy_delta_scale
        voted_for_winner = vote.position == winning_position

        if task_reward > 0.7 and voted_for_winner:
            return scale * task_reward

        if task_reward < 0.3:
            # Check if this agent was a dissenter (voted differently from majority)
            majority_position = self._get_majority_position(all_votes)
            if vote.position != majority_position:
                # Dissenter in a bad-outcome case — they were right to dissent
                return scale * 0.5

        # Penalize overconfidence
        miscalibration = vote.confidence - task_reward
        if miscalibration > 0.3:
            return -scale * min(1.0, miscalibration)

        return 0.0

    def _compute_reliability_delta(
        self,
        agent_vote: AgentVote,
        actual_accuracy: float,
    ) -> float:
        """Calibration check: how well did agent confidence predict actual accuracy?

        delta = -(agent_confidence - actual_accuracy)
        Clipped to [-0.2, +0.2] to prevent large single-case swings.
        """
        raw = -(agent_vote.confidence - actual_accuracy)
        return max(-0.2, min(0.2, raw))

    def _should_queue_retraining(self, agent_id: str) -> tuple[bool, int, str]:
        """Check rolling reward history for this agent.

        If average reward over last N cases < threshold → queue phase retraining.
        Returns (should_retrain, phase, reason).
        """
        history = self._agent_history.get(agent_id, [])
        if len(history) < self._cfg.min_cases_before_retraining:
            return False, 0, ""

        recent = history[-self._cfg.rolling_window:]
        avg = sum(recent) / len(recent)

        if avg < self._cfg.retraining_threshold:
            # Poor calibration (avg > 0.3) → phase 4; poor reasoning → phase 3
            phase = 4 if avg > 0.3 else 3
            return True, phase, f"avg_reward={avg:.2f} < threshold={self._cfg.retraining_threshold}"

        return False, 0, ""

    def _get_majority_position(self, votes: list[AgentVote]) -> str:
        """Return the most common position among votes."""
        position_counts: dict[str, float] = {}
        for v in votes:
            position_counts[v.position] = position_counts.get(v.position, 0) + v.vote_weight
        if not position_counts:
            return ""
        return max(position_counts, key=position_counts.get)  # type: ignore[arg-type]
