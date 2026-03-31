"""Per-agent reliability and accuracy tracking via exponential moving average."""

from __future__ import annotations


class WeightTracker:
    """
    Tracks per-agent reliability and accuracy scores using exponential moving average.
    Used to weight agent votes in the consensus calculation.

    Initial scores: all agents start equal (1.0).
    Updates: after each evaluated case, call update() with delta values.
    Weight normalization: get_weights() always returns values summing to 1.0.
    """

    def __init__(self, agent_ids: list[str], decay: float = 0.95):
        """
        Args:
            agent_ids: list of agent name strings (e.g. ["gpt4", "claude", ...])
            decay: EMA decay factor (0–1). Higher = slower adaptation.
        """
        self._decay = decay
        self._reliability: dict[str, float] = {a: 1.0 for a in agent_ids}
        self._accuracy: dict[str, float] = {a: 1.0 for a in agent_ids}
        self._update_count: dict[str, int] = {a: 0 for a in agent_ids}

    def update(self, agent_id: str, accuracy_delta: float, reliability_delta: float = 0.0) -> None:
        """Update an agent's scores via EMA.

        accuracy_delta: -1 to +1 (positive = agent was correct)
        reliability_delta: -1 to +1 (positive = agent gave valid/coherent output)

        Callers that mutate WeightTracker:
          - RewardProcessor.process_case_outcome() — called post-evaluation with
            ground-truth outcome data; updates both accuracy and reliability.
          - RewardProcessor.process_expert_feedback() — called when human expert
            feedback is provided; adjusts weights based on clinician/analyst review.

        Note: WeightTracker is READ-ONLY during consensus/debate. All mutations happen
        in the reward/evaluation phase (quality/reward_processor.py) and take effect on
        the NEXT pipeline run. Weights read during voting reflect prior evaluation runs.
        """
        if agent_id not in self._reliability:
            raise ValueError(f"Unknown agent: {agent_id}")
        self._accuracy[agent_id] = (
            self._decay * self._accuracy[agent_id] +
            (1 - self._decay) * max(0.1, self._accuracy[agent_id] + accuracy_delta)
        )
        self._reliability[agent_id] = (
            self._decay * self._reliability[agent_id] +
            (1 - self._decay) * max(0.1, self._reliability[agent_id] + reliability_delta)
        )
        self._update_count[agent_id] += 1

    def get_weight(self, agent_id: str) -> float:
        """Return the normalized weight for a single agent."""
        weights = self.get_weights()
        return weights.get(agent_id, 1.0 / len(self._reliability) if self._reliability else 1.0)

    def get_weights(self) -> dict[str, float]:
        """
        Return normalized weights for all agents (sum = 1.0).
        Combined weight = reliability * accuracy, then normalized.
        """
        raw = {
            a: self._reliability[a] * self._accuracy[a]
            for a in self._reliability
        }
        total = sum(raw.values())
        if total == 0:
            n = len(raw)
            return {a: 1.0 / n for a in raw}
        return {a: v / total for a, v in raw.items()}

    def get_agent_stats(self, agent_id: str) -> dict:
        """Return reliability, accuracy, update_count for an agent."""
        if agent_id not in self._reliability:
            raise ValueError(f"Unknown agent: {agent_id}")
        return {
            "reliability": self._reliability[agent_id],
            "accuracy": self._accuracy[agent_id],
            "update_count": self._update_count[agent_id],
        }

    def reset(self) -> None:
        """Reset all scores to 1.0. Used between training runs."""
        for a in self._reliability:
            self._reliability[a] = 1.0
            self._accuracy[a] = 1.0
            self._update_count[a] = 0

    def to_dict(self) -> dict:
        """Serialize state for checkpointing."""
        return {
            "decay": self._decay,
            "reliability": dict(self._reliability),
            "accuracy": dict(self._accuracy),
            "update_count": dict(self._update_count),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WeightTracker":
        """Restore from serialized state."""
        agent_ids = list(data["reliability"].keys())
        instance = cls(agent_ids, decay=data["decay"])
        instance._reliability = dict(data["reliability"])
        instance._accuracy = dict(data["accuracy"])
        instance._update_count = dict(data["update_count"])
        return instance
