"""Compute final output confidence from multiple debate signals."""

from __future__ import annotations

from src.mh_research.config.types import ConsensusResult


class ConfidenceScorer:
    """
    Compute final output confidence from four signals:
    1. Weighted vote distribution (higher agreement = higher confidence)
    2. Stability score from ConsensusResult (stable debate = higher confidence)
    3. Agent self-reported confidence (mean of individual confidence values)
    4. Convergence rate (reaching consensus early = higher confidence)
    """

    WEIGHTS = {
        "agreement": 0.40,
        "stability": 0.25,
        "agent_self_report": 0.20,
        "convergence_rate": 0.15,
    }

    def __init__(self) -> None:
        assert abs(sum(self.WEIGHTS.values()) - 1.0) < 1e-6, (
            f"ConfidenceScorer.WEIGHTS must sum to 1.0, got {sum(self.WEIGHTS.values())}"
        )

    def score(
        self,
        consensus_result: ConsensusResult,
        max_rounds: int = 5,
    ) -> float:
        """
        Compute final confidence score (0–1).

        convergence_rate = 1 - (rounds_taken - 1) / max_rounds
        (reaching consensus in round 1 = 1.0, round 5 = lower)
        """
        agreement = consensus_result.agreement_score
        stability = consensus_result.stability_score
        agent_self = (
            sum(v.confidence for v in consensus_result.all_votes) /
            len(consensus_result.all_votes)
            if consensus_result.all_votes else 0.5
        )
        convergence = 1.0 - (consensus_result.rounds_taken - 1) / max(1, max_rounds)

        return (
            self.WEIGHTS["agreement"] * agreement +
            self.WEIGHTS["stability"] * stability +
            self.WEIGHTS["agent_self_report"] * agent_self +
            self.WEIGHTS["convergence_rate"] * convergence
        )

    def requires_human_review(self, confidence: float, threshold: float = 0.65) -> bool:
        """Return True if confidence is too low for unsupervised output."""
        return confidence < threshold
