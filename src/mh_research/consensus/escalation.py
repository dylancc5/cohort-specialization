"""Package cases for human review when consensus cannot be reached."""

from __future__ import annotations

from src.mh_research.config.types import (
    AgentVote,
    ConsensusResult,
    DomainCase,
    HumanReviewPackage,
)


class EscalationHandler:
    """
    Format human review packages for cases that couldn't reach consensus.
    """

    def package(
        self,
        case: DomainCase,
        consensus_result: ConsensusResult,
        round_history: list[dict],
        domain_escalation_guidance: str = "",
    ) -> HumanReviewPackage:
        """
        Build a HumanReviewPackage from the failed consensus.
        Summarizes: key disagreement points, per-agent final positions,
        recommended next steps.
        """
        disagreement_summary = self._summarize_disagreement(consensus_result.all_votes)
        per_agent_positions = {
            v.agent_id: v.position for v in consensus_result.all_votes
        }
        recommended_actions = self._generate_recommendations(case, consensus_result)
        if domain_escalation_guidance:
            recommended_actions.append(f"Domain guidance: {domain_escalation_guidance}")
        return HumanReviewPackage(
            case_id=case.case_id,
            domain=case.domain,
            original_case=case,
            all_rounds=round_history,
            final_votes=consensus_result.all_votes,
            disagreement_summary=disagreement_summary,
            per_agent_final_positions=per_agent_positions,
            recommended_actions=recommended_actions,
            escalation_reason=(
                f"No consensus after {consensus_result.rounds_taken} rounds "
                f"(final agreement: {consensus_result.agreement_score:.1%})"
            ),
        )

    def _summarize_disagreement(self, votes: list[AgentVote]) -> str:
        """Identify and summarize the key point(s) of disagreement from vote data."""
        if not votes:
            return "No votes recorded."

        # Find the most common position and positions that differ from it
        position_groups: list[list[AgentVote]] = []
        for vote in votes:
            placed = False
            for group in position_groups:
                # Simple word overlap check
                words_a = set(vote.position.lower().split())
                words_b = set(group[0].position.lower().split())
                union = len(words_a | words_b)
                intersection = len(words_a & words_b)
                if union > 0 and intersection / union >= 0.4:
                    group.append(vote)
                    placed = True
                    break
            if not placed:
                position_groups.append([vote])

        # Sort by size (largest group = majority)
        position_groups.sort(key=len, reverse=True)

        lines = []
        if len(position_groups) == 1:
            lines.append(
                f"All {len(votes)} agents share broadly similar positions but "
                "failed to reach the required confidence threshold."
            )
            if votes[0].dissenting_arguments:
                lines.append(f"Shared concerns: {'; '.join(votes[0].dissenting_arguments[:2])}")
        else:
            majority = position_groups[0]
            minority_groups = position_groups[1:]
            lines.append(
                f"Majority position ({len(majority)}/{len(votes)} agents): "
                f"{majority[0].position[:200]}"
            )
            for i, minority in enumerate(minority_groups, 1):
                agents = ", ".join(v.agent_id for v in minority)
                lines.append(
                    f"Dissenting position {i} ({agents}): {minority[0].position[:200]}"
                )

        # Collect all dissenting arguments across votes
        all_dissenting = []
        for v in votes:
            all_dissenting.extend(v.dissenting_arguments)
        if all_dissenting:
            lines.append(f"Key concerns raised: {'; '.join(all_dissenting[:3])}")

        return "\n".join(lines)

    def _generate_recommendations(self, case: DomainCase, result: ConsensusResult) -> list[str]:
        """Generate 3-5 actionable recommendations for the human reviewer."""
        recommendations = []

        # Always recommend reviewing the full debate history
        recommendations.append(
            f"Review the full {result.rounds_taken}-round debate history to identify the core sticking point."
        )

        # Recommend additional assessment if confidence is low
        avg_confidence = (
            sum(v.confidence for v in result.all_votes) / len(result.all_votes)
            if result.all_votes else 0.0
        )
        if avg_confidence < 0.7:
            recommendations.append(
                f"Consider ordering additional assessments — average agent confidence was only {avg_confidence:.0%}."
            )

        # Agreement-based recommendation
        if result.agreement_score < 0.5:
            recommendations.append(
                "Significant disagreement exists. A multidisciplinary team review is strongly advised."
            )
        else:
            recommendations.append(
                f"Partial agreement ({result.agreement_score:.0%}) was reached. "
                "A second expert opinion may resolve the remaining uncertainty."
            )

        # Recommend checking dissenting arguments
        dissenting = []
        for v in result.all_votes:
            dissenting.extend(v.dissenting_arguments)
        if dissenting:
            recommendations.append(
                f"Pay particular attention to these dissenting concerns: {'; '.join(dissenting[:2])}"
            )

        # Stability-based recommendation
        if result.stability_score >= 1.0:
            recommendations.append(
                "Agents reached a stable (non-changing) impasse. "
                "Additional case data or domain expert input is needed to break the deadlock."
            )

        return recommendations[:5]
