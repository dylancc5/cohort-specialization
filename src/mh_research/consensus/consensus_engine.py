"""The main debate loop — core of the entire system."""

from __future__ import annotations

from typing import Any

from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    AuditEvent,
    ConsensusResult,
    DomainCase,
)
from src.mh_research.consensus.debate_round import DebateRound
from src.mh_research.consensus.position_utils import positions_agree
from src.mh_research.consensus.vote_collector import VoteCollector
from src.mh_research.consensus.weight_tracker import WeightTracker


class ConsensusEngine:
    """
    Orchestrates the full debate-consensus process.

    Loop:
    1. Receive initial drafts (from AgentCohort.parallel_draft)
    2. Run DebateRound (collaborative → adversarial → nudge)
    3. Collect votes and compute weighted agreement
    4. Check termination conditions:
       a. Agreement >= threshold AND stability check passes → output
       b. Round limit reached → force terminate → escalation
       c. Otherwise → next round
    5. Return ConsensusResult

    Stability detection:
    Track position_hash for each agent across rounds.
    If no agent changes hash for stability_window consecutive rounds,
    mark as stable regardless of agreement score.
    """

    def __init__(
        self,
        config: ConsensusConfig,
        weight_tracker: WeightTracker,
        debate_round: DebateRound,
        vote_collector: VoteCollector,
    ):
        self._config = config
        self._wt = weight_tracker
        self._debate_round = debate_round
        self._vote_collector = vote_collector

    async def run(
        self,
        initial_drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        audit_trail: Any | None = None,  # AuditTrail (optional, from quality module)
    ) -> ConsensusResult:
        """
        Full consensus loop. Returns ConsensusResult.
        Logs all events to audit_trail if provided.
        """
        drafts = initial_drafts
        round_history: list[dict] = []
        previous_agreement = 0.0
        stability_counter = 0
        votes: list[AgentVote] = []
        total_tokens = 0

        for round_num in range(1, self._config.max_rounds + 1):
            # Log round start
            if audit_trail:
                audit_trail.log(AuditEvent(
                    case_id=case.case_id,
                    event_type="round_start",
                    round_number=round_num,
                    payload={},
                ))

            # Run debate round
            drafts, round_summary = await self._debate_round.run(
                drafts, case, agent_clients, round_num, previous_agreement
            )

            # Collect votes
            votes, agreement_score = await self._vote_collector.collect_votes(
                drafts, case, agent_clients
            )

            # Estimate token usage for this round.
            # TODO: Replace with real tracking by summing response.usage["prompt_tokens"] +
            # response.usage["completion_tokens"] from LLMResponse objects once debate_round
            # and vote_collector surface them. Until then, use a conservative per-call estimate.
            _TOKENS_PER_CALL_ESTIMATE = 2000
            round_calls = (
                len(drafts) * (self._config.collaborative_turns + self._config.adversarial_turns)
                + len(drafts)  # vote collection
            )
            total_tokens += round_calls * _TOKENS_PER_CALL_ESTIMATE

            # Token budget check
            if self._config.max_total_tokens > 0 and total_tokens >= self._config.max_total_tokens:
                best_draft = self._select_best_draft(drafts, votes)
                if audit_trail:
                    audit_trail.log(AuditEvent(
                        case_id=case.case_id,
                        event_type="token_budget_exhausted",
                        round_number=round_num,
                        payload={"tokens_used": total_tokens, "budget": self._config.max_total_tokens},
                    ))
                return ConsensusResult(
                    reached=False,
                    agreement_score=agreement_score,
                    rounds_taken=round_num,
                    final_draft=best_draft,
                    all_votes=votes,
                    requires_escalation=True,
                    stability_score=min(1.0, stability_counter / self._config.stability_window),
                    tokens_used=total_tokens,
                )

            # Check stability
            if self._check_stability(drafts, round_history):
                stability_counter += 1
            else:
                stability_counter = 0

            round_history.append({
                "round": round_num,
                "agreement": agreement_score,
                "drafts": [d.model_dump() for d in drafts],
                "votes": [v.model_dump() for v in votes],
                "summary": round_summary,
            })

            # Log round end
            if audit_trail:
                audit_trail.log(AuditEvent(
                    case_id=case.case_id,
                    event_type="round_end",
                    round_number=round_num,
                    payload={"agreement": agreement_score, "stability_counter": stability_counter},
                ))

            # Termination check
            consensus_reached = (
                agreement_score >= self._config.threshold and
                stability_counter >= self._config.stability_window
            )

            if consensus_reached:
                best_draft = self._select_best_draft(drafts, votes)
                return ConsensusResult(
                    reached=True,
                    agreement_score=agreement_score,
                    rounds_taken=round_num,
                    final_draft=best_draft,
                    all_votes=votes,
                    requires_escalation=False,
                    stability_score=min(1.0, stability_counter / self._config.stability_window),
                    tokens_used=total_tokens,
                )

            previous_agreement = agreement_score

        # Max rounds reached without consensus
        best_draft = self._select_best_draft(drafts, votes)
        return ConsensusResult(
            reached=False,
            agreement_score=previous_agreement,
            rounds_taken=self._config.max_rounds,
            final_draft=best_draft,
            all_votes=votes,
            requires_escalation=True,
            stability_score=min(1.0, stability_counter / self._config.stability_window),
            tokens_used=total_tokens,
        )

    def _check_stability(
        self,
        current_drafts: list[AgentDraft],
        history: list[dict],
    ) -> bool:
        """
        Return True if no agent meaningfully changed position since last round.
        Uses position_hash comparison.
        """
        if not history:
            return False
        last_hashes = {d["agent_id"]: d["position_hash"]
                       for d in history[-1]["drafts"]}
        current_hashes = {d.agent_id: d.position_hash for d in current_drafts}
        changes = sum(1 for a in last_hashes
                      if last_hashes[a] != current_hashes.get(a, ""))
        return changes == 0

    def _select_best_draft(
        self,
        drafts: list[AgentDraft],
        votes: list[AgentVote],
    ) -> AgentDraft:
        """Select the draft with the highest weighted vote support."""
        if not drafts:
            raise ValueError("No drafts to select from")
        if not votes:
            return drafts[0]

        weights = self._wt.get_weights()

        # For each draft, sum the vote weights of agents whose position agrees with it.
        # threshold=0.3: intentionally permissive — rewards any agent whose vote loosely
        # matches the draft content. This differs from the 0.60 used in VoteCollector
        # for detecting strict consensus agreement.
        best_draft = drafts[0]
        best_score = -1.0

        for draft in drafts:
            score = sum(
                weights.get(v.agent_id, 0.0)
                for v in votes
                if positions_agree(draft.content, v.position, threshold=0.3)
            )
            if score > best_score:
                best_score = score
                best_draft = draft

        return best_draft
