"""Collect and aggregate weighted votes from agents."""

from __future__ import annotations

import json
from typing import Any

from src.mh_research.config.types import AgentDraft, AgentVote, DomainCase
from src.mh_research.consensus.weight_tracker import WeightTracker

_VOTE_PROMPT_TEMPLATE = """You are casting a diagnostic vote on the current consensus position.

Your current draft analysis:
{own_draft}

Your colleagues' current positions:
{other_drafts}

Please vote on the emerging consensus by providing:
1. Your position (concise diagnostic statement)
2. Your confidence (0.0 to 1.0)
3. Supporting arguments (list the key evidence points that support this diagnosis)
4. Dissenting arguments (list any concerns or alternative considerations)

Respond in JSON format:
{{
  "position": "<your diagnostic position>",
  "confidence": <float 0.0-1.0>,
  "supporting_arguments": ["<arg1>", "<arg2>", ...],
  "dissenting_arguments": ["<concern1>", ...]
}}"""


class VoteCollector:
    """
    Prompt each agent to cast a structured vote on the current draft consensus.
    Aggregate votes using weights from WeightTracker.
    """

    def __init__(self, weight_tracker: WeightTracker):
        self._wt = weight_tracker

    async def collect_votes(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],  # {agent_id: BaseLLMClient}
    ) -> tuple[list[AgentVote], float]:
        """
        Ask each agent to vote on the current draft positions.
        Returns (votes, weighted_agreement_score).
        """
        import asyncio

        weights = self._wt.get_weights()

        async def _get_vote(draft: AgentDraft) -> AgentVote:
            other_drafts = "\n\n".join(
                f"[{d.agent_id} — {d.agent_role}]:\n{d.content}"
                for d in drafts
                if d.agent_id != draft.agent_id
            )
            prompt = _VOTE_PROMPT_TEMPLATE.format(
                own_draft=draft.content,
                other_drafts=other_drafts,
            )
            from src.mh_research.config.types import ChatMessage
            messages = [ChatMessage(role="user", content=prompt)]
            client = agent_clients[draft.agent_id]
            response = await client.complete(messages)
            return self._parse_vote(draft.agent_id, response.content, weights.get(draft.agent_id, 1.0))

        votes = await asyncio.gather(*[_get_vote(d) for d in drafts])
        votes = list(votes)
        agreement_score = self.compute_agreement(votes)
        return votes, agreement_score

    def compute_agreement(self, votes: list[AgentVote]) -> float:
        """
        Compute weighted agreement score.
        Method: find the modal position (most common), sum weights of agents
        agreeing with it. Return that sum (0–1).
        """
        if not votes:
            return 0.0

        weights = self._wt.get_weights()

        # Group votes by position similarity (60% overlap = "same position")
        groups: list[list[AgentVote]] = []
        for vote in votes:
            placed = False
            for group in groups:
                if self._positions_agree(vote.position, group[0].position):
                    group.append(vote)
                    placed = True
                    break
            if not placed:
                groups.append([vote])

        # Sum weights for each group, return largest
        best_score = 0.0
        for group in groups:
            score = sum(weights.get(v.agent_id, 0.0) for v in group)
            if score > best_score:
                best_score = score

        return min(1.0, best_score)

    def _positions_agree(self, pos_a: str, pos_b: str, threshold: float = 0.60) -> bool:
        """Return True if two position strings share enough overlap to be considered agreement."""
        words_a = set(pos_a.lower().split())
        words_b = set(pos_b.lower().split())
        if not words_a or not words_b:
            return False
        intersection = len(words_a & words_b)
        union = len(words_a | words_b)
        jaccard = intersection / union if union > 0 else 0.0
        return jaccard >= threshold

    def _parse_vote(self, agent_id: str, response_text: str, weight: float) -> AgentVote:
        """Parse an LLM response into an AgentVote. Falls back gracefully on parse error."""
        try:
            # Try to extract JSON from the response
            text = response_text.strip()
            start = text.find("{")
            end = text.rfind("}") + 1
            if start >= 0 and end > start:
                data = json.loads(text[start:end])
                return AgentVote(
                    agent_id=agent_id,
                    vote_weight=weight,
                    position=str(data.get("position", response_text[:200])),
                    confidence=float(data.get("confidence", 0.5)),
                    supporting_arguments=list(data.get("supporting_arguments", [])),
                    dissenting_arguments=list(data.get("dissenting_arguments", [])),
                )
        except (json.JSONDecodeError, KeyError, ValueError):
            pass
        # Fallback: treat full response as position
        return AgentVote(
            agent_id=agent_id,
            vote_weight=weight,
            position=response_text[:500],
            confidence=0.5,
            supporting_arguments=[],
            dissenting_arguments=[],
        )
