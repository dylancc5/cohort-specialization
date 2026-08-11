"""Adversarial debate phase — agents challenge the emerging consensus."""

from __future__ import annotations

import asyncio
from typing import Any

from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus.token_accounting import response_tokens


class AdversarialPhase:
    """
    Adversarial phase: each agent actively challenges the majority position.
    Goal: surface weaknesses, alternative diagnoses, and missed evidence.
    This is the anti-groupthink mechanism — prevents premature convergence.
    """

    ADVERSARIAL_PROMPT_TEMPLATE = """You are playing devil's advocate against the emerging consensus.

Emerging majority position: {majority_position}

Your task is to CHALLENGE this position:
1. What alternative diagnoses should be considered?
2. What evidence in the case data CONTRADICTS or complicates the majority view?
3. What confounding factors has the majority underweighted?
4. What additional information would be needed to confirm the majority diagnosis?

You are NOT required to change your position — just rigorously test the majority view.
Be specific: cite test scores, DSM-5 criteria, and clinical guidelines."""

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
    ) -> tuple[list[AgentDraft], int]:
        """
        Identify the majority position, then ask all agents to challenge it.
        Returns (updated AgentDraft list, tokens consumed by this phase).
        """
        majority_position = self._identify_majority_position(drafts)

        async def _challenge(draft: AgentDraft) -> tuple[AgentDraft, int]:
            prompt = self.ADVERSARIAL_PROMPT_TEMPLATE.format(
                majority_position=majority_position,
            )
            from src.mh_research.config.types import ChatMessage
            messages = [ChatMessage(role="user", content=prompt)]
            client = agent_clients[draft.agent_id]
            response = await client.complete_with_retry(messages)
            return AgentDraft(
                agent_id=draft.agent_id,
                agent_role=draft.agent_role,
                round_number=round_number,
                content=response.content,
                reasoning_trace=draft.reasoning_trace + [f"[Round {round_number} adversarial] challenged majority: {majority_position[:80]}..."],
                citations=draft.citations,
                confidence=draft.confidence,
            ), response_tokens(response)

        results = await asyncio.gather(*[_challenge(d) for d in drafts])
        return [r[0] for r in results], sum(r[1] for r in results)

    def _identify_majority_position(self, drafts: list[AgentDraft]) -> str:
        """Return the modal position string from the current drafts."""
        if not drafts:
            return ""
        # Simple majority: use the most common content (by word overlap clustering)
        # For each draft, count how many others are "close" to it
        best_draft = drafts[0]
        best_support = 0
        for candidate in drafts:
            words_c = set(candidate.content.lower().split())
            support = sum(
                1 for other in drafts
                if other.agent_id != candidate.agent_id
                and len(words_c & set(other.content.lower().split())) / max(len(words_c | set(other.content.lower().split())), 1) >= 0.3
            )
            if support > best_support:
                best_support = support
                best_draft = candidate
        return best_draft.content
