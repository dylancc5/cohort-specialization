"""Collaborative debate phase — agents build shared understanding."""

from __future__ import annotations

import asyncio
from typing import Any

from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus.token_accounting import response_tokens


class CollaborativePhase:
    """
    Collaborative phase: each agent shares supporting evidence and
    acknowledges valid points from other agents' drafts.
    Goal: surface areas of agreement and shared evidence.
    Anti-groupthink safeguard: agents must cite specific evidence, not just agree.
    """

    COLLABORATIVE_PROMPT_TEMPLATE = """You are reviewing the diagnostic analyses from your colleagues.

Your current position: {own_draft}

Your colleagues' positions:
{other_drafts}

In this collaborative phase:
1. Identify 2-3 pieces of evidence from the case data that SUPPORT the emerging consensus
2. Acknowledge any valid points raised by colleagues that strengthen the diagnosis
3. Note any evidence you find particularly compelling
4. DO NOT simply agree — cite specific test scores and clinical findings

Provide a refined position incorporating this shared evidence. Be specific."""

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
    ) -> tuple[list[AgentDraft], int]:
        """
        Run collaborative phase. All agents respond in parallel.
        Returns (updated AgentDraft list, tokens consumed by this phase).
        """
        async def _collaborate(draft: AgentDraft) -> tuple[AgentDraft, int]:
            other_drafts = "\n\n".join(
                f"[{d.agent_id} — {d.agent_role}]:\n{d.content}"
                for d in drafts
                if d.agent_id != draft.agent_id
            )
            prompt = self.COLLABORATIVE_PROMPT_TEMPLATE.format(
                own_draft=draft.content,
                other_drafts=other_drafts,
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
                reasoning_trace=draft.reasoning_trace + [f"[Round {round_number} collaborative] {prompt[:100]}..."],
                citations=draft.citations,
                confidence=draft.confidence,
            ), response_tokens(response)

        results = await asyncio.gather(*[_collaborate(d) for d in drafts])
        return [r[0] for r in results], sum(r[1] for r in results)
