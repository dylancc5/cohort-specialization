"""One complete debate round: collaborative → adversarial → controller nudge."""

from __future__ import annotations

from typing import Any

from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus.adversarial_phase import AdversarialPhase
from src.mh_research.consensus.collaborative_phase import CollaborativePhase

_NUDGE_PROMPT_TEMPLATE = """You are the debate controller. The agents have not reached consensus after the previous round.

Previous agreement score: {previous_agreement:.1%}

Current agent positions:
{positions}

Identify the core sticking point preventing consensus and generate a targeted prompt that:
1. Names the specific clinical/diagnostic disagreement
2. Points to the exact evidence agents should re-examine
3. Asks agents to address this disagreement directly in their next response

Be concise and specific."""


class DebateRound:
    """
    One full debate round:
    1. Collaborative phase (agents share evidence)
    2. Adversarial phase (agents challenge majority)
    3. Controller nudge (if debate is stalled)
    4. Return refined draft positions
    """

    def __init__(
        self,
        collaborative: CollaborativePhase,
        adversarial: AdversarialPhase,
        controller_client: Any,  # BaseLLMClient used for nudge prompts
    ):
        self._collaborative = collaborative
        self._adversarial = adversarial
        self._controller_client = controller_client

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
        previous_agreement: float = 0.0,
    ) -> tuple[list[AgentDraft], str]:
        """
        Run one complete debate round.
        Returns (updated_drafts, round_summary_text).

        Controller nudge: if agreement didn't improve from previous_agreement,
        the controller sends a targeted prompt identifying the key disagreement
        and asking agents to address it directly.
        """
        # Collaborative phase
        drafts = await self._collaborative.run(drafts, case, agent_clients, round_number)

        # Adversarial phase
        drafts = await self._adversarial.run(drafts, case, agent_clients, round_number)

        # Controller nudge if stalled (previous_agreement > 0 means we've had at least one round)
        nudge_text = ""
        if previous_agreement > 0.0:
            nudge_text = await self._controller_nudge(drafts, case, previous_agreement)

        summary_parts = [
            f"Round {round_number}: collaborative + adversarial phases complete.",
        ]
        if nudge_text:
            summary_parts.append(f"Controller nudge issued: {nudge_text[:200]}")
        round_summary = " ".join(summary_parts)

        return drafts, round_summary

    async def _controller_nudge(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        previous_agreement: float,
    ) -> str:
        """
        Generate a nudge prompt identifying the core sticking point.
        Returns the nudge text (broadcasted to all agents as context).
        """
        positions = "\n\n".join(
            f"[{d.agent_id}]: {d.content[:300]}" for d in drafts
        )
        prompt = _NUDGE_PROMPT_TEMPLATE.format(
            previous_agreement=previous_agreement,
            positions=positions,
        )
        from src.mh_research.config.types import ChatMessage
        messages = [ChatMessage(role="user", content=prompt)]
        response = await self._controller_client.complete(messages)
        return response.content
