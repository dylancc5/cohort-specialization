"""One complete debate round: collaborative → adversarial → controller nudge."""

from __future__ import annotations

from typing import Any

from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus.adversarial_phase import AdversarialPhase
from src.mh_research.consensus.collaborative_phase import CollaborativePhase
from src.mh_research.consensus.token_accounting import response_tokens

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
    1. Collaborative phase (agents share evidence) — looped collaborative_turns times
    2. Adversarial phase (agents challenge majority) — looped adversarial_turns times
    3. Controller nudge (if debate is stalled and skip_nudge is False)
    4. Return refined draft positions
    """

    def __init__(
        self,
        collaborative: CollaborativePhase,
        adversarial: AdversarialPhase,
        controller_client: Any,  # BaseLLMClient used for nudge prompts
        config: ConsensusConfig,
    ):
        self._collaborative = collaborative
        self._adversarial = adversarial
        self._controller_client = controller_client
        self._config = config

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
        previous_agreement: float = 0.0,
    ) -> tuple[list[AgentDraft], str, int]:
        """
        Run one complete debate round.
        Returns (updated_drafts, round_summary_text, tokens_used).

        Debate tokens dominate a run -- agents x turns calls per round against one vote
        call per agent -- and were previously not counted at all.
        """
        tokens = 0

        # Collaborative phase — loop N times
        for _ in range(self._config.collaborative_turns):
            drafts, phase_tokens = await self._collaborative.run(
                drafts, case, agent_clients, round_number
            )
            tokens += phase_tokens

        # Adversarial phase — loop N times
        for _ in range(self._config.adversarial_turns):
            drafts, phase_tokens = await self._adversarial.run(
                drafts, case, agent_clients, round_number
            )
            tokens += phase_tokens

        # Controller nudge if stalled and not disabled
        nudge_text = ""
        if not self._config.skip_nudge and previous_agreement > 0.0:
            nudge_text, nudge_tokens = await self._controller_nudge(
                drafts, case, previous_agreement
            )
            tokens += nudge_tokens

        summary_parts = [
            f"Round {round_number}: {self._config.collaborative_turns} collab + "
            f"{self._config.adversarial_turns} adversarial turns complete.",
        ]
        if nudge_text:
            summary_parts.append(f"Controller nudge issued: {nudge_text[:200]}")
        round_summary = " ".join(summary_parts)

        return drafts, round_summary, tokens

    async def _controller_nudge(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        previous_agreement: float,
    ) -> tuple[str, int]:
        """
        Generate a nudge prompt identifying the core sticking point.
        Returns (nudge text broadcast to all agents, tokens used).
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
        response = await self._controller_client.complete_with_retry(messages)
        return response.content, response_tokens(response)
