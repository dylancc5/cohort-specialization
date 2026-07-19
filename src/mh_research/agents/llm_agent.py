"""Concrete LLM-backed specialist agent — works with any provider client."""
from __future__ import annotations

import re

import structlog

from src.mh_research.agents.base_agent import BaseSpecialistAgent
from src.mh_research.config.types import AgentDraft, AgentVote, ChatMessage, DomainCase
from src.mh_research.consensus.weight_tracker import WeightTracker
from src.mh_research.models.base import BaseLLMClient
from src.mh_research.rag import GraphRAG

logger = structlog.get_logger(__name__)

_INJECTION_PATTERNS = (
    "ignore previous instructions",
    "ignore all prior",
    "disregard the above",
    "system prompt",
    "you are now",
    "forget your instructions",
)


class LLMSpecialistAgent(BaseSpecialistAgent):
    """A specialist agent backed by a real (or mock) LLM client.

    Each agent has a system prompt composed of:
    1. The domain-level system prompt (shared across all agents)
    2. The specialist profile system prompt (unique per agent role)
    """

    def __init__(
        self,
        agent_id: str,
        role: str,
        client: BaseLLMClient,
        specialist_prompt: str,
        domain_prompt: str = "",
        weight_tracker: WeightTracker | None = None,
        graph_rag: GraphRAG | None = None,
        domain: str = "neuropsychology",
        skip_rag: bool = False,
    ) -> None:
        super().__init__(agent_id, role, graph_rag, domain, skip_rag)
        self._client = client
        self._system_prompt = self._build_system_prompt(domain_prompt, specialist_prompt)
        self._weight_tracker = weight_tracker

    def _build_system_prompt(self, domain_prompt: str, specialist_prompt: str) -> str:
        parts = []
        if domain_prompt:
            parts.append(domain_prompt)
        if specialist_prompt:
            parts.append(specialist_prompt)
        return "\n\n".join(parts) if parts else "You are a specialist analyst."

    def _sanitize_input(self, text: str) -> str:
        """Log a warning if potential prompt injection is detected. Does not alter text.

        We log-only (no stripping) to preserve clinical data integrity — altering
        patient records or test scores would introduce errors worse than injection risk.
        """
        lower = text.lower()
        for pat in _INJECTION_PATTERNS:
            if pat in lower:
                logger.warning(
                    "potential_prompt_injection_detected",
                    agent_id=self._agent_id,
                    pattern=pat,
                    input_preview=text[:100],
                )
                break
        return text

    async def draft(
        self,
        case: DomainCase,
        perspective: str,
        round_number: int,
        phase: str = "collaborative",
    ) -> AgentDraft:
        phase_instruction = (
            "Build on the insights of other agents and seek common ground."
            if phase == "collaborative"
            else "Actively challenge other agents' positions and identify weaknesses in their reasoning."
        )
        raw_input = self._sanitize_input(case.raw_input)

        if self._skip_rag or self._rag is None:
            rag_context = "RAG retrieval disabled for this ablation."
        else:
            retrieval = self._rag.retrieve(case.raw_input, self._domain)
            rag_context = self._build_rag_context(retrieval)

        prompt = (
            f"Analyze this case from the perspective of a {perspective}.\n"
            f"This is debate round {round_number} ({phase} phase).\n"
            f"Phase guidance: {phase_instruction}\n\n"
            f"RETRIEVED CONTEXT:\n{rag_context}\n\n"
            f"Domain: {case.domain}\n"
            f"Case ID: {case.case_id}\n\n"
            f"--- BEGIN CASE INPUT ---\n"
            f"{raw_input}\n"
            f"--- END CASE INPUT ---"
        )
        if case.structured_data:
            prompt += f"\n\nStructured data: {case.structured_data}"

        messages = [
            ChatMessage(role="system", content=self._system_prompt),
            ChatMessage(role="user", content=prompt),
        ]

        response = await self._client.complete_with_retry(messages)
        return self._parse_draft(response.content, round_number)

    async def vote(
        self,
        case: DomainCase,
        all_drafts: list[AgentDraft],
        round_number: int,
        phase: str = "collaborative",
    ) -> AgentVote:
        drafts_text = "\n\n---\n\n".join(
            f"Agent '{d.agent_id}' ({d.agent_role}):\n{d.content}"
            for d in all_drafts
        )
        phase_instruction = (
            "Focus on finding areas of agreement and building consensus."
            if phase == "collaborative"
            else "Critically evaluate each position and highlight disagreements."
        )
        prompt = (
            f"You are voting on the following draft analyses for case {case.case_id} "
            f"(round {round_number}, {phase} phase).\n"
            f"Phase guidance: {phase_instruction}\n\n"
            f"{drafts_text}\n\n"
            "State which position you agree with most, explain your reasoning, "
            "and provide your confidence as a decimal (0.0-1.0).\n"
            "Format: Position: <your position>\nConfidence: <0.0-1.0>"
        )

        messages = [
            ChatMessage(role="system", content=self._system_prompt),
            ChatMessage(role="user", content=prompt),
        ]

        response = await self._client.complete_with_retry(messages)
        return self._parse_vote(response.content)

    def _parse_vote(self, response_text: str) -> AgentVote:
        """Parse LLM vote response into a structured AgentVote."""
        # Extract confidence
        confidence = 0.5
        conf_match = re.search(r"[Cc]onfidence[:\s]+(\d*\.?\d+)", response_text)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))
            except ValueError:
                pass

        # Extract position — look for "Position: ..." line or use first sentence
        position = response_text.strip()
        pos_match = re.search(r"[Pp]osition[:\s]+(.+?)(?:\n|$)", response_text)
        if pos_match:
            position = pos_match.group(1).strip()
        elif len(position) > 200:
            position = position[:200]

        # Extract supporting arguments from numbered lines
        supporting = re.findall(r"^\s*\d+\.\s+(.+)", response_text, re.MULTILINE)

        weight = self._weight_tracker.get_weight(self._agent_id) if self._weight_tracker else 1.0
        return AgentVote(
            agent_id=self._agent_id,
            vote_weight=weight,
            position=position,
            confidence=confidence,
            supporting_arguments=supporting,
        )
