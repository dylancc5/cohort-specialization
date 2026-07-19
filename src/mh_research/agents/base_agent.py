"""Base specialist agent class — all specialist agents inherit from this.

Single construction path: LLMSpecialistAgent calls
super().__init__(agent_id, role, graph_rag, domain, skip_rag). This base class
holds shared identity/RAG state and the draft-response parser; LLMSpecialistAgent
supplies the LLM client and implements draft()/vote() itself.
"""

from __future__ import annotations

import re

from src.mh_research.config.types import AgentDraft, DomainCase, RetrievalResult
from src.mh_research.rag import GraphRAG
from src.mh_research.utils import get_logger


class BaseSpecialistAgent:
    """
    Base class for specialist domain expert agents.
    Holds identity (agent_id, role) and optional GraphRAG retriever state.
    Provides shared draft-response parsing via _parse_draft()/_build_rag_context().
    """

    def __init__(
        self,
        agent_id: str,
        role: str,
        graph_rag: GraphRAG | None = None,
        domain: str = "neuropsychology",
        skip_rag: bool = False,
    ):
        self._agent_id = agent_id
        self._role = role
        self._rag = graph_rag
        self._domain = domain
        self._skip_rag = skip_rag
        self._log = get_logger(f"agent.{self._agent_id}")

    @property
    def agent_id(self) -> str:
        return self._agent_id

    @property
    def role(self) -> str:
        return self._role

    def _build_rag_context(self, result: RetrievalResult) -> str:
        """Format a RetrievalResult into a human-readable context string for the prompt."""
        if not result.chunks:
            return "No relevant clinical context retrieved."

        parts = []
        for i, (chunk, score) in enumerate(zip(result.chunks, result.relevance_scores), 1):
            parts.append(f"[{i}] (relevance: {score:.2f})\n{chunk}")

        if result.entity_context:
            entities = ", ".join(f"{k}: {v}" for k, v in list(result.entity_context.items())[:5])
            parts.append(f"\nRelated concepts: {entities}")

        return "\n\n".join(parts)

    def _parse_draft(self, response_text: str, round_number: int) -> AgentDraft:
        """
        Parse LLM response into an AgentDraft.
        Extracts reasoning_trace (numbered steps), citations (test score refs), confidence.
        """
        # Extract numbered reasoning steps
        reasoning_trace = re.findall(r"^\s*\d+\.\s+(.+)", response_text, re.MULTILINE)

        # Extract test score citations (e.g., "WMI=92", "FSIQ: 88", "Processing Speed Index 75th")
        citations = re.findall(
            r"\b[A-Z]{2,}[I\d]*\s*[=:]\s*\d+|\b\d+(?:st|nd|rd|th)\s+percentile\b",
            response_text,
            re.IGNORECASE,
        )
        citations = list(dict.fromkeys(citations))  # deduplicate, preserve order

        # Extract explicit confidence value
        confidence = 0.7  # default
        conf_match = re.search(r"[Cc]onfidence[:\s]+([0-9]\.[0-9]+|0|1)", response_text)
        if conf_match:
            try:
                confidence = float(conf_match.group(1))
                confidence = max(0.0, min(1.0, confidence))
            except ValueError:
                pass

        return AgentDraft(
            agent_id=self.agent_id,
            agent_role=self.role,
            round_number=round_number,
            content=response_text,
            reasoning_trace=reasoning_trace,
            citations=citations,
            confidence=confidence,
        )
