"""Base specialist agent class — all 5 domain expert agents inherit from this.

LEGACY hierarchy — see agents/__init__.py for context.
BaseSpecialistAgent.__init__ expects (model_config, llm_client, graph_rag, domain, skip_rag)
and is used by the model-specific subclasses (GPT4AnalyticalReasoner, etc.) built via
AgentCohort.from_config(). LLMSpecialistAgent (the preferred path) inherits from this class
but provides its own __init__ and does NOT call the full BaseSpecialistAgent constructor.
"""

from __future__ import annotations

import json
import re

from src.mh_research.agents.specialist_profiles import get_profile
from src.mh_research.config.models import ModelConfig
from src.mh_research.config.types import AgentDraft, AgentVote, ChatMessage, DomainCase, RetrievalResult
from src.mh_research.models import BaseLLMClient
from src.mh_research.rag import GraphRAG
from src.mh_research.utils import get_logger

DRAFT_PROMPT_TEMPLATE = """You are analyzing a {domain} case. Use the retrieved clinical knowledge below to inform your assessment.

RETRIEVED CONTEXT:
{rag_context}

CASE:
{case_text}

Provide your expert analysis following your analytical style. Structure your response as:
1. Key findings (bullet points with specific test scores and percentiles)
2. Step-by-step reasoning chain
3. Diagnostic conclusions with DSM-5 codes if applicable
4. Confidence level (0-1) and key uncertainties

Format your reasoning as numbered steps so it can be extracted as a reasoning trace."""

DEBATE_PROMPT_TEMPLATE = """You are reviewing a {domain} case in a multi-expert debate.

YOUR CURRENT POSITION:
{own_draft}

OTHER EXPERTS' POSITIONS:
{other_drafts}

DEBATE PROMPT:
{debate_prompt}

Respond to the debate prompt. Maintain or update your position based on the evidence presented.
Structure your response as:
1. Key findings (with specific test scores)
2. Step-by-step reasoning
3. Diagnostic conclusions
4. Confidence level (0-1) and key uncertainties"""

VOTE_PROMPT_TEMPLATE = """You have completed your analysis of this {domain} case. Now cast your final structured vote.

YOUR FINAL POSITION:
{own_draft}

ALL EXPERT POSITIONS:
{all_drafts}

Cast your vote as a JSON object with these exact fields:
{{
  "position": "<your primary diagnostic conclusion in 1-2 sentences>",
  "confidence": <float 0.0-1.0>,
  "supporting_arguments": ["<argument 1>", "<argument 2>", ...],
  "dissenting_arguments": ["<counterargument 1>", "<counterargument 2>", ...]
}}

Respond with ONLY the JSON object."""


class BaseSpecialistAgent:
    """
    Base class for all 5 specialist domain expert agents.
    Wraps a BaseLLMClient and GraphRAG retriever.
    Provides draft(), respond_to_debate(), and vote() methods.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        llm_client: BaseLLMClient,
        graph_rag: GraphRAG,
        domain: str = "neuropsychology",
        skip_rag: bool = False,
    ):
        self._config = model_config
        self._client = llm_client
        self._rag = graph_rag
        self._domain = domain
        self._skip_rag = skip_rag
        self._profile = get_profile(model_config.role)
        self._log = get_logger(f"agent.{model_config.name}")

    @property
    def agent_id(self) -> str:
        return self._config.name

    @property
    def role(self) -> str:
        return self._config.role

    async def draft(self, case: DomainCase, round_number: int = 1) -> AgentDraft:
        """
        Generate initial draft analysis for a case.
        1. Retrieve domain context from GraphRAG
        2. Build prompt using specialist profile system prompt + draft template
        3. Call LLM
        4. Parse response into AgentDraft
        """
        if self._skip_rag:
            rag_context = "RAG retrieval disabled for this ablation."
        else:
            retrieval = self._rag.retrieve(case.raw_input, self._domain)
            rag_context = self._build_rag_context(retrieval)

        prompt = DRAFT_PROMPT_TEMPLATE.format(
            domain=self._domain,
            rag_context=rag_context,
            case_text=case.raw_input,
        )

        messages = [
            ChatMessage(role="system", content=self._profile["system_prompt"]),
            ChatMessage(role="user", content=prompt),
        ]

        self._log.info("drafting", agent=self.agent_id, case_id=case.case_id, round=round_number)
        response = await self._client.complete(messages)
        return self._parse_draft(response.content, round_number)

    async def respond_to_debate(
        self,
        case: DomainCase,
        own_draft: AgentDraft,
        other_drafts: list[AgentDraft],
        debate_prompt: str,
        round_number: int,
    ) -> AgentDraft:
        """
        Respond to a debate phase prompt (collaborative or adversarial).
        Receives: own current position, other agents' positions, and the debate prompt.
        Returns updated AgentDraft.
        """
        other_drafts_text = "\n\n".join(
            f"[{d.agent_role}]:\n{d.content}" for d in other_drafts
        )

        prompt = DEBATE_PROMPT_TEMPLATE.format(
            domain=self._domain,
            own_draft=own_draft.content,
            other_drafts=other_drafts_text,
            debate_prompt=debate_prompt,
        )

        messages = [
            ChatMessage(role="system", content=self._profile["system_prompt"]),
            ChatMessage(role="user", content=prompt),
        ]

        self._log.info("debate_response", agent=self.agent_id, case_id=case.case_id, round=round_number)
        response = await self._client.complete(messages)
        return self._parse_draft(response.content, round_number)

    async def vote(
        self,
        case: DomainCase,
        all_drafts: list[AgentDraft],
        round_number: int,
    ) -> AgentVote:
        """
        Cast a structured vote on the current draft positions.
        Returns AgentVote with position, confidence, supporting/dissenting arguments.
        """
        own_drafts = [d for d in all_drafts if d.agent_id == self.agent_id]
        own_draft_text = own_drafts[-1].content if own_drafts else "No prior draft."

        all_drafts_text = "\n\n".join(
            f"[{d.agent_role}]:\n{d.content}" for d in all_drafts
        )

        prompt = VOTE_PROMPT_TEMPLATE.format(
            domain=self._domain,
            own_draft=own_draft_text,
            all_drafts=all_drafts_text,
        )

        messages = [
            ChatMessage(role="system", content=self._profile["system_prompt"]),
            ChatMessage(role="user", content=prompt),
        ]

        self._log.info("voting", agent=self.agent_id, case_id=case.case_id, round=round_number)
        response = await self._client.complete(messages)
        return self._parse_vote(response.content)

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

    def _parse_vote(self, response_text: str) -> AgentVote:
        """
        Parse vote response into AgentVote.
        Expects JSON-formatted response or extracts fields via regex.
        Falls back to reasonable defaults if parsing fails.
        """
        # Try JSON extraction — handle ```json ... ``` fences
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", response_text, re.DOTALL)
        json_text = json_match.group(1) if json_match else response_text.strip()

        # Find first {...} block
        brace_match = re.search(r"\{.*\}", json_text, re.DOTALL)
        if brace_match:
            json_text = brace_match.group(0)

        try:
            data = json.loads(json_text)
            return AgentVote(
                agent_id=self.agent_id,
                vote_weight=1.0,
                position=str(data.get("position", "No position stated.")),
                confidence=float(data.get("confidence", 0.7)),
                supporting_arguments=list(data.get("supporting_arguments", [])),
                dissenting_arguments=list(data.get("dissenting_arguments", [])),
            )
        except (json.JSONDecodeError, KeyError, TypeError):
            self._log.warning("vote_parse_fallback", agent=self.agent_id)
            # Fallback: extract what we can via regex
            position_match = re.search(r'"position"\s*:\s*"([^"]+)"', response_text)
            conf_match = re.search(r'"confidence"\s*:\s*([0-9.]+)', response_text)
            return AgentVote(
                agent_id=self.agent_id,
                vote_weight=1.0,
                position=position_match.group(1) if position_match else response_text[:200],
                confidence=float(conf_match.group(1)) if conf_match else 0.7,
                supporting_arguments=[],
                dissenting_arguments=[],
            )
