"""Controller agent — orchestrates the multi-agent debate pipeline."""

from __future__ import annotations

from src.mh_research.config.types import AgentDraft, ChatMessage, DomainCase
from src.mh_research.models import BaseLLMClient
from src.mh_research.utils import get_logger

_MOCK_PERSPECTIVES = {
    "analytical_reasoner": "Focus specifically on applying DSM-5 criteria step-by-step to each cognitive domain.",
    "cautious_synthesizer": "Lead with an exhaustive inventory of confounding factors before drawing any conclusions.",
    "multimodal_integrator": "Emphasize cross-domain convergence and how behavioral observations align with test data.",
    "pattern_matcher": "Map every score to its percentile, flag outliers, and match the overall profile to known archetypes.",
    "ensemble_thinker": "Generate at least 4 competing hypotheses with explicit probability weights before converging.",
}

_MOCK_NUDGE = (
    "The panel has not yet reached consensus. Please focus on the key discriminating evidence: "
    "which findings most clearly distinguish between the top two competing diagnoses? "
    "Explicitly state whether the current evidence is sufficient to rule out the alternative."
)

_COMPLEXITY_THRESHOLDS = {
    "simple_query": 50,
    "standard_evaluation": 300,
    "complex_differential": 800,
}


class ControllerAgent:
    """
    Orchestrates the multi-agent debate:
    - Assigns perspective frames for the independent drafting round
    - Manages turn-taking in feedback rounds
    - Issues nudge prompts when debate stalls
    - Classifies task complexity to route to appropriate orchestration mode
    """

    def __init__(self, llm_client: BaseLLMClient, mock_mode: bool = True):
        self._client = llm_client
        self._mock_mode = mock_mode
        self._log = get_logger("agent.controller")

    async def assign_perspectives(
        self,
        case: DomainCase,
        agent_ids: list[str],
    ) -> dict[str, str]:
        """
        Assign each agent a specific analytical perspective lens for the first draft.
        Returns {agent_id: perspective_instruction}.
        In mock_mode: returns pre-defined perspective assignments.
        In real mode: LLM generates differentiated perspectives to maximize draft diversity.
        """
        if self._mock_mode:
            # Map agent_id → role by looking up the mock perspectives keyed by role name fragment
            assignments: dict[str, str] = {}
            for agent_id in agent_ids:
                # agent_id may be e.g. "gpt4", "claude", etc. — use a default if no match
                matched = next(
                    (v for k, v in _MOCK_PERSPECTIVES.items() if k in agent_id),
                    "Analyze the case using your specialist reasoning style.",
                )
                assignments[agent_id] = matched
            return assignments

        # Real mode: LLM generates differentiated perspective assignments
        agent_list = ", ".join(agent_ids)
        prompt = (
            f"You are coordinating a multi-expert neuropsychological analysis of this case:\n\n"
            f"{case.raw_input}\n\n"
            f"Assign each of the following expert agents a distinct analytical lens to maximize "
            f"diversity in the first draft round. Agents: {agent_list}\n\n"
            f"Return a JSON object mapping agent_id to a one-sentence perspective instruction."
        )
        messages = [
            ChatMessage(role="system", content="You are a clinical research coordinator."),
            ChatMessage(role="user", content=prompt),
        ]
        response = await self._client.complete_with_retry(messages)
        self._log.info("perspectives_assigned", case_id=case.case_id)

        import json, re
        json_match = re.search(r"\{.*\}", response.content, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except json.JSONDecodeError:
                pass
        # Fallback
        return {aid: "Analyze using your specialist reasoning style." for aid in agent_ids}

    async def generate_nudge(
        self,
        case: DomainCase,
        drafts: list[AgentDraft],
        round_number: int,
        previous_agreement: float,
    ) -> str:
        """
        Generate a targeted nudge prompt when the debate is stalled.
        Identifies the core sticking point and requests specific discriminating evidence.
        In mock_mode: returns a canned nudge message.
        """
        if self._mock_mode:
            return _MOCK_NUDGE

        positions = "\n".join(
            f"- [{d.agent_role}]: {d.content[:200]}..." for d in drafts
        )
        prompt = (
            f"A multi-expert debate on round {round_number} has stalled "
            f"(agreement score: {previous_agreement:.2f}).\n\n"
            f"Current positions:\n{positions}\n\n"
            f"Generate a targeted nudge prompt (2-3 sentences) that:\n"
            f"1. Identifies the core sticking point\n"
            f"2. Points to specific evidence that could resolve it\n"
            f"3. Asks experts to re-evaluate their confidence given that evidence"
        )
        messages = [
            ChatMessage(role="system", content="You are a clinical debate facilitator."),
            ChatMessage(role="user", content=prompt),
        ]
        response = await self._client.complete_with_retry(messages)
        self._log.info("nudge_generated", case_id=case.case_id, round=round_number)
        return response.content.strip()

    def classify_task(self, case: DomainCase) -> str:
        """
        Classify the task type for routing decisions.
        Returns: "simple_query" | "standard_evaluation" | "complex_differential" | "edge_case"
        Rule-based on input length and presence of structured data.
        """
        text_len = len(case.raw_input)
        has_structured = bool(case.structured_data)

        if text_len < _COMPLEXITY_THRESHOLDS["simple_query"]:
            return "simple_query"
        if text_len < _COMPLEXITY_THRESHOLDS["standard_evaluation"] and not has_structured:
            return "standard_evaluation"
        if text_len < _COMPLEXITY_THRESHOLDS["complex_differential"]:
            return "complex_differential" if has_structured else "standard_evaluation"
        return "edge_case"
