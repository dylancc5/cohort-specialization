"""AgentCohort — manages the 5-agent specialist ensemble."""

from __future__ import annotations

from src.mh_research.agents.base_agent import BaseSpecialistAgent
from src.mh_research.agents.claude_agent import ClaudeCautiousSynthesizer
from src.mh_research.agents.gemini_agent import GeminiMultimodalIntegrator
from src.mh_research.agents.gpt4_agent import GPT4AnalyticalReasoner
from src.mh_research.agents.llama_agent import LlamaPatternMatcher
from src.mh_research.agents.mixtral_agent import MixtralEnsembleThinker
from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import AgentDraft, AgentVote, DomainCase
from src.mh_research.models import BaseLLMClient, ModelRegistry
from src.mh_research.rag import GraphRAG
from src.mh_research.utils import gather_with_concurrency, get_logger

_log = get_logger("agent.cohort")


class AgentCohort:
    """
    Manages the 5-agent specialist cohort.
    Provides parallel drafting and sequential feedback round dispatch.
    """

    def __init__(
        self,
        agents: list[BaseSpecialistAgent],
        max_concurrency: int = 5,
    ):
        self._agents = {a.agent_id: a for a in agents}
        self._max_concurrency = max_concurrency

    @property
    def agent_ids(self) -> list[str]:
        return list(self._agents.keys())

    @property
    def agent_clients(self) -> dict[str, BaseLLMClient]:
        return {aid: a._client for aid, a in self._agents.items()}

    async def parallel_draft(
        self,
        case: DomainCase,
        perspective_assignments: dict[str, str] | None = None,
        round_number: int = 1,
    ) -> list[AgentDraft]:
        """
        All agents draft simultaneously using asyncio.gather.
        Uses gather_with_concurrency to cap parallel API calls.
        Returns list of AgentDraft, one per agent, in agent_id order.
        """
        async def _draft_one(agent: BaseSpecialistAgent) -> AgentDraft:
            draft = await agent.draft(case, round_number=round_number)
            # Optionally prepend perspective instruction to the draft content
            if perspective_assignments and agent.agent_id in perspective_assignments:
                perspective = perspective_assignments[agent.agent_id]
                draft = draft.model_copy(
                    update={"content": f"[Perspective: {perspective}]\n\n{draft.content}"}
                )
            return draft

        tasks = [_draft_one(agent) for agent in self._agents.values()]
        drafts = await gather_with_concurrency(self._max_concurrency, *tasks)
        _log.info("parallel_draft_complete", case_id=case.case_id, n_drafts=len(drafts))
        return list(drafts)

    async def sequential_feedback_round(
        self,
        case: DomainCase,
        current_drafts: list[AgentDraft],
        debate_prompt: str,
        round_number: int,
    ) -> list[AgentDraft]:
        """
        Each agent sees ALL other agents' current drafts, then they all respond simultaneously.
        Returns updated drafts in agent_id order.
        """
        draft_by_id = {d.agent_id: d for d in current_drafts}

        async def _respond_one(agent: BaseSpecialistAgent) -> AgentDraft:
            own_draft = draft_by_id.get(
                agent.agent_id,
                AgentDraft(
                    agent_id=agent.agent_id,
                    agent_role=agent.role,
                    round_number=round_number - 1,
                    content="No prior draft.",
                ),
            )
            other_drafts = [d for d in current_drafts if d.agent_id != agent.agent_id]
            return await agent.respond_to_debate(
                case, own_draft, other_drafts, debate_prompt, round_number
            )

        tasks = [_respond_one(agent) for agent in self._agents.values()]
        updated = await gather_with_concurrency(self._max_concurrency, *tasks)
        _log.info("feedback_round_complete", case_id=case.case_id, round=round_number)
        return list(updated)

    async def collect_votes(
        self,
        case: DomainCase,
        all_drafts: list[AgentDraft],
        round_number: int,
    ) -> list[AgentVote]:
        """Collect votes from all agents in parallel."""
        tasks = [
            agent.vote(case, all_drafts, round_number)
            for agent in self._agents.values()
        ]
        votes = await gather_with_concurrency(self._max_concurrency, *tasks)
        _log.info("votes_collected", case_id=case.case_id, n_votes=len(votes))
        return list(votes)

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig,
        registry: ModelRegistry,
        graph_rag: GraphRAG,
    ) -> "AgentCohort":
        """Factory: build cohort from pipeline config.

        LEGACY path — creates model-specific agent subclasses (GPT4AnalyticalReasoner, etc.)
        with full RAG/config injection. Used by PipelineRunner.from_config().
        For new code, prefer build_cohort() in agent_factory.py (see agents/__init__.py).
        """
        agent_class_map = {
            "analytical_reasoner": GPT4AnalyticalReasoner,
            "cautious_synthesizer": ClaudeCautiousSynthesizer,
            "multimodal_integrator": GeminiMultimodalIntegrator,
            "pattern_matcher": LlamaPatternMatcher,
            "ensemble_thinker": MixtralEnsembleThinker,
        }
        agents = []
        for model_cfg in config.models:
            client = registry.get_client(model_cfg.name)
            cls_ = agent_class_map[model_cfg.role]
            agents.append(cls_(model_cfg, client, graph_rag, config.domain, skip_rag=config.skip_rag))
        return cls(agents)
