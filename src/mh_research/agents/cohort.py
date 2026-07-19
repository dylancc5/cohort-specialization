"""AgentCohort — manages the 5-agent specialist ensemble."""

from __future__ import annotations

from src.mh_research.agents.base_agent import BaseSpecialistAgent
from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus.weight_tracker import WeightTracker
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
            perspective = (perspective_assignments or {}).get(agent.agent_id, agent.role)
            return await agent.draft(
                case, perspective=perspective, round_number=round_number, phase="collaborative"
            )

        tasks = [_draft_one(agent) for agent in self._agents.values()]
        drafts = await gather_with_concurrency(self._max_concurrency, *tasks)
        _log.info("parallel_draft_complete", case_id=case.case_id, n_drafts=len(drafts))
        return list(drafts)

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig,
        registry: ModelRegistry,
        graph_rag: GraphRAG,
        domain_prompt: str = "",
        weight_tracker: WeightTracker | None = None,
    ) -> "AgentCohort":
        """Factory: build cohort from pipeline config via build_cohort()."""
        from src.mh_research.agents.agent_factory import build_cohort

        return build_cohort(
            config,
            registry,
            domain_prompt=domain_prompt,
            weight_tracker=weight_tracker,
            graph_rag=graph_rag,
        )
