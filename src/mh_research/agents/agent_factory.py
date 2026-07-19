"""Factory for building an AgentCohort from pipeline configuration.

Creates uniform LLMSpecialistAgent instances configured via SPECIALIST_PROFILES.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from src.mh_research.agents.cohort import AgentCohort
from src.mh_research.agents.llm_agent import LLMSpecialistAgent
from src.mh_research.agents.specialist_profiles import SPECIALIST_PROFILES

if TYPE_CHECKING:
    from src.mh_research.config.models import PipelineConfig
    from src.mh_research.consensus.weight_tracker import WeightTracker
    from src.mh_research.models.registry import ModelRegistry
    from src.mh_research.rag import GraphRAG

logger = structlog.get_logger(__name__)


def build_cohort(
    config: PipelineConfig,
    registry: ModelRegistry,
    domain_prompt: str = "",
    weight_tracker: "WeightTracker | None" = None,
    graph_rag: "GraphRAG | None" = None,
) -> AgentCohort:
    """Build an AgentCohort from pipeline config and model registry.

    For each model in config.models:
    1. Look up specialist profile system prompt (keyed by role)
    2. Get the LLM client from the registry
    3. Create an LLMSpecialistAgent
    4. Collect into AgentCohort
    """
    agents = {}
    for model_config in config.models:
        client = registry.get_client(model_config.name)

        profile = SPECIALIST_PROFILES.get(model_config.role, {})
        specialist_prompt = profile.get("system_prompt", "")

        agent = LLMSpecialistAgent(
            agent_id=model_config.name,
            role=model_config.role,
            client=client,
            specialist_prompt=specialist_prompt,
            domain_prompt=domain_prompt,
            weight_tracker=weight_tracker,
            graph_rag=graph_rag,
            domain=config.domain,
            skip_rag=config.skip_rag,
        )
        agents[model_config.name] = agent

        logger.info(
            "agent_created",
            agent_id=model_config.name,
            role=model_config.role,
            profile_label=profile.get("role_label", "unknown"),
        )

    logger.info("cohort_built", agent_count=len(agents))
    return AgentCohort(list(agents.values()))
