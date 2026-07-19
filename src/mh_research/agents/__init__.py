"""Agent layer: specialist domain expert agents, controller, and cohort manager.

LLMSpecialistAgent instances are built via build_cohort() (agent_factory.py), which
AgentCohort.from_config() (cohort.py) delegates to. Each agent is configured from
SPECIALIST_PROFILES (keyed by role) and optionally wired to a GraphRAG retriever.
Entry points:
    build_cohort(config, registry, domain_prompt, weight_tracker, graph_rag)
    AgentCohort.from_config(config, registry, graph_rag, domain_prompt, weight_tracker)
        — used by PipelineRunner.from_config() (orchestration/pipeline_runner.py).
"""

from src.mh_research.agents.agent_factory import build_cohort
from src.mh_research.agents.base_agent import BaseSpecialistAgent
from src.mh_research.agents.cohort import AgentCohort
from src.mh_research.agents.controller import ControllerAgent
from src.mh_research.agents.llm_agent import LLMSpecialistAgent
from src.mh_research.agents.specialist_profiles import SPECIALIST_PROFILES, get_profile

__all__ = [
    "AgentCohort",
    "ControllerAgent",
    "BaseSpecialistAgent",
    "LLMSpecialistAgent",
    "build_cohort",
    "SPECIALIST_PROFILES",
    "get_profile",
]
