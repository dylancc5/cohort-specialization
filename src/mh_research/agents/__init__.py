"""Agent layer: specialist domain expert agents, controller, and cohort manager."""

from src.mh_research.agents.base_agent import BaseSpecialistAgent
from src.mh_research.agents.claude_agent import ClaudeCautiousSynthesizer
from src.mh_research.agents.cohort import AgentCohort
from src.mh_research.agents.controller import ControllerAgent
from src.mh_research.agents.gemini_agent import GeminiMultimodalIntegrator
from src.mh_research.agents.gpt4_agent import GPT4AnalyticalReasoner
from src.mh_research.agents.llama_agent import LlamaPatternMatcher
from src.mh_research.agents.mixtral_agent import MixtralEnsembleThinker
from src.mh_research.agents.specialist_profiles import SPECIALIST_PROFILES, get_profile
from src.mh_research.agents.llm_agent import LLMSpecialistAgent
from src.mh_research.agents.agent_factory import build_cohort

__all__ = [
    "AgentCohort",
    "ControllerAgent",
    "BaseSpecialistAgent",
    "LLMSpecialistAgent",
    "build_cohort",
    "GPT4AnalyticalReasoner",
    "ClaudeCautiousSynthesizer",
    "GeminiMultimodalIntegrator",
    "LlamaPatternMatcher",
    "MixtralEnsembleThinker",
    "SPECIALIST_PROFILES",
    "get_profile",
]
