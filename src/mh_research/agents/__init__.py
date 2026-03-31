"""Agent layer: specialist domain expert agents, controller, and cohort manager.

Two agent construction paths exist — use the preferred path for new code:

PREFERRED — LLMSpecialistAgent + build_cohort() (agent_factory.py):
    Creates uniform LLMSpecialistAgent instances configured via SPECIALIST_PROFILES.
    Entry point: build_cohort(config, registry, domain_prompt, weight_tracker)
    Used by: scripts that construct the pipeline without PipelineRunner.from_config().

LEGACY — Model-specific subclasses + AgentCohort.from_config() (cohort.py):
    Creates GPT4AnalyticalReasoner, ClaudeCautiousSynthesizer, etc. — each with its own
    class that carries full RAG/config injection through BaseSpecialistAgent.__init__.
    Entry point: AgentCohort.from_config(config, registry, graph_rag)
    Used by: PipelineRunner.from_config() (orchestration/pipeline_runner.py).

Note: LLMSpecialistAgent.__init__ takes (agent_id, role, client, specialist_prompt, ...)
and calls super().__init__(agent_id, role), bypassing BaseSpecialistAgent's full constructor
signature of (model_config, llm_client, graph_rag, domain, skip_rag). The two hierarchies
are intentionally diverged — do not mix constructor arguments between them.
"""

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
