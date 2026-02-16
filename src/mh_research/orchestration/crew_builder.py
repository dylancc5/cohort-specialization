"""CrewAI integration — builds a crewai.Crew from the agent cohort."""

from __future__ import annotations

from src.mh_research.agents import AgentCohort, ControllerAgent
from src.mh_research.config.models import PipelineConfig


class CrewAIBuilder:
    """
    Builds a crewai.Crew from the pipeline config.
    Used for structured sequential task execution when CAMEL-AI cognitive scaffolding
    is not needed (standard evaluation cases).

    CrewAI Process:
    - For "standard_evaluation": Process.sequential (controller → 5 agents → QA)
    - For "complex_differential": Process.hierarchical (controller as manager)
    """

    def __init__(self, config: PipelineConfig):
        self._config = config

    def build_evaluation_crew(
        self,
        cohort: AgentCohort,
        controller: ControllerAgent,
        task_description: str,
        task_type: str = "standard_evaluation",
    ):
        """
        Build a crewai.Crew for domain evaluation.
        Returns a crewai.Crew ready to kickoff().

        Note: CrewAI agents are constructed here from the AgentCohort's LLM clients.
        CrewAI requires LLM objects — use litellm-backed LLM wrappers.
        """
        try:
            from crewai import Agent, Task, Crew, Process
        except ImportError:
            raise ImportError("crewai not installed. Run: pip install crewai")

        process = (
            Process.hierarchical
            if task_type == "complex_differential"
            else Process.sequential
        )

        # Build controller agent
        controller_agent = Agent(
            role="Orchestrating Controller",
            goal=f"Coordinate specialist agents to evaluate {self._config.domain} cases",
            backstory=(
                "You are the master orchestrator responsible for assigning analytical perspectives "
                "and ensuring comprehensive, multi-angle evaluation of complex clinical cases."
            ),
            llm="openai/gpt-4o",
            verbose=False,
        )

        # Build specialist agents from cohort
        specialist_agents = []
        for model_cfg in self._config.models:
            agent = self._specialist_to_crewai_agent(model_cfg.name, model_cfg)
            specialist_agents.append(agent)

        all_agents = [controller_agent] + specialist_agents

        # Define tasks
        tasks = []
        for i, agent in enumerate(specialist_agents):
            tasks.append(
                Task(
                    description=(
                        f"{task_description}\n\n"
                        f"Provide your specialist analysis from the perspective of your role."
                    ),
                    agent=agent,
                    expected_output=(
                        "A structured clinical analysis with assessment, "
                        "differential diagnosis, confidence score, and reasoning trace."
                    ),
                )
            )

        return Crew(
            agents=all_agents,
            tasks=tasks,
            process=process,
            verbose=False,
        )

    def _specialist_to_crewai_agent(self, agent_id: str, model_config) -> "crewai.Agent":
        """Convert a specialist profile to a crewai.Agent."""
        from crewai import Agent
        from src.mh_research.agents.specialist_profiles import get_profile

        profile = get_profile(model_config.role)
        return Agent(
            role=profile["role_label"],
            goal=f"Provide expert {self._config.domain} analysis based on your analytical style",
            backstory=profile["system_prompt"][:500],  # CrewAI uses backstory as context
            llm=f"openai/{model_config.model_id}",     # LiteLLM format
            verbose=False,
        )
