"""Gemini Multimodal Integrator specialist agent."""

from __future__ import annotations

from src.mh_research.agents.base_agent import BaseSpecialistAgent
from src.mh_research.config.models import ModelConfig
from src.mh_research.models import BaseLLMClient
from src.mh_research.rag import GraphRAG


class GeminiMultimodalIntegrator(BaseSpecialistAgent):
    """Gemini specialist: cross-domain pattern synthesis across behavioral and quantitative evidence."""

    def __init__(
        self,
        model_config: ModelConfig,
        llm_client: BaseLLMClient,
        graph_rag: GraphRAG,
        domain: str = "neuropsychology",
        skip_rag: bool = False,
    ):
        assert model_config.role == "multimodal_integrator"
        super().__init__(model_config, llm_client, graph_rag, domain, skip_rag=skip_rag)
