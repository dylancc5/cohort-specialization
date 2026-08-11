"""Baseline 1: Standard RAG — vector retrieval + single GPT-4 generation."""

from __future__ import annotations

import time

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ChatMessage,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.models import BaseLLMClient
from src.mh_research.evaluation.report_parsing import (
    parse_report_sections,
    required_sections_instruction,
)
from src.mh_research.rag import VectorStore


class RAGOnlyBaseline:
    """Baseline 1: Standard RAG — vector retrieval + single GPT-4 generation.

    No fine-tuning, no multi-agent, no graph RAG.
    Uses only vector similarity search from the same ChromaDB collection.
    """

    name = "rag_only"

    def __init__(self, config: PipelineConfig, vector_store: VectorStore, llm_client: BaseLLMClient):
        self._config = config
        self._vs = vector_store
        self._llm = llm_client

    async def run(self, case: DomainCase) -> PipelineOutput:
        """Run the RAG-only baseline on a single case.

        1. Query vector store for top-5 relevant chunks
        2. Build prompt: system=domain_expert, user=retrieved_context + case
        3. Single LLM call to generate report
        4. Wrap in PipelineOutput with stub ConsensusResult (agreement=1.0, rounds=1)
        """
        start = time.monotonic()

        # Retrieve top-5 chunks
        docs, doc_ids, _ = self._vs.query(
            domain=case.domain,
            query_text=case.raw_input,
            top_k=self._config.rag.top_k,
        )

        messages = self._build_prompt(case, docs)
        response = await self._llm.complete_with_retry(messages)

        elapsed_ms = (time.monotonic() - start) * 1000.0

        draft = AgentDraft(
            agent_id=self._llm.model_name,
            agent_role="rag_only_baseline",
            round_number=1,
            content=response.content,
            reasoning_trace=["Retrieved context from vector store", "Generated report with single LLM call"],
            confidence=0.7,
        )
        vote = AgentVote(
            agent_id=self._llm.model_name,
            vote_weight=1.0,
            position=response.content[:200],
            confidence=0.7,
            supporting_arguments=["RAG context provided"],
            dissenting_arguments=[],
        )
        consensus = ConsensusResult(
            reached=True,
            agreement_score=1.0,
            rounds_taken=1,
            stability_score=1.0,
            final_draft=draft,
            all_votes=[vote],
            requires_escalation=False,
        )

        report = parse_report_sections(response.content)

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report,
            consensus=consensus,
            confidence=0.7,
            processing_time_ms=elapsed_ms,
        )

    def _build_prompt(self, case: DomainCase, retrieved_chunks: list[str]) -> list[ChatMessage]:
        """Build the RAG prompt with retrieved context."""
        context_text = "\n\n---\n\n".join(retrieved_chunks) if retrieved_chunks else "No relevant context found."
        return [
            ChatMessage(
                role="system",
                content=(
                    "You are an expert neuropsychologist. Using the retrieved clinical guidelines and "
                    "reference cases below, provide a complete neuropsychological evaluation report.\n\n"
                    "Retrieved Context:\n" + context_text
                ),
            ),
            ChatMessage(
                role="user",
                content=(
                    "Please analyze the following case and generate a complete "
                    "neuropsychological evaluation report.\n\n"
                    + required_sections_instruction()
                    + "\n\nCASE:\n" + case.raw_input
                ),
            ),
        ]
