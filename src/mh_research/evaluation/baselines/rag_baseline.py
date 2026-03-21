"""RAG-only baseline: retrieve from VectorStore + generate with single model."""
from __future__ import annotations

from typing import Any

import structlog

from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.evaluation.baselines.base_baseline import BaseBaseline

logger = structlog.get_logger()


class RAGOnlyBaseline(BaseBaseline):
    """Retrieval-augmented generation without multi-agent debate.

    Uses VectorStore to retrieve context chunks, then produces a single-model
    analysis (or a mock stub in mock mode).
    """

    def __init__(
        self,
        vector_store: Any = None,
        mock_mode: bool = True,
    ) -> None:
        self._vs = vector_store
        self._mock_mode = mock_mode

    @property
    def name(self) -> str:
        return "rag_only"

    async def run(self, case: DomainCase) -> PipelineOutput:
        chunks: list[str] = []
        if self._vs is not None and hasattr(self._vs, "query"):
            results = self._vs.query(domain=case.domain, query_text=case.raw_input)
            chunks = results.get("documents", [[]])[0] if results.get("documents") else []

        context = "\n".join(chunks[:3]) if chunks else ""

        if self._mock_mode:
            content = (
                f"RAG baseline analysis for {case.case_id}. "
                f"Retrieved {len(chunks)} relevant chunks. "
                f"Context summary: {context[:200] if context else 'no context retrieved'}. "
                "Assessment: Mild Neurocognitive Disorder (stub)."
            )
            confidence = 0.65
        else:
            logger.warning("rag_baseline_real_not_implemented", case_id=case.case_id)
            content = f"RAG analysis for {case.case_id} (real mode not implemented)"
            confidence = 0.65

        return self._wrap_output(case, content, confidence)

    def _wrap_output(
        self, case: DomainCase, content: str, confidence: float
    ) -> PipelineOutput:
        draft = AgentDraft(
            agent_id="rag_baseline",
            agent_role="rag_only",
            round_number=1,
            content=content,
            confidence=confidence,
        )
        vote = AgentVote(
            agent_id="rag_baseline",
            vote_weight=1.0,
            position=content[:50],
            confidence=confidence,
        )
        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report={"content": content, "method": "rag_only"},
            consensus=ConsensusResult(
                reached=True,
                agreement_score=confidence,
                rounds_taken=1,
                final_draft=draft,
                all_votes=[vote],
                stability_score=1.0,
            ),
            confidence=confidence,
        )
