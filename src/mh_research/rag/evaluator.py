"""Multi-agent RAG quality scoring."""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from src.mh_research.config.types import RetrievalResult

logger = structlog.get_logger(__name__)


@dataclass
class RAGEvalScore:
    relevance: float        # 0–1
    completeness: float     # 0–1
    faithfulness: float     # 0–1
    overall: float          # weighted average

    @property
    def passes_threshold(self) -> bool:
        return self.overall >= 0.6


class RAGEvaluator:
    """
    Evaluate retrieval quality on three dimensions:
    - Relevance: are retrieved chunks relevant to the query?
    - Completeness: does the retrieval cover the key aspects of the query?
    - Faithfulness: are graph-derived facts grounded in the vector chunks?

    In mock_mode, returns fixed scores. In real mode, uses an LLM judge.
    """

    def __init__(self, mock_mode: bool = True):
        self._mock_mode = mock_mode

    async def evaluate(
        self,
        query: str,
        result: RetrievalResult,
    ) -> RAGEvalScore:
        if self._mock_mode:
            return self._mock_score(result)

        import litellm

        chunks_text = "\n---\n".join(result.chunks[:5])
        graph_context = "\n".join(
            str(v) for v in list(result.entity_context.values())[:3]
        )
        prompt = (
            f"You are evaluating a RAG retrieval result for a clinical query.\n\n"
            f"Query: {query}\n\n"
            f"Retrieved chunks:\n{chunks_text}\n\n"
            f"Graph context:\n{graph_context}\n\n"
            f"Score each dimension from 0.0 to 1.0 and respond ONLY with JSON:\n"
            f'{{\"relevance\": <float>, \"completeness\": <float>, \"faithfulness\": <float>}}'
        )
        response = await litellm.acompletion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=64,
            temperature=0.0,
        )
        import json
        scores = json.loads(response.choices[0].message.content.strip())
        relevance = float(scores.get("relevance", 0.5))
        completeness = float(scores.get("completeness", 0.5))
        faithfulness = float(scores.get("faithfulness", 0.5))
        overall = 0.4 * relevance + 0.3 * completeness + 0.3 * faithfulness
        score = RAGEvalScore(
            relevance=relevance,
            completeness=completeness,
            faithfulness=faithfulness,
            overall=overall,
        )
        logger.debug("evaluated retrieval", query=query, overall=overall)
        return score

    def _mock_score(self, result: RetrievalResult) -> RAGEvalScore:
        """Return heuristic scores based on result size."""
        has_chunks = len(result.chunks) > 0
        has_graph = len(result.graph_paths) > 0 or len(result.entity_context) > 0

        relevance = 0.75 if has_chunks else 0.0
        completeness = 0.70 if has_chunks else 0.0
        faithfulness = 0.80 if (has_chunks and has_graph) else (0.60 if has_chunks else 0.0)
        overall = 0.4 * relevance + 0.3 * completeness + 0.3 * faithfulness
        return RAGEvalScore(
            relevance=relevance,
            completeness=completeness,
            faithfulness=faithfulness,
            overall=overall,
        )
