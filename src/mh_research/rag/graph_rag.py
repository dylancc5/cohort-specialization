"""Hybrid GraphRAG retriever combining vector search and knowledge graph traversal."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from src.mh_research.config.models import RAGConfig
from src.mh_research.config.types import RetrievalResult
from src.mh_research.rag.knowledge_graph import KnowledgeGraph
from src.mh_research.rag.vector_store import VectorStore

logger = structlog.get_logger(__name__)


class GraphRAG:
    """
    Hybrid retrieval: vector similarity search to find seed entities,
    then knowledge graph traversal to retrieve connected clinical context.

    Retrieval pipeline:
    1. Query VectorStore → get top-k similar chunks + their entity tags
    2. For each entity found in chunks, query KnowledgeGraph for neighbors
    3. Merge chunk text + graph-derived context into RetrievalResult
    """

    def __init__(self, vector_store: VectorStore, knowledge_graph: KnowledgeGraph, config: RAGConfig):
        self._vs = vector_store
        self._kg = knowledge_graph
        self._config = config

    def retrieve(self, query: str, domain: str) -> RetrievalResult:
        """
        Synchronous retrieval. Combines vector + graph results.
        Used by agents during inference (not async to keep agent code simpler).
        """
        docs, ids, distances = self._vs.query(domain, query, top_k=self._config.top_k)

        if not docs:
            return RetrievalResult(query=query)

        relevance_scores = [1.0 - d for d in distances]

        entity_ids = self._extract_entities_from_chunks(docs)
        graph_paths: list[list[str]] = []
        for eid in entity_ids:
            paths = self._kg.multi_hop_query(eid, max_hops=self._config.graph_max_hops)
            graph_paths.extend(paths)

        entity_context = self._build_graph_context(entity_ids)

        logger.debug(
            "graphrag retrieved",
            query=query,
            domain=domain,
            chunks=len(docs),
            entities=len(entity_ids),
            paths=len(graph_paths),
        )

        return RetrievalResult(
            query=query,
            chunks=docs,
            chunk_ids=ids,
            relevance_scores=relevance_scores,
            graph_paths=graph_paths,
            entity_context=entity_context,
        )

    async def aretrieve(self, query: str, domain: str) -> RetrievalResult:
        """Async version for parallel retrieval across multiple agents."""
        return await asyncio.get_event_loop().run_in_executor(None, self.retrieve, query, domain)

    def _extract_entities_from_chunks(self, chunks: list[str]) -> list[str]:
        """
        Simple entity extraction: scan chunks for known entity IDs from KnowledgeGraph.
        Not an LLM call — just string matching against known node IDs.
        """
        known_entities = list(self._kg._graph.nodes())
        found: list[str] = []
        combined_text = " ".join(chunks).lower()
        for entity_id in known_entities:
            # Match on entity_id itself or a humanised form (replace underscores with spaces)
            if entity_id.lower() in combined_text or entity_id.replace("_", " ").lower() in combined_text:
                found.append(entity_id)
        return found

    def _build_graph_context(self, entity_ids: list[str]) -> dict[str, Any]:
        """
        For each entity, retrieve multi-hop graph paths and format as
        human-readable context strings.
        Returns dict: {entity_id: context_text}
        """
        context: dict[str, Any] = {}
        for eid in entity_ids:
            entity = self._kg.get_entity(eid)
            if entity is None:
                continue
            neighbors = self._kg.get_neighbors(eid)
            lines = [f"{eid} ({entity.get('type', 'unknown')}): {entity.get('description', '')}"]
            for neighbor_id, edge_attrs in neighbors:
                rel = edge_attrs.get("relation_type", "related_to")
                neighbor_entity = self._kg.get_entity(neighbor_id)
                neighbor_desc = neighbor_entity.get("description", "") if neighbor_entity else ""
                lines.append(f"  --[{rel}]--> {neighbor_id}: {neighbor_desc}")
            context[eid] = "\n".join(lines)
        return context
