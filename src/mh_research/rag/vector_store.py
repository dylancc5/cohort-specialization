"""ChromaDB-backed vector store for semantic document retrieval."""

from __future__ import annotations

import structlog

from src.mh_research.config.models import RAGConfig

logger = structlog.get_logger(__name__)


class VectorStore:
    """
    ChromaDB-backed vector store for semantic document retrieval.
    Collections are namespaced by domain to prevent cross-domain contamination.
    """

    def __init__(self, config: RAGConfig, persist_dir: str = "data/processed/chroma"):
        import chromadb
        from chromadb.utils import embedding_functions

        self._config = config
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.embedding_model
        )
        self._collections: dict[str, any] = {}

    def _get_collection(self, domain: str):
        """Get or create a collection for the given domain."""
        name = f"{self._config.collection_prefix}_{domain}"
        if name not in self._collections:
            self._collections[name] = self._client.get_or_create_collection(
                name=name,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[name]

    def add_documents(
        self,
        domain: str,
        documents: list[str],
        doc_ids: list[str],
        metadatas: list[dict] | None = None,
    ) -> None:
        """Add documents to the domain collection. Skips duplicates."""
        collection = self._get_collection(domain)
        # Filter out IDs already in the collection
        existing = set(collection.get(ids=doc_ids)["ids"])
        provided_metas = metadatas or [None] * len(documents)
        # ChromaDB requires non-empty metadata dicts; use a sentinel if none provided
        safe_metas = [m if m else {"_placeholder": "true"} for m in provided_metas]
        new_pairs = [
            (doc, doc_id, meta)
            for doc, doc_id, meta in zip(documents, doc_ids, safe_metas)
            if doc_id not in existing
        ]
        if not new_pairs:
            logger.debug("all documents already in collection", domain=domain)
            return
        new_docs, new_ids, new_metas = zip(*new_pairs)
        collection.add(
            documents=list(new_docs),
            ids=list(new_ids),
            metadatas=list(new_metas),
        )
        logger.info("added documents", domain=domain, count=len(new_ids))

    def query(
        self,
        domain: str,
        query_text: str,
        top_k: int | None = None,
    ) -> tuple[list[str], list[str], list[float]]:
        """
        Query the domain collection for similar documents.
        Returns (documents, doc_ids, distances) sorted by relevance (ascending distance).
        """
        collection = self._get_collection(domain)
        n = top_k if top_k is not None else self._config.top_k
        count = collection.count()
        if count == 0:
            return [], [], []
        n = min(n, count)
        results = collection.query(query_texts=[query_text], n_results=n)
        docs = results["documents"][0]
        ids = results["ids"][0]
        distances = results["distances"][0]
        return docs, ids, distances

    def delete_collection(self, domain: str) -> None:
        """Delete a domain collection. Used in tests."""
        name = f"{self._config.collection_prefix}_{domain}"
        try:
            self._client.delete_collection(name=name)
            self._collections.pop(name, None)
            logger.info("deleted collection", name=name)
        except Exception as e:
            logger.warning("failed to delete collection", name=name, error=str(e))

    def count(self, domain: str) -> int:
        """Return number of documents in a domain collection."""
        return self._get_collection(domain).count()
