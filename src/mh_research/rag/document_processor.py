"""Document processor: ingest raw documents into the vector store."""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from src.mh_research.config.models import RAGConfig
from src.mh_research.rag.vector_store import VectorStore

logger = structlog.get_logger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


@dataclass
class ProcessedChunk:
    chunk_id: str
    text: str
    source_file: str
    metadata: dict
    token_estimate: int


class DocumentProcessor:
    """
    Process raw documents (text, PDF, HTML) into chunks suitable for embedding.
    Uses LlamaIndex for document loading and chunking.
    """

    def __init__(self, config: RAGConfig):
        self._config = config

    def process_text(
        self,
        text: str,
        doc_id: str,
        metadata: dict | None = None,
    ) -> list[ProcessedChunk]:
        """Split a text string into chunks."""
        from llama_index.core.node_parser import SentenceSplitter

        splitter = SentenceSplitter(
            chunk_size=self._config.chunk_size,
            chunk_overlap=self._config.chunk_overlap,
        )
        chunks = splitter.split_text(text)
        meta = metadata or {}
        result = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_chunk_{i}"
            result.append(
                ProcessedChunk(
                    chunk_id=chunk_id,
                    text=chunk,
                    source_file=meta.get("source_file", doc_id),
                    metadata={**meta, "chunk_index": i, "doc_id": doc_id},
                    token_estimate=len(chunk.split()),
                )
            )
        logger.debug("processed text", doc_id=doc_id, chunks=len(result))
        return result

    def process_file(self, file_path: str | Path) -> list[ProcessedChunk]:
        """Load and chunk a file (txt, pdf, md supported)."""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        suffix = path.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file extension: {suffix}")

        if suffix == ".pdf":
            from llama_index.core import SimpleDirectoryReader
            docs = SimpleDirectoryReader(input_files=[str(path)]).load_data()
            text = "\n\n".join(d.text for d in docs)
        else:
            text = path.read_text(encoding="utf-8")

        doc_id = hashlib.md5(str(path).encode()).hexdigest()[:12]
        return self.process_text(text, doc_id=doc_id, metadata={"source_file": str(path)})

    def process_directory(self, dir_path: str | Path) -> list[ProcessedChunk]:
        """Process all supported files in a directory."""
        directory = Path(dir_path)
        chunks: list[ProcessedChunk] = []
        for file in sorted(directory.rglob("*")):
            if file.suffix.lower() in SUPPORTED_EXTENSIONS:
                try:
                    chunks.extend(self.process_file(file))
                except Exception as e:
                    logger.warning("failed to process file", path=str(file), error=str(e))
        logger.info("processed directory", path=str(dir_path), total_chunks=len(chunks))
        return chunks

    def ingest_to_store(
        self,
        chunks: list[ProcessedChunk],
        vector_store: VectorStore,
        domain: str,
    ) -> int:
        """Add chunks to VectorStore. Returns count added."""
        if not chunks:
            return 0
        before = vector_store.count(domain)
        vector_store.add_documents(
            domain=domain,
            documents=[c.text for c in chunks],
            doc_ids=[c.chunk_id for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        after = vector_store.count(domain)
        added = after - before
        logger.info("ingested chunks", domain=domain, added=added)
        return added
