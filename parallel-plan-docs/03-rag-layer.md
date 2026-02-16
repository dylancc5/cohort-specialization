# Agent Task: RAG Layer
**Wave 2 — Depends on: 01 (config + types). Run after Wave 1 completes.**

---

## Your Job

Implement the **RAG (Retrieval-Augmented Generation) layer** for the `mh-agentic-research` pipeline. This includes a ChromaDB-backed vector store, a NetworkX-backed clinical knowledge graph, a hybrid GraphRAG retriever that combines both, and supporting utilities for document processing and query refinement.

---

## Project Context

**What this project is:** A multi-agent neuropsychology pipeline where 5 specialist LLMs each retrieve relevant clinical knowledge before generating their case analyses. The RAG layer provides each agent with:
1. Semantically similar document chunks (vector search)
2. Connected entity relationships from a clinical knowledge graph (graph traversal)

**The Graph RAG architecture:**
- Nodes: clinical entities (diagnoses, symptoms, tests, medications, syndromes)
- Edges: causal, diagnostic, co-occurrence, and differentiating relationships
- Multi-hop traversal: vector similarity finds seed entities → graph expansion retrieves connected context

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

**What's already done:** Directory structure, YAML configs, empty `__init__.py` files.

---

## Dependencies (these modules will exist when this runs)

```python
# From doc 01 — config and types
from src.mh_research.config.models import PipelineConfig, RAGConfig
from src.mh_research.config.types import RetrievalResult, DomainCase
```

---

## Files to Create

### 1. `src/mh_research/rag/vector_store.py`

ChromaDB-backed vector store.

```python
class VectorStore:
    """
    ChromaDB-backed vector store for semantic document retrieval.
    Collections are namespaced by domain to prevent cross-domain contamination.
    """

    def __init__(self, config: RAGConfig, persist_dir: str = "data/processed/chroma"):
        """
        Initialize ChromaDB client (persistent, local).
        Use sentence-transformers for embeddings via chromadb's embedding functions.
        """
        import chromadb
        from chromadb.utils import embedding_functions
        self._config = config
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._ef = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.embedding_model  # default: "all-MiniLM-L6-v2"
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

    def delete_collection(self, domain: str) -> None:
        """Delete a domain collection. Used in tests."""

    def count(self, domain: str) -> int:
        """Return number of documents in a domain collection."""
```

### 2. `src/mh_research/rag/knowledge_graph.py`

NetworkX-backed clinical knowledge graph.

```python
class KnowledgeGraph:
    """
    Directed knowledge graph for clinical entity relationships.
    Uses NetworkX DiGraph internally; abstracted for future Neo4j swap.

    Node attributes: {type, description, domain, confidence}
    Edge attributes: {relation_type, weight, source_doc, confidence}
    """

    RELATION_TYPES = [
        "causes",           # A causes B
        "indicates",        # symptom A indicates condition B
        "differentiates",   # finding A differentiates between B and C
        "comorbid_with",    # A commonly co-occurs with B
        "measured_by",      # condition A measured by test B
        "treated_by",       # condition A treated by intervention B
        "excludes",         # A rules out B
        "subtype_of",       # A is a subtype of B
    ]

    def __init__(self):
        import networkx as nx
        self._graph = nx.DiGraph()

    def add_entity(
        self,
        entity_id: str,
        entity_type: str,           # "diagnosis", "symptom", "test", "medication", "syndrome"
        description: str,
        domain: str,
        confidence: float = 1.0,
    ) -> None:
        """Add a node to the graph."""

    def add_relation(
        self,
        source_id: str,
        target_id: str,
        relation_type: str,
        weight: float = 1.0,
        source_doc: str = "",
        confidence: float = 1.0,
    ) -> None:
        """Add a directed edge between two entities."""

    def multi_hop_query(
        self,
        start_entity_id: str,
        max_hops: int = 2,
        relation_filter: list[str] | None = None,
    ) -> list[list[str]]:
        """
        Return all paths from start_entity_id up to max_hops.
        Each path is a list of entity IDs.
        If relation_filter provided, only traverse edges of those types.
        """

    def get_entity(self, entity_id: str) -> dict | None:
        """Return node attributes for an entity_id, or None if not found."""

    def get_neighbors(
        self,
        entity_id: str,
        relation_type: str | None = None,
    ) -> list[tuple[str, dict]]:
        """Return (neighbor_id, edge_attrs) for all outgoing neighbors."""

    def find_entities_by_type(self, entity_type: str) -> list[str]:
        """Return all entity IDs of the given type."""

    def save_graphml(self, path: str | Path) -> None:
        """Persist graph to GraphML format."""

    def load_graphml(self, path: str | Path) -> None:
        """Load graph from GraphML file."""

    def node_count(self) -> int: ...
    def edge_count(self) -> int: ...

    def seed_neuropsychology_base(self) -> None:
        """
        Seed a minimal clinical knowledge graph for neuropsychology.
        Adds core entities and relationships for the demo case.
        This is called during demo mode to populate the graph without a real corpus.

        Must add at minimum:
        - Entities: mild_TBI, mild_neurocognitive_disorder, major_neurocognitive_disorder,
          depression, PTSD, sleep_disruption, WAIS_IV, WMS_IV, working_memory_deficit,
          processing_speed_deficit, verbal_ability_preserved, post_concussion_syndrome
        - Relations covering: TBI→mild_neurocognitive_disorder (causes),
          depression→working_memory (comorbid), WAIS_IV→WMI (measured_by), etc.
        """
```

### 3. `src/mh_research/rag/graph_rag.py`

Hybrid retriever combining vector search + graph traversal.

```python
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

    async def aretrieve(self, query: str, domain: str) -> RetrievalResult:
        """Async version for parallel retrieval across multiple agents."""

    def _extract_entities_from_chunks(self, chunks: list[str]) -> list[str]:
        """
        Simple entity extraction: scan chunks for known entity IDs from KnowledgeGraph.
        Not an LLM call — just string matching against known node IDs.
        """

    def _build_graph_context(self, entity_ids: list[str]) -> dict[str, Any]:
        """
        For each entity, retrieve multi-hop graph paths and format as
        human-readable context strings.
        Returns dict: {entity_id: context_text}
        """
```

### 4. `src/mh_research/rag/document_processor.py`

Ingest raw documents into the vector store.

```python
class DocumentProcessor:
    """
    Process raw documents (text, PDF, HTML) into chunks suitable for embedding.
    Uses LlamaIndex for document loading and chunking.
    """

    def __init__(self, config: RAGConfig):
        self._config = config

    def process_text(self, text: str, doc_id: str, metadata: dict | None = None) -> list[ProcessedChunk]:
        """Split a text string into chunks."""

    def process_file(self, file_path: str | Path) -> list[ProcessedChunk]:
        """Load and chunk a file (txt, pdf, md supported)."""

    def process_directory(self, dir_path: str | Path) -> list[ProcessedChunk]:
        """Process all supported files in a directory."""

    def ingest_to_store(
        self,
        chunks: list[ProcessedChunk],
        vector_store: VectorStore,
        domain: str,
    ) -> int:
        """Add chunks to VectorStore. Returns count added."""

@dataclass
class ProcessedChunk:
    chunk_id: str
    text: str
    source_file: str
    metadata: dict
    token_estimate: int  # approximate token count
```

### 5. `src/mh_research/rag/query_refiner.py`

Single-turn query expansion using LiteLLM.

```python
class QueryRefiner:
    """
    Expand a clinical query into multiple refined sub-queries for better recall.
    Uses a single LLM call (not multi-turn) — multi-turn is a future enhancement.
    """

    def __init__(self, model_id: str = "gpt-4o-mini", mock_mode: bool = True):
        self._model_id = model_id
        self._mock_mode = mock_mode

    async def refine(self, query: str, domain: str, n_variants: int = 3) -> list[str]:
        """
        Return n_variants refined versions of the query.
        In mock_mode, return simple rule-based expansions without LLM call.
        """
        if self._mock_mode:
            return self._mock_expand(query, n_variants)
        # real: call litellm with a prompt that generates n_variants queries

    def _mock_expand(self, query: str, n: int) -> list[str]:
        """Rule-based expansion: add clinical synonyms, expand abbreviations."""
```

### 6. `src/mh_research/rag/evaluator.py`

Multi-agent RAG quality scoring.

```python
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
        ...

@dataclass
class RAGEvalScore:
    relevance: float        # 0–1
    completeness: float     # 0–1
    faithfulness: float     # 0–1
    overall: float          # weighted average

    @property
    def passes_threshold(self) -> bool:
        return self.overall >= 0.6
```

---

## `src/mh_research/rag/__init__.py`

Export: `VectorStore`, `KnowledgeGraph`, `GraphRAG`, `DocumentProcessor`, `QueryRefiner`, `RAGEvaluator`

---

## Implementation Rules

1. **ChromaDB** is already installed. Use `chromadb.PersistentClient` (not in-memory) so data survives restarts.
2. **sentence-transformers** handles embeddings — import via `chromadb.utils.embedding_functions`.
3. **NetworkX** for graph — import as `import networkx as nx`.
4. `GraphRAG.retrieve()` must work even when VectorStore is empty (return empty `RetrievalResult`).
5. `KnowledgeGraph.seed_neuropsychology_base()` is critical for the demo — must populate enough nodes/edges that the TBI sample case retrieves meaningful graph context.
6. All graph operations must handle missing nodes gracefully (don't crash on unknown entity IDs).
7. Use `structlog` for logging, not `print`.

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.config.models import RAGConfig
from src.mh_research.config.types import RetrievalResult
from src.mh_research.rag import VectorStore, KnowledgeGraph, GraphRAG

config = RAGConfig()

# VectorStore
vs = VectorStore(config, persist_dir='/tmp/test_chroma')
vs.add_documents(
    domain='neuropsychology',
    documents=[
        'Working memory deficits are common after mild TBI and measured by WAIS-IV WMI.',
        'Processing speed impairment following concussion correlates with PSI score.',
        'Depression confounds neuropsychological test performance especially WMI.',
    ],
    doc_ids=['doc1', 'doc2', 'doc3'],
)
docs, ids, scores = vs.query('neuropsychology', 'TBI working memory', top_k=2)
assert len(docs) == 2
print('Vector query result:', docs[0][:60])

# KnowledgeGraph
kg = KnowledgeGraph()
kg.seed_neuropsychology_base()
assert kg.node_count() >= 10
assert kg.edge_count() >= 8

paths = kg.multi_hop_query('mild_TBI', max_hops=2)
assert len(paths) > 0
print('Graph paths from mild_TBI:', paths[:3])

# GraphRAG
vs.add_documents('neuropsychology', ['mild_TBI is a common cause of neurocognitive deficits.'], ['doc4'])
grag = GraphRAG(vs, kg, config)
result = grag.retrieve('TBI cognitive deficits', 'neuropsychology')
assert isinstance(result, RetrievalResult)
assert len(result.chunks) > 0
print('GraphRAG result chunks:', len(result.chunks))

# Empty store doesn't crash
vs2 = VectorStore(config, persist_dir='/tmp/test_chroma_empty')
result2 = GraphRAG(vs2, kg, config).retrieve('TBI', 'neuropsychology')
assert result2.chunks == []

vs.delete_collection('neuropsychology')
print('ALL CHECKS PASSED')
"
```
