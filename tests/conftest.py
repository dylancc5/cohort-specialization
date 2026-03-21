import pytest
import asyncio
import tempfile
from pathlib import Path

# ── Config fixtures ──────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def mock_config():
    """Minimal PipelineConfig with mock_mode=True and all 5 models."""
    from src.mh_research.config.loader import get_mock_config
    return get_mock_config()

@pytest.fixture(scope="session")
def consensus_config():
    from src.mh_research.config.models import ConsensusConfig
    return ConsensusConfig(threshold=0.80, max_rounds=5, stability_window=2)

# ── Data fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def sample_messages():
    """Sample ChatMessage list for model testing."""
    from src.mh_research.config.types import ChatMessage
    return [
        ChatMessage(role="system", content="You are a specialist analyst."),
        ChatMessage(role="user", content="Analyze this case."),
    ]

@pytest.fixture
def sample_dataset():
    """Sample FineTuneDataset for training tests."""
    from src.mh_research.config.types import FineTuneDataset
    return FineTuneDataset(
        name="test_dataset",
        domain="neuropsychology",
        examples=[{"prompt": "test", "completion": "result"}],
    )

@pytest.fixture(scope="session")
def sample_case():
    """Load the demo neuropsych case."""
    from src.mh_research.domains.neuropsychology import CaseLoader
    return CaseLoader().load_sample()

@pytest.fixture
def simple_case():
    from src.mh_research.config.types import DomainCase
    return DomainCase(
        case_id="TEST-SIMPLE",
        domain="neuropsychology",
        raw_input="45-year-old patient with TBI. WMI=92 PSI=88 VCI=118.",
        structured_data={"patient_age": 45, "test_scores": {"WMI": 92, "PSI": 88, "VCI": 118}},
    )

@pytest.fixture
def five_agent_drafts(simple_case):
    """Pre-built AgentDraft list representing consensus-ready outputs."""
    from src.mh_research.config.types import AgentDraft
    diagnosis = "Mild Neurocognitive Disorder (DSM-5 331.83) following mild TBI. WMI=92 (30th pct). PSI=88 (21st pct)."
    return [
        AgentDraft(
            agent_id=name,
            agent_role=role,
            round_number=1,
            content=diagnosis + f" [{name} analysis]",
            reasoning_trace=["1. Score review", "2. DSM-5 criteria", "3. Conclusion"],
            citations=["WMI=92", "PSI=88", "331.83"],
            confidence=conf,
        )
        for name, role, conf in [
            ("gpt4", "analytical_reasoner", 0.88),
            ("claude", "cautious_synthesizer", 0.82),
            ("gemini", "multimodal_integrator", 0.85),
            ("llama", "pattern_matcher", 0.80),
            ("mixtral", "ensemble_thinker", 0.84),
        ]
    ]

@pytest.fixture
def agent_votes(five_agent_drafts):
    from src.mh_research.config.types import AgentVote
    return [
        AgentVote(
            agent_id=d.agent_id,
            vote_weight=0.2,
            position="Mild NCD 331.83",
            confidence=d.confidence,
            supporting_arguments=["WMI deficit", "PSI deficit"],
            dissenting_arguments=[],
        )
        for d in five_agent_drafts
    ]

# ── RAG fixtures ──────────────────────────────────────────────────────────────

@pytest.fixture
def tmp_vector_store(tmp_path):
    """In-temp-dir VectorStore, pre-seeded with 3 synthetic docs."""
    from src.mh_research.rag import VectorStore
    from src.mh_research.config.models import RAGConfig
    vs = VectorStore(RAGConfig(), persist_dir=str(tmp_path / "chroma"))
    vs.add_documents(
        domain="neuropsychology",
        documents=[
            "Working memory deficits are common after mild TBI and measured by WAIS-IV WMI.",
            "Processing speed impairment following concussion correlates with PSI score.",
            "Mild Neurocognitive Disorder (DSM-5 331.83) is the appropriate diagnosis for post-TBI cognitive decline.",
        ],
        doc_ids=["seed-1", "seed-2", "seed-3"],
    )
    return vs

@pytest.fixture
def seeded_knowledge_graph():
    """KnowledgeGraph pre-seeded with neuropsychology base entities."""
    from src.mh_research.rag import KnowledgeGraph
    kg = KnowledgeGraph()
    kg.seed_neuropsychology_base()
    return kg

@pytest.fixture
def graph_rag(tmp_vector_store, seeded_knowledge_graph, mock_config):
    from src.mh_research.rag import GraphRAG
    return GraphRAG(tmp_vector_store, seeded_knowledge_graph, mock_config.rag)

# ── Agent fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def mock_registry(mock_config):
    from src.mh_research.models import ModelRegistry
    return ModelRegistry(mock_config)

@pytest.fixture
def mock_cohort(mock_config, mock_registry, graph_rag):
    from src.mh_research.agents import AgentCohort
    return AgentCohort.from_config(mock_config, mock_registry, graph_rag)

# ── Consensus fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def weight_tracker():
    from src.mh_research.consensus import WeightTracker
    return WeightTracker(["gpt4", "claude", "gemini", "llama", "mixtral"])

# ── Quality fixtures ──────────────────────────────────────────────────────────

@pytest.fixture
def tmp_audit_trail(tmp_path):
    from src.mh_research.quality import AuditTrail
    return AuditTrail(output_dir=str(tmp_path / "audit"))

# ── Async helper ──────────────────────────────────────────────────────────────

@pytest.fixture
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()
