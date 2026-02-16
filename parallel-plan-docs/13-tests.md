# Agent Task: Tests
**Wave 4 — Depends on: all previous modules (01–11). Run after Wave 3 completes.**

---

## Your Job

Implement the **full test suite** — pytest fixtures, unit tests for every core module, and an integration test that runs the complete pipeline end-to-end with mock clients. Zero API keys required to pass all tests.

---

## Project Context

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**All modules are fully built by the time this runs.**

**Test philosophy:**
- Unit tests: test one module in isolation, mock all dependencies
- Integration tests: test the full pipeline path with `MockLLMClient`
- No real API calls in any test — `mock_mode=True` throughout
- Tests must be fast (< 30 seconds total)

---

## Files to Create

### 1. `tests/conftest.py`

Shared pytest fixtures.

```python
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
```

### 2. `tests/unit/test_config.py`

```python
import pytest
from src.mh_research.config.models import (
    PipelineConfig, ConsensusConfig, ModelConfig, TrainingConfig, RAGConfig
)
from src.mh_research.config.loader import load_config, get_mock_config
from src.mh_research.config.types import AgentDraft, DomainCase, ConsensusResult

class TestConsensusConfig:
    def test_default_threshold(self):
        cfg = ConsensusConfig()
        assert cfg.threshold == 0.80

    def test_invalid_threshold_raises(self):
        with pytest.raises(Exception):
            ConsensusConfig(threshold=1.5)

    def test_zero_threshold_raises(self):
        with pytest.raises(Exception):
            ConsensusConfig(threshold=0.0)

class TestPipelineConfig:
    def test_mock_mode_default_true(self, mock_config):
        assert mock_config.mock_mode is True

    def test_all_five_models_present(self, mock_config):
        names = [m.name for m in mock_config.models]
        assert set(names) == {"gpt4", "claude", "gemini", "llama", "mixtral"}

    def test_roles_are_valid(self, mock_config):
        valid_roles = {"analytical_reasoner", "cautious_synthesizer",
                       "multimodal_integrator", "pattern_matcher", "ensemble_thinker"}
        for m in mock_config.models:
            assert m.role in valid_roles

class TestConfigLoader:
    def test_load_default_config(self):
        cfg = load_config()
        assert cfg.domain == "neuropsychology"
        assert cfg.mock_mode is True

    def test_get_mock_config(self):
        cfg = get_mock_config()
        assert cfg.mock_mode is True
        assert len(cfg.models) == 5

class TestAgentDraft:
    def test_position_hash_auto_computed(self):
        draft = AgentDraft(agent_id="gpt4", agent_role="analytical_reasoner",
                           round_number=1, content="Test diagnosis content here.")
        assert draft.position_hash != ""
        assert len(draft.position_hash) == 32  # MD5 hex

    def test_same_content_same_hash(self):
        content = "Mild NCD following TBI"
        d1 = AgentDraft(agent_id="a", agent_role="r", round_number=1, content=content)
        d2 = AgentDraft(agent_id="b", agent_role="r", round_number=1, content=content)
        assert d1.position_hash == d2.position_hash

    def test_different_content_different_hash(self):
        d1 = AgentDraft(agent_id="a", agent_role="r", round_number=1, content="Diagnosis A")
        d2 = AgentDraft(agent_id="a", agent_role="r", round_number=1, content="Diagnosis B")
        assert d1.position_hash != d2.position_hash

    def test_serialization(self):
        draft = AgentDraft(agent_id="gpt4", agent_role="analytical_reasoner",
                           round_number=1, content="Test.")
        d = draft.model_dump()
        assert "position_hash" in d
        assert "agent_id" in d
```

### 3. `tests/unit/test_weight_tracker.py`

```python
import pytest
from src.mh_research.consensus import WeightTracker

AGENTS = ["gpt4", "claude", "gemini", "llama", "mixtral"]

class TestWeightTracker:
    def test_initial_weights_equal(self):
        wt = WeightTracker(AGENTS)
        weights = wt.get_weights()
        assert len(weights) == 5
        values = list(weights.values())
        assert all(abs(v - values[0]) < 1e-6 for v in values)

    def test_weights_sum_to_one(self):
        wt = WeightTracker(AGENTS)
        assert abs(sum(wt.get_weights().values()) - 1.0) < 1e-6

    def test_update_shifts_weights(self):
        wt = WeightTracker(AGENTS)
        before = wt.get_weights()["gpt4"]
        wt.update("gpt4", accuracy_delta=0.5)
        after = wt.get_weights()["gpt4"]
        assert after > before

    def test_weights_still_sum_to_one_after_update(self):
        wt = WeightTracker(AGENTS)
        wt.update("gpt4", accuracy_delta=0.5)
        wt.update("claude", accuracy_delta=-0.3)
        assert abs(sum(wt.get_weights().values()) - 1.0) < 1e-6

    def test_unknown_agent_raises(self):
        wt = WeightTracker(AGENTS)
        with pytest.raises(ValueError):
            wt.update("unknown_model", accuracy_delta=0.1)

    def test_reset(self):
        wt = WeightTracker(AGENTS)
        wt.update("gpt4", accuracy_delta=1.0)
        wt.reset()
        weights = wt.get_weights()
        values = list(weights.values())
        assert all(abs(v - values[0]) < 1e-6 for v in values)

    def test_serialization_roundtrip(self):
        wt = WeightTracker(AGENTS)
        wt.update("gpt4", accuracy_delta=0.3)
        d = wt.to_dict()
        wt2 = WeightTracker.from_dict(d)
        assert abs(wt.get_weights()["gpt4"] - wt2.get_weights()["gpt4"]) < 1e-6
```

### 4. `tests/unit/test_consensus_engine.py`

```python
import pytest
import asyncio
from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import AgentDraft, DomainCase, AgentVote

class TestConsensusEngine:
    """
    Tests for ConsensusEngine using fully mocked debate components.
    The key behaviors to test:
    - Reaches consensus when agreement >= threshold
    - Escalates when max_rounds exceeded
    - Stability detection works correctly
    """

    @pytest.fixture
    def agreeing_drafts(self):
        """5 drafts with identical positions — should reach consensus in round 1."""
        diagnosis = "Mild NCD (DSM-5 331.83) following TBI."
        return [
            AgentDraft(agent_id=name, agent_role="analytical_reasoner",
                       round_number=1, content=diagnosis, confidence=0.88)
            for name in ["gpt4", "claude", "gemini", "llama", "mixtral"]
        ]

    @pytest.fixture
    def disagreeing_drafts(self):
        """5 drafts with different positions — will NOT reach consensus."""
        positions = [
            "Mild NCD following TBI.",
            "Major depressive disorder causing apparent cognitive impairment.",
            "Normal cognitive functioning within expected variation.",
            "Mild NCD following TBI with significant depression comorbidity.",
            "Post-concussive syndrome without formal NCD criteria met.",
        ]
        return [
            AgentDraft(agent_id=name, agent_role="analytical_reasoner",
                       round_number=1, content=pos, confidence=0.70)
            for name, pos in zip(["gpt4", "claude", "gemini", "llama", "mixtral"], positions)
        ]

    @pytest.mark.asyncio
    async def test_consensus_reached_when_all_agree(self, agreeing_drafts, simple_case,
                                                      consensus_config, weight_tracker):
        """When all agents agree from the start, consensus is reached in round 1."""
        from src.mh_research.consensus import ConsensusEngine, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase

        # Build mock agent clients
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        mock_clients = {
            name: MockLLMClient(ModelConfig(
                name=name, provider="openai", model_id="gpt-4o", role="analytical_reasoner"
            ))
            for name in ["gpt4", "claude", "gemini", "llama", "mixtral"]
        }

        collab = CollaborativePhase()
        adversarial = AdversarialPhase()

        # Use a mock controller client
        controller_client = mock_clients["gpt4"]
        debate = DebateRound(collab, adversarial, controller_client)
        vote_collector = VoteCollector(weight_tracker)
        engine = ConsensusEngine(consensus_config, weight_tracker, debate, vote_collector)

        result = await engine.run(agreeing_drafts, simple_case, mock_clients)

        assert result.reached is True
        assert result.agreement_score >= consensus_config.threshold
        assert result.rounds_taken >= 1
        assert not result.requires_escalation

    @pytest.mark.asyncio
    async def test_escalation_when_no_consensus(self, disagreeing_drafts, simple_case,
                                                 weight_tracker):
        """When agents can't agree in 2 rounds (using max_rounds=2), escalation is triggered."""
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import ConsensusEngine, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        # Use max_rounds=2 so this test runs fast
        tight_config = ConsensusConfig(threshold=0.99, max_rounds=2)

        mock_clients = {
            name: MockLLMClient(ModelConfig(
                name=name, provider="openai", model_id="gpt-4o", role="analytical_reasoner"
            ))
            for name in ["gpt4", "claude", "gemini", "llama", "mixtral"]
        }

        collab = CollaborativePhase()
        adversarial = AdversarialPhase()
        debate = DebateRound(collab, adversarial, mock_clients["gpt4"])
        vote_collector = VoteCollector(weight_tracker)
        engine = ConsensusEngine(tight_config, weight_tracker, debate, vote_collector)

        result = await engine.run(disagreeing_drafts, simple_case, mock_clients)

        assert result.requires_escalation is True
        assert result.rounds_taken == 2

    def test_stability_check_no_change(self, agreeing_drafts):
        """Stability check returns True when position hashes don't change."""
        from src.mh_research.consensus.consensus_engine import ConsensusEngine
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import WeightTracker, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        wt = WeightTracker(["gpt4", "claude", "gemini", "llama", "mixtral"])
        mock_client = MockLLMClient(ModelConfig(name="gpt4", provider="openai",
                                                 model_id="gpt-4o", role="analytical_reasoner"))
        engine = ConsensusEngine(
            ConsensusConfig(),
            wt,
            DebateRound(CollaborativePhase(), AdversarialPhase(), mock_client),
            VoteCollector(wt),
        )

        # Build fake history with same hashes as current drafts
        history = [{"drafts": [{"agent_id": d.agent_id, "position_hash": d.position_hash}
                                for d in agreeing_drafts]}]
        stable = engine._check_stability(agreeing_drafts, history)
        assert stable is True

    def test_stability_check_with_change(self, agreeing_drafts):
        """Stability check returns False when position changes."""
        from src.mh_research.consensus.consensus_engine import ConsensusEngine
        from src.mh_research.config.models import ConsensusConfig
        from src.mh_research.consensus import WeightTracker, VoteCollector
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.models.mock import MockLLMClient
        from src.mh_research.config.models import ModelConfig

        wt = WeightTracker(["gpt4", "claude", "gemini", "llama", "mixtral"])
        mock_client = MockLLMClient(ModelConfig(name="gpt4", provider="openai",
                                                 model_id="gpt-4o", role="analytical_reasoner"))
        engine = ConsensusEngine(
            ConsensusConfig(),
            wt,
            DebateRound(CollaborativePhase(), AdversarialPhase(), mock_client),
            VoteCollector(wt),
        )

        # History has different hashes than current
        history = [{"drafts": [{"agent_id": d.agent_id, "position_hash": "old_hash_" + d.agent_id}
                                for d in agreeing_drafts]}]
        stable = engine._check_stability(agreeing_drafts, history)
        assert stable is False
```

### 5. `tests/unit/test_knowledge_graph.py`

```python
import pytest
from src.mh_research.rag import KnowledgeGraph

class TestKnowledgeGraph:
    def test_add_entity(self):
        kg = KnowledgeGraph()
        kg.add_entity("mild_TBI", "diagnosis", "Mild traumatic brain injury", "neuropsychology")
        assert kg.node_count() == 1
        entity = kg.get_entity("mild_TBI")
        assert entity is not None
        assert entity["type"] == "diagnosis"

    def test_add_relation(self):
        kg = KnowledgeGraph()
        kg.add_entity("mild_TBI", "diagnosis", "TBI", "neuropsychology")
        kg.add_entity("mild_NCD", "diagnosis", "Mild NCD", "neuropsychology")
        kg.add_relation("mild_TBI", "mild_NCD", "causes")
        assert kg.edge_count() == 1

    def test_multi_hop_query(self):
        kg = KnowledgeGraph()
        kg.add_entity("A", "diagnosis", "A", "test")
        kg.add_entity("B", "symptom", "B", "test")
        kg.add_entity("C", "test", "C", "test")
        kg.add_relation("A", "B", "indicates")
        kg.add_relation("B", "C", "measured_by")
        paths = kg.multi_hop_query("A", max_hops=2)
        assert len(paths) >= 1
        assert any("B" in p for p in paths)

    def test_seed_neuropsychology_base(self):
        kg = KnowledgeGraph()
        kg.seed_neuropsychology_base()
        assert kg.node_count() >= 10
        assert kg.edge_count() >= 8
        # Key entities must be present
        assert kg.get_entity("mild_TBI") is not None
        assert kg.get_entity("mild_neurocognitive_disorder") is not None

    def test_graphml_roundtrip(self, tmp_path):
        kg = KnowledgeGraph()
        kg.seed_neuropsychology_base()
        path = tmp_path / "test_graph.graphml"
        kg.save_graphml(str(path))
        kg2 = KnowledgeGraph()
        kg2.load_graphml(str(path))
        assert kg2.node_count() == kg.node_count()
        assert kg2.edge_count() == kg.edge_count()

    def test_missing_entity_returns_none(self):
        kg = KnowledgeGraph()
        assert kg.get_entity("nonexistent") is None

    def test_multi_hop_query_missing_start_returns_empty(self):
        kg = KnowledgeGraph()
        kg.seed_neuropsychology_base()
        result = kg.multi_hop_query("DOES_NOT_EXIST", max_hops=2)
        assert result == []
```

### 6. `tests/unit/test_vector_store.py`

```python
import pytest
from src.mh_research.rag import VectorStore
from src.mh_research.config.models import RAGConfig

class TestVectorStore:
    def test_add_and_query(self, tmp_path):
        vs = VectorStore(RAGConfig(), persist_dir=str(tmp_path / "chroma"))
        vs.add_documents(
            domain="neuropsychology",
            documents=["TBI working memory deficit WMI=92.", "Depression PHQ-9=11."],
            doc_ids=["d1", "d2"],
        )
        docs, ids, scores = vs.query("neuropsychology", "working memory TBI", top_k=1)
        assert len(docs) == 1
        assert "TBI" in docs[0] or "memory" in docs[0]

    def test_count(self, tmp_path):
        vs = VectorStore(RAGConfig(), persist_dir=str(tmp_path / "chroma"))
        assert vs.count("neuropsychology") == 0
        vs.add_documents("neuropsychology", ["doc one", "doc two"], ["x1", "x2"])
        assert vs.count("neuropsychology") == 2

    def test_empty_query_returns_empty(self, tmp_path):
        vs = VectorStore(RAGConfig(), persist_dir=str(tmp_path / "chroma"))
        docs, ids, scores = vs.query("neuropsychology", "anything", top_k=5)
        assert docs == []

    def test_delete_collection(self, tmp_path):
        vs = VectorStore(RAGConfig(), persist_dir=str(tmp_path / "chroma"))
        vs.add_documents("neuropsychology", ["doc"], ["d1"])
        vs.delete_collection("neuropsychology")
        assert vs.count("neuropsychology") == 0

    def test_duplicate_ids_skipped(self, tmp_path):
        vs = VectorStore(RAGConfig(), persist_dir=str(tmp_path / "chroma"))
        vs.add_documents("neuropsychology", ["doc one"], ["same-id"])
        vs.add_documents("neuropsychology", ["doc two"], ["same-id"])  # should not crash
        assert vs.count("neuropsychology") == 1
```

### 7. `tests/unit/test_metrics.py`

```python
import pytest
from src.mh_research.config.types import PipelineOutput, AgentDraft, ConsensusResult, AgentVote
from src.mh_research.evaluation.metrics import (
    diagnostic_accuracy, report_completeness, hallucination_rate,
    guideline_adherence, consensus_stability, compute_all_metrics
)

@pytest.fixture
def sample_output(five_agent_drafts, agent_votes):
    from src.mh_research.config.types import ConsensusResult
    consensus = ConsensusResult(
        reached=True, agreement_score=0.87, rounds_taken=2, stability_score=0.8,
        final_draft=five_agent_drafts[0], all_votes=agent_votes, requires_escalation=False,
    )
    return PipelineOutput(
        case_id="TEST-001",
        domain="neuropsychology",
        report={
            "referral_reason": {"content": "Post-TBI evaluation referred by neurologist. " * 5},
            "background_history": {"content": "45yo attorney, 8 months post mild TBI. " * 5},
            "behavioral_observations": {"content": "Cooperative, punctual, mild word-finding. " * 5},
            "tests_administered": {"content": "WAIS-IV WMS-IV TMT BNT verbal fluency. " * 3},
            "cognitive_functioning": {"content": "WMI=92 (30th pct) PSI=88 (21st pct) FSIQ=108. " * 4},
            "memory_functioning": {"content": "AMI=95 VMI=98 average range. " * 5},
            "language_functioning": {"content": "BNT 52/60 mild anomia. " * 6},
            "attention_executive": {"content": "TMT-B 82s 16th pct mild slowing. " * 5},
            "emotional_behavioral": {"content": "PHQ-9=11 moderate depression PCL-5=28. " * 5},
            "diagnostic_impressions": {"content": "Mild NCD DSM-5 331.83 following TBI. " * 5},
            "recommendations": {"content": "Cognitive rehab sleep eval follow-up 3 months. " * 5},
            "dsm5_codes": ["331.83"],
            "primary_diagnosis": "Mild NCD following TBI",
        },
        consensus=consensus,
        confidence=0.85,
    )

REQUIRED_SECTIONS = [
    "referral_reason", "background_history", "behavioral_observations",
    "tests_administered", "cognitive_functioning", "memory_functioning",
    "language_functioning", "attention_executive", "emotional_behavioral",
    "diagnostic_impressions", "recommendations"
]

class TestMetrics:
    def test_diagnostic_accuracy_exact_match(self, sample_output):
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD following TBI", "category": "neurocognitive"}
        score = diagnostic_accuracy(sample_output, gt)
        assert score == 1.0

    def test_diagnostic_accuracy_wrong_category(self, sample_output):
        gt = {"dsm5_code": "296.22", "diagnosis": "MDD", "category": "psychiatric"}
        score = diagnostic_accuracy(sample_output, gt)
        assert score == 0.0

    def test_report_completeness_all_sections(self, sample_output):
        score = report_completeness(sample_output, REQUIRED_SECTIONS)
        assert score == 1.0

    def test_report_completeness_missing_section(self, sample_output):
        report_copy = dict(sample_output.report)
        del report_copy["recommendations"]
        output2 = sample_output.model_copy(update={"report": report_copy})
        score = report_completeness(output2, REQUIRED_SECTIONS)
        assert score < 1.0

    def test_hallucination_rate_no_fabrications(self, sample_output):
        # All cited scores are real
        reference = {"test_scores": {"WMI": 92, "PSI": 88, "FSIQ": 108, "AMI": 95, "VMI": 98}}
        rate = hallucination_rate(sample_output, reference)
        assert rate == 0.0

    def test_consensus_stability(self, sample_output):
        score = consensus_stability(sample_output)
        assert 0.0 <= score <= 1.0
        assert score == sample_output.consensus.stability_score

    def test_compute_all_metrics(self, sample_output):
        gt = {"dsm5_code": "331.83", "diagnosis": "Mild NCD", "category": "neurocognitive"}
        result = compute_all_metrics(sample_output, gt, REQUIRED_SECTIONS)
        assert 0 <= result.diagnostic_accuracy <= 1
        assert 0 <= result.report_completeness <= 1
        assert 0 <= result.overall_score <= 1
```

### 8. `tests/integration/test_full_pipeline_mock.py`

The most important integration test — end-to-end with zero API keys.

```python
import pytest
import asyncio

@pytest.mark.asyncio
async def test_full_pipeline_mock_end_to_end(sample_case, mock_config):
    """
    Complete end-to-end pipeline run with mock clients.
    Verifies: agents draft → debate → consensus → report → output.
    Zero API keys required.
    """
    from src.mh_research.orchestration import PipelineRunner

    runner = PipelineRunner.from_config(mock_config)
    output = await runner.run(sample_case)

    # Basic output structure
    assert output.case_id == sample_case.case_id
    assert output.domain == "neuropsychology"
    assert output.confidence > 0.0
    assert output.processing_time_ms > 0.0

    # Consensus result
    assert output.consensus is not None
    assert output.consensus.rounds_taken >= 1
    assert output.consensus.rounds_taken <= mock_config.consensus.max_rounds
    assert 0.0 <= output.consensus.agreement_score <= 1.0

    # Report structure
    assert isinstance(output.report, dict)

    # Either consensus reached or escalated — must be one
    assert output.consensus.reached or output.consensus.requires_escalation

    print(f"\nPipeline output:")
    print(f"  Case: {output.case_id}")
    print(f"  Confidence: {output.confidence:.2f}")
    print(f"  Consensus: {'reached' if output.consensus.reached else 'escalated'}")
    print(f"  Agreement: {output.consensus.agreement_score:.1%}")
    print(f"  Rounds: {output.consensus.rounds_taken}")

@pytest.mark.asyncio
async def test_audit_trail_populated(sample_case, mock_config, tmp_path):
    """Audit trail must contain events after a pipeline run."""
    from src.mh_research.orchestration import PipelineRunner
    from src.mh_research.quality import AuditTrail

    runner = PipelineRunner.from_config(mock_config)
    # Override audit trail to use tmp_path
    runner._audit = AuditTrail(output_dir=str(tmp_path / "audit"))
    output = await runner.run(sample_case)

    events = runner._audit.replay(sample_case.case_id)
    assert len(events) >= 3  # at least: case_start, drafting_start, report_generated

    event_types = [e.event_type for e in events]
    assert "case_start" in event_types
    assert "report_generated" in event_types

@pytest.mark.asyncio
async def test_parallel_drafting(mock_cohort, sample_case):
    """All 5 agents produce drafts in parallel with non-empty content."""
    drafts = await mock_cohort.parallel_draft(sample_case)
    assert len(drafts) == 5
    for draft in drafts:
        assert len(draft.content) > 20, f"Draft from {draft.agent_id} too short"
        assert draft.position_hash != ""
        assert 0.0 <= draft.confidence <= 1.0

@pytest.mark.asyncio
async def test_rag_retrieval_returns_results(graph_rag, sample_case):
    """GraphRAG retrieves chunks for a neuropsychology query."""
    result = graph_rag.retrieve("TBI working memory deficit", "neuropsychology")
    assert len(result.chunks) >= 1

def test_report_formatter_validates_complete_report():
    """ReportFormatter accepts a complete NeuropsychReport."""
    from src.mh_research.quality import ReportFormatter
    from src.mh_research.domains.neuropsychology import NeuropsychologyDomain

    formatter = ReportFormatter(NeuropsychologyDomain())
    # Build minimal valid report text with all 11 sections
    text = "\n\n".join([
        f"REASON FOR REFERRAL\n{'Post-TBI evaluation. ' * 10}",
        f"BACKGROUND AND HISTORY\n{'45yo attorney. ' * 10}",
        f"BEHAVIORAL OBSERVATIONS\n{'Cooperative. ' * 10}",
        f"TESTS ADMINISTERED\n{'WAIS-IV WMS-IV. ' * 8}",
        f"COGNITIVE FUNCTIONING\n{'WMI=92 PSI=88 FSIQ=108. ' * 6}",
        f"MEMORY FUNCTIONING\n{'AMI=95 VMI=98. ' * 8}",
        f"LANGUAGE FUNCTIONING\n{'BNT 52/60. ' * 8}",
        f"ATTENTION AND EXECUTIVE FUNCTIONING\n{'TMT-B 82s. ' * 8}",
        f"EMOTIONAL AND BEHAVIORAL FUNCTIONING\n{'PHQ-9=11. ' * 8}",
        f"DIAGNOSTIC IMPRESSIONS\n{'Mild NCD DSM-5 331.83. ' * 6}",
        f"RECOMMENDATIONS\n{'Cognitive rehab. ' * 8}",
    ])
    report = formatter.validate_and_format(text, case_id="TEST-001")
    assert isinstance(report, dict)
```

---

## Running the Tests

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research

# All tests (no API keys needed)
pytest tests/ -v

# Unit tests only (fastest)
pytest tests/unit/ -v

# Integration tests
pytest tests/integration/ -v

# With coverage
pytest tests/ --cov=src/mh_research --cov-report=term-missing
```

All tests must pass with `pytest tests/ -v` in under 60 seconds.
