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
