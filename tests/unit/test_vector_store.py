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
