#!/usr/bin/env python3
"""
Seed the RAG knowledge base from a corpus directory.

Usage:
    python scripts/seed_rag.py --corpus data/raw/neuropsychology/
    python scripts/seed_rag.py --demo   # seed with built-in synthetic documents
"""
import asyncio, sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--corpus", default=None, help="Directory of raw documents to ingest")
@click.option("--config", default="configs/default.yaml")
@click.option("--demo", is_flag=True, help="Seed with built-in synthetic demo documents")
@click.option("--domain", default="neuropsychology")
def main(corpus, config, demo, domain):
    asyncio.run(_run(corpus, config, demo, domain))

async def _run(corpus_path, config_path, demo, domain):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.training import RAGSeeder
    from src.mh_research.rag import VectorStore, KnowledgeGraph, DocumentProcessor
    from src.mh_research.config.models import RAGConfig

    configure_logging()
    cfg = load_config(config_path)
    rag_cfg = cfg.rag
    vs = VectorStore(rag_cfg, persist_dir="data/processed/chroma")
    kg = KnowledgeGraph()
    seeder = RAGSeeder(vs, kg, mock_mode=demo)

    if demo:
        seeder.seed_synthetic_demo(domain)
        print(f"Demo seed complete. Documents: {vs.count(domain)}, Graph nodes: {kg.node_count()}")
    elif corpus_path:
        processor = DocumentProcessor(rag_cfg)
        chunks = processor.process_directory(corpus_path)
        docs = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]
        result = await seeder.seed(domain, docs, ids)
        print(f"Seeding complete: {result.documents_added} docs, {result.entities_added} entities")
    else:
        print("Specify --corpus <dir> or --demo")

if __name__ == "__main__":
    main()
