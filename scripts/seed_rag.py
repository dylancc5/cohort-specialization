#!/usr/bin/env python3
"""
Seed the RAG knowledge base from a corpus directory.

Usage:
    python scripts/seed_rag.py --corpus data/raw/          # direct ingestion (free)
    python scripts/seed_rag.py --corpus data/raw/ --curate # LLM-curated (COSTS MONEY)
    python scripts/seed_rag.py --demo                      # built-in synthetic docs

Curation was previously implied by passing --corpus, with no warning: RAGSeeder's
mock_mode was wired to the --demo flag, so ingesting a corpus silently ran the
searcher/evaluator/curator loop -- two LLM calls per document per iteration, which
for 731 documents over 3 iterations is ~4,400 billable calls nobody asked for.
Curation is now opt-in and prints its call count before starting.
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
@click.option("--curate/--no-curate", default=False, show_default=True,
              help="Run the LLM searcher/evaluator/curator loop. Costs money.")
@click.option("--yes", is_flag=True, help="Skip the confirmation prompt for --curate")
def main(corpus, config, demo, domain, curate, yes):
    asyncio.run(_run(corpus, config, demo, domain, curate, yes))

async def _run(corpus_path, config_path, demo, domain, curate=False, yes=False):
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
    # mock_mode=True here means "add documents directly, no LLM calls". It is the
    # right default for ingesting a corpus you have already curated by hand.
    seeder = RAGSeeder(vs, kg, mock_mode=not curate)

    if demo:
        seeder.seed_synthetic_demo(domain)
        print(f"Demo seed complete. Documents: {vs.count(domain)}, Graph nodes: {kg.node_count()}")
    elif corpus_path:
        processor = DocumentProcessor(rag_cfg)
        chunks = processor.process_directory(corpus_path)
        docs = [c.text for c in chunks]
        ids = [c.chunk_id for c in chunks]

        if curate:
            calls = len(docs) * 2 * 3  # evaluator + curator, per doc, per iteration
            click.echo(
                f"--curate will make roughly {calls:,} LLM calls "
                f"({len(docs):,} chunks x 2 calls x 3 iterations)."
            )
            if not yes and not click.confirm("Continue?", default=False):
                click.echo("Aborted.")
                return
        else:
            click.echo(f"Ingesting {len(docs):,} chunks directly (no LLM calls).")
        result = await seeder.seed(domain, docs, ids)
        print(f"Seeding complete: {result.documents_added} docs, {result.entities_added} entities")
    else:
        print("Specify --corpus <dir> or --demo")

if __name__ == "__main__":
    main()
