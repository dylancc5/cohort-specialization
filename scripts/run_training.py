#!/usr/bin/env python3
"""
Run the domain specialization training pipeline.

Phase 1 (PEFT), 2 (RAG seeding), 3 (reasoning/CoT), 4 (collaborative calibration/DPO).

This script previously called pipeline.run(cases=[]) with a hardcoded empty list, so
every phase trained on zero cases; --corpus was declared but never referenced; and
there was no way to feed in the JSONL that generate_dataset.py produces. All three
halves are connected here.

Usage:
    # Cases only -- phase 3 falls back to placeholder traces and says so
    python scripts/run_training.py --cases data/cases

    # Train on real generated data (the intended path)
    python scripts/generate_dataset.py --no-mock --n-cases 50
    python scripts/run_training.py \
        --cases data/cases \
        --dataset data/training/synthetic_cot_<ts>.jsonl \
        --preferences data/training/synthetic_dpo_<ts>.jsonl \
        --corpus data/raw

    python scripts/run_training.py --phase 2 --corpus data/raw   # RAG seeding only
"""
import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import DEFAULT_SEED, seed_everything


def _load_cases(cases_path: str | None) -> list:
    """Load DomainCases from a file or directory. Empty list when not supplied."""
    from src.mh_research.domains.neuropsychology import CaseLoader

    if not cases_path:
        return []
    loader = CaseLoader()
    path = Path(cases_path)
    if path.is_file():
        return [loader.load(str(path))]
    return loader.load_batch(str(path))


def _load_sft_dataset(dataset_path: str | None, domain: str):
    """Load a CoT JSONL written by generate_dataset.py into a FineTuneDataset."""
    from src.mh_research.config.types import FineTuneDataset

    if not dataset_path:
        return None
    examples = [json.loads(line) for line in Path(dataset_path).read_text().splitlines() if line.strip()]
    if not examples:
        raise click.ClickException(
            f"{dataset_path} contains no examples. Re-run generate_dataset.py."
        )
    return FineTuneDataset(name=Path(dataset_path).stem, domain=domain, examples=examples)


def _load_preference_dataset(preferences_path: str | None, domain: str):
    """Load a DPO JSONL written by generate_dataset.py into a PreferenceDataset."""
    from src.mh_research.training.reward_modeling import PreferenceDataset, PreferencePair

    if not preferences_path:
        return None
    rows = [json.loads(line) for line in Path(preferences_path).read_text().splitlines() if line.strip()]
    if not rows:
        raise click.ClickException(
            f"{preferences_path} contains no preference pairs. Re-run generate_dataset.py; "
            "an empty DPO file means extraction produced nothing."
        )
    pairs = [
        PreferencePair(
            case_id=r.get("case_id", ""),
            prompt=r["prompt"],
            chosen=r["chosen"],
            rejected=r["rejected"],
            chosen_score=r.get("chosen_score", 0.0),
            rejected_score=r.get("rejected_score", 0.0),
            source=r.get("source", ""),
        )
        for r in rows
    ]
    return PreferenceDataset(pairs=pairs, domain=domain, case_count=len({p.case_id for p in pairs}))


@click.command()
@click.option("--config", default="configs/default.yaml")
@click.option("--phase", type=int, multiple=True, help="Run specific phase(s). Default: all.")
@click.option("--cases", "cases_path", default=None, help="Dir or file of training cases")
@click.option("--dataset", "dataset_path", default=None, help="CoT JSONL from generate_dataset.py (phase 3)")
@click.option("--preferences", "preferences_path", default=None, help="DPO JSONL from generate_dataset.py (phase 4)")
@click.option("--corpus", default=None, help="Directory of raw corpus documents for RAG seeding (phase 2)")
@click.option("--mock/--no-mock", default=True)
@click.option("--seed", default=DEFAULT_SEED, show_default=True, help="RNG seed for this run")
def main(config, phase, cases_path, dataset_path, preferences_path, corpus, mock, seed):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.training import TrainingPipeline, CurriculumManager, RAGSeeder, PEFTTrainer, APIFineTuner
    from src.mh_research.training.reasoning_trainer import ReasoningTrainer
    from src.mh_research.training.calibration_trainer import CalibrationTrainer
    from src.mh_research.rag import VectorStore, KnowledgeGraph
    from src.mh_research.config.models import RAGConfig
    from src.mh_research.models import ModelRegistry

    configure_logging()
    seed_everything(seed)
    cfg = load_config(config)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    cases = _load_cases(cases_path)
    if not cases:
        click.echo(
            "WARNING: no training cases loaded. Phases 1-3 will train on an empty set. "
            "Pass --cases data/cases."
        )
    sft_dataset = _load_sft_dataset(dataset_path, cfg.domain)
    preference_dataset = _load_preference_dataset(preferences_path, cfg.domain)

    phases_to_run = list(phase) if phase else None
    vs = VectorStore(RAGConfig(), persist_dir="data/processed/chroma")
    kg = KnowledgeGraph()
    registry = ModelRegistry(cfg)

    # Mock mode is the explicit opt-in to steps that train nothing.
    pipeline = TrainingPipeline(
        config=cfg,
        curriculum=CurriculumManager(),
        peft_trainer=PEFTTrainer(cfg.training.peft, allow_stub=mock, mock_mode=mock),
        api_finetuner=APIFineTuner(mock_mode=mock),
        rag_seeder=RAGSeeder(vs, kg, mock_mode=mock),
        reasoning_trainer=ReasoningTrainer(
            PEFTTrainer(cfg.training.peft, allow_stub=mock, mock_mode=mock),
            APIFineTuner(mock_mode=mock),
            allow_stub=mock,
            mock_mode=mock,
        ),
        calibration_trainer=CalibrationTrainer(allow_stub=mock, mock_mode=mock),
        registry=registry,
        sft_dataset=sft_dataset,
        preference_dataset=preference_dataset,
    )

    if corpus:
        _seed_corpus(pipeline, vs, kg, corpus, cfg, mock)

    result = pipeline.run(cases=cases, phases=phases_to_run)

    click.echo(f"\nTraining complete. Phases run: {result.phases_completed}")
    click.echo(f"Cases: {len(cases)}")
    if sft_dataset:
        click.echo(f"SFT examples: {len(sft_dataset.examples)}")
    if preference_dataset:
        click.echo(f"Preference pairs: {len(preference_dataset.pairs)}")
    if result.untrained_jobs:
        # Never silent: a run can complete every phase and train nothing.
        click.echo(f"\nWARNING: {len(result.untrained_jobs)} step(s) produced no trained model:")
        for key, status in result.untrained_jobs.items():
            click.echo(f"  {key}: {status}")


def _seed_corpus(pipeline, vs, kg, corpus: str, cfg, mock: bool) -> None:
    """Ingest a raw document corpus into the vector store before training.

    --corpus was previously declared and never used. This reuses the same ingestion
    path scripts/seed_rag.py drives.
    """
    from src.mh_research.rag.document_processor import DocumentProcessor

    corpus_path = Path(corpus)
    if not corpus_path.is_dir():
        raise click.ClickException(f"--corpus {corpus} is not a directory")

    chunks = DocumentProcessor(cfg.rag).process_directory(str(corpus_path))
    if not chunks:
        raise click.ClickException(
            f"--corpus {corpus} contained no ingestible documents. "
            "data/raw/ ships empty; add DSM-5 text, test norms, or literature."
        )
    docs = [c.text for c in chunks]
    ids = [c.chunk_id for c in chunks]
    metadata = [{"domain": cfg.domain, "source": "corpus"} for _ in chunks]
    vs.add_documents(cfg.domain, docs, ids, metadata)
    click.echo(f"Seeded {len(chunks)} chunks from {corpus}")


if __name__ == "__main__":
    main()
