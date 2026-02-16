#!/usr/bin/env python3
"""
Run the domain specialization training pipeline.
Phases 1 (PEFT) and 3 (reasoning) are stubbed unless --real-training is set and GPU is available.
Phase 2 (RAG seeding) runs fully.

Usage:
    python scripts/run_training.py                    # run all phases (phases 1,3,4 are stubs)
    python scripts/run_training.py --phase 2          # run only RAG seeding
    python scripts/run_training.py --corpus data/raw  # seed from corpus directory
"""
import sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--config", default="configs/default.yaml")
@click.option("--phase", type=int, multiple=True, help="Run specific phase(s). Default: all.")
@click.option("--corpus", default=None, help="Directory of raw corpus documents for RAG seeding")
@click.option("--mock/--no-mock", default=True)
def main(config, phase, corpus, mock):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.training import TrainingPipeline, CurriculumManager, RAGSeeder, PEFTTrainer, APIFineTuner
    from src.mh_research.training.reasoning_trainer import ReasoningTrainer
    from src.mh_research.training.calibration_trainer import CalibrationTrainer
    from src.mh_research.rag import VectorStore, KnowledgeGraph
    from src.mh_research.config.models import RAGConfig

    configure_logging()
    cfg = load_config(config)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    phases_to_run = list(phase) if phase else None
    vs = VectorStore(RAGConfig(), persist_dir="data/processed/chroma")
    kg = KnowledgeGraph()

    pipeline = TrainingPipeline(
        config=cfg,
        curriculum=CurriculumManager(),
        peft_trainer=PEFTTrainer(cfg.training.peft),
        api_finetuner=APIFineTuner(),
        rag_seeder=RAGSeeder(vs, kg, mock_mode=mock),
        reasoning_trainer=ReasoningTrainer(PEFTTrainer(cfg.training.peft), APIFineTuner()),
        calibration_trainer=CalibrationTrainer(),
    )

    result = pipeline.run(cases=[], phases=phases_to_run)
    print(f"\nTraining complete. Phases run: {result.phases_completed}")

if __name__ == "__main__":
    main()
