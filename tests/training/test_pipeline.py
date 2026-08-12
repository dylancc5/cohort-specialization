import tempfile

import pytest

from src.mh_research.config.loader import get_mock_config
from src.mh_research.config.types import DomainCase


def test_training_pipeline_mock_phases_1_2_3():
    """Full pipeline phases 1-3 run without error in mock mode."""
    from src.mh_research.training.pipeline import TrainingPipeline
    from src.mh_research.training.peft_trainer import PEFTTrainer
    from src.mh_research.training.api_finetuner import APIFineTuner
    from src.mh_research.training.rag_seeder import RAGSeeder
    from src.mh_research.training.reasoning_trainer import ReasoningTrainer
    from src.mh_research.training.calibration_trainer import CalibrationTrainer
    from src.mh_research.training.curriculum import CurriculumManager
    from src.mh_research.config.models import LoRAConfig, RAGConfig
    from src.mh_research.rag import VectorStore, KnowledgeGraph

    cfg = get_mock_config()
    chroma_dir = tempfile.mkdtemp()
    checkpoint_dir = tempfile.mkdtemp()

    vs = VectorStore(RAGConfig(), persist_dir=chroma_dir)
    kg = KnowledgeGraph()
    peft = PEFTTrainer(LoRAConfig())
    api = APIFineTuner()
    seeder = RAGSeeder(vs, kg, mock_mode=True)
    # These two defaulted to mock_mode=False while the seeder above was explicitly
    # mocked, so a "mock phases" test drove the real training path: phase 3 reached
    # fine_tune_openai for the gpt4 model and only a missing API key stopped it from
    # submitting a paid fine-tuning job. Mock the whole pipeline, as the name claims.
    reasoning = ReasoningTrainer(peft, api, mock_mode=True)
    calibration = CalibrationTrainer(mock_mode=True)
    curriculum = CurriculumManager()

    pipeline = TrainingPipeline(
        cfg, curriculum, peft, api, seeder, reasoning, calibration,
        checkpoint_dir=checkpoint_dir,
    )
    cases = [DomainCase(
        case_id="test_1",
        domain="neuropsychology",
        raw_input="Test patient case for training.",
    )]
    result = pipeline.run(cases, phases=[1, 2, 3])
    assert 1 in result.phases_completed
    assert 2 in result.phases_completed
    assert 3 in result.phases_completed
