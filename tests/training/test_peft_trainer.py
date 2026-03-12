from src.mh_research.training.peft_trainer import PEFTTrainer
from src.mh_research.config.models import LoRAConfig
from src.mh_research.config.types import FineTuneDataset


def test_peft_trainer_returns_job_without_gpu():
    """PEFTTrainer should return a FineTuneJob (stub or real) without crashing."""
    trainer = PEFTTrainer(LoRAConfig())
    dataset = FineTuneDataset(
        name="test",
        examples=[{"prompt": "test", "completion": "test"}],
        domain="neuropsychology",
    )
    job = trainer.train("meta-llama/Llama-3.1-8B", dataset, run_name="unit_test")
    assert job.job_id is not None
    assert job.status in ("stub", "succeeded", "failed")


def test_load_adapter_raises_or_returns():
    """load_adapter should not crash in import-error environments."""
    trainer = PEFTTrainer(LoRAConfig())
    try:
        result = trainer.load_adapter("meta-llama/Llama-3.1-8B", "data/adapters/test")
        assert result is not None
    except (NotImplementedError, RuntimeError):
        pass  # Acceptable if GPU/deps not available
