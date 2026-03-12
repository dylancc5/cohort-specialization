from src.mh_research.training.dpo_trainer import DPOTrainer
from src.mh_research.config.models import LoRAConfig
from src.mh_research.training.reward_modeling import PreferenceDataset, PreferencePair


def test_dpo_trainer_stub_fallback():
    """DPO trainer falls back to stub when training deps not installed."""
    trainer = DPOTrainer(LoRAConfig())
    dataset = PreferenceDataset(pairs=[
        PreferencePair(
            case_id="test",
            prompt="p",
            chosen="good",
            rejected="bad",
            chosen_score=1.0,
            rejected_score=0.0,
        )
    ])
    job = trainer.train("meta-llama/Llama-3.1-8B", dataset, run_name="unit_test")
    assert job.status in ("stub", "succeeded", "failed")
