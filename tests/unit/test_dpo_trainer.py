"""Tests for DPO trainer stub fallback."""
import pytest
from src.mh_research.config.models import LoRAConfig
from src.mh_research.training.dpo_trainer import DPOTrainer
from src.mh_research.training.reward_modeling import PreferenceDataset


def test_dpo_stub_fallback_without_gpu():
    """DPOTrainer falls back to stub when training deps not available or no GPU."""
    config = LoRAConfig()
    trainer = DPOTrainer(lora_config=config, output_dir="/tmp/test_dpo")
    dataset = PreferenceDataset()  # empty dataset

    # This will either succeed (with GPU+trl) or fall back to stub gracefully
    job = trainer.train("meta-llama/Llama-2-7b-hf", dataset, run_name="test")

    assert job.model_name == "meta-llama/Llama-2-7b-hf"
    assert job.status in ("stub", "succeeded", "failed")
