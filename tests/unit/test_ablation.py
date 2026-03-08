"""Tests for AblationRunner config application."""
import pytest
from src.mh_research.config.loader import load_config
from src.mh_research.evaluation.ablation import AblationConfig, AblationRunner


@pytest.fixture
def base_config():
    return load_config("configs/default.yaml")


def test_apply_agent_count(base_config):
    runner = AblationRunner(base_config)
    ablation = AblationConfig(name="test", agent_count=3)
    config = runner._apply_ablation(ablation)
    assert len(config.models) == 3


def test_apply_disable_adversarial(base_config):
    runner = AblationRunner(base_config)
    ablation = AblationConfig(name="test", enable_adversarial=False)
    config = runner._apply_ablation(ablation)
    assert config.consensus.adversarial_turns == 0


def test_apply_disable_rag(base_config):
    runner = AblationRunner(base_config)
    ablation = AblationConfig(name="test", enable_rag=False)
    config = runner._apply_ablation(ablation)
    assert config.skip_rag is True


def test_apply_disable_nudge(base_config):
    runner = AblationRunner(base_config)
    ablation = AblationConfig(name="test", enable_controller_nudge=False)
    config = runner._apply_ablation(ablation)
    assert config.consensus.skip_nudge is True


def test_default_sweep_count():
    sweep = AblationRunner.default_sweep()
    assert len(sweep) == 8
    names = [a.name for a in sweep]
    assert "full_pipeline" in names
    assert "minimal" in names
