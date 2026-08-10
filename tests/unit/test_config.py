import pytest
from src.mh_research.config.models import (
    PipelineConfig, ConsensusConfig, ModelConfig, TrainingConfig, RAGConfig
)
from src.mh_research.config.loader import load_config, get_mock_config
from src.mh_research.config.types import AgentDraft, DomainCase, ConsensusResult

class TestConsensusConfig:
    def test_default_threshold(self):
        cfg = ConsensusConfig()
        assert cfg.threshold == 0.80

    def test_invalid_threshold_raises(self):
        with pytest.raises(Exception):
            ConsensusConfig(threshold=1.5)

    def test_zero_threshold_raises(self):
        with pytest.raises(Exception):
            ConsensusConfig(threshold=0.0)

class TestPipelineConfig:
    def test_mock_mode_default_true(self, mock_config):
        assert mock_config.mock_mode is True

    def test_all_five_models_present(self, mock_config):
        names = [m.name for m in mock_config.models]
        assert set(names) == {"gpt4", "claude", "gemini", "llama", "mixtral"}

    def test_roles_are_valid(self, mock_config):
        valid_roles = {"analytical_reasoner", "cautious_synthesizer",
                       "multimodal_integrator", "pattern_matcher", "ensemble_thinker"}
        for m in mock_config.models:
            assert m.role in valid_roles

class TestConfigLoader:
    def test_load_default_config(self):
        cfg = load_config()
        assert cfg.domain == "neuropsychology"
        assert cfg.mock_mode is True

    def test_get_mock_config(self):
        cfg = get_mock_config()
        assert cfg.mock_mode is True
        assert len(cfg.models) == 5

class TestAgentDraft:
    def test_position_hash_auto_computed(self):
        draft = AgentDraft(agent_id="gpt4", agent_role="analytical_reasoner",
                           round_number=1, content="Test diagnosis content here.")
        assert draft.position_hash != ""
        assert len(draft.position_hash) == 32  # MD5 hex

    def test_same_content_same_hash(self):
        content = "Mild NCD following TBI"
        d1 = AgentDraft(agent_id="a", agent_role="r", round_number=1, content=content)
        d2 = AgentDraft(agent_id="b", agent_role="r", round_number=1, content=content)
        assert d1.position_hash == d2.position_hash

    def test_different_content_different_hash(self):
        d1 = AgentDraft(agent_id="a", agent_role="r", round_number=1, content="Diagnosis A")
        d2 = AgentDraft(agent_id="a", agent_role="r", round_number=1, content="Diagnosis B")
        assert d1.position_hash != d2.position_hash

    def test_serialization(self):
        draft = AgentDraft(agent_id="gpt4", agent_role="analytical_reasoner",
                           round_number=1, content="Test.")
        d = draft.model_dump()
        assert "position_hash" in d
        assert "agent_id" in d


def test_domain_file_silently_overriding_the_passed_config_is_logged(tmp_path, caplog):
    """configs/mlx_local.yaml asked for max_rounds: 2 and silently ran 5 rounds.

    The domain file winning is deliberate; discarding the value without a word is not.
    """
    import structlog
    from src.mh_research.config.loader import _merge_domain_overrides

    structlog.configure(
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
    )
    with caplog.at_level("WARNING"):
        merged = _merge_domain_overrides(
            {"consensus": {"max_rounds": 2}}, {"consensus": {"max_rounds": 5}}
        )
    assert merged["consensus"]["max_rounds"] == 5
    assert "consensus.max_rounds" in caplog.text
    structlog.reset_defaults()
