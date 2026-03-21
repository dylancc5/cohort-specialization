"""Tests for LLM model clients and registry."""
from __future__ import annotations

import pytest

from src.mh_research.config.loader import get_mock_config
from src.mh_research.config.models import ModelConfig, PipelineConfig
from src.mh_research.config.types import ChatMessage, FineTuneDataset, LLMResponse
from src.mh_research.models.base import BaseLLMClient
from src.mh_research.models.mock import MockLLMClient
from src.mh_research.models.registry import ModelRegistry


class TestMockLLMClient:
    @pytest.fixture
    def mock_client(self) -> MockLLMClient:
        mc = ModelConfig(
            name="test_mock",
            provider="openai",
            model_id="gpt-4o",
            role="analytical_reasoner",
            is_mock=True,
        )
        return MockLLMClient(mc)

    @pytest.mark.asyncio
    async def test_complete_returns_llm_response(self, mock_client, sample_messages):
        resp = await mock_client.complete(sample_messages)
        assert isinstance(resp, LLMResponse)
        assert resp.content
        assert resp.model == "gpt-4o"
        assert "prompt_tokens" in resp.usage
        assert "completion_tokens" in resp.usage
        assert resp.latency_ms >= 0

    @pytest.mark.asyncio
    async def test_complete_deterministic(self, mock_client, sample_messages):
        r1 = await mock_client.complete(sample_messages)
        mc = ModelConfig(
            name="test_mock",
            provider="openai",
            model_id="gpt-4o",
            role="analytical_reasoner",
            is_mock=True,
        )
        client2 = MockLLMClient(mc)
        r2 = await client2.complete(sample_messages)
        assert r1.content == r2.content

    @pytest.mark.asyncio
    async def test_fine_tune_returns_stub(self, mock_client, sample_dataset):
        job = await mock_client.fine_tune(sample_dataset)
        assert job.job_id == "mock-job-123"
        assert job.status == "stub"

    def test_scripted_draft(self, mock_client):
        draft = mock_client.get_scripted_draft("analytical_reasoner", 1)
        assert "neuropsychological" in draft.lower() or "mild" in draft.lower()


class TestModelRegistry:
    def test_get_client_returns_mock_in_mock_mode(self, mock_registry):
        client = mock_registry.get_client("gpt4")
        assert isinstance(client, MockLLMClient)

    def test_get_all_clients(self, mock_registry):
        clients = mock_registry.get_all_clients()
        assert len(clients) == 5
        assert all(isinstance(c, BaseLLMClient) for c in clients.values())

    def test_unknown_model_raises(self, mock_registry):
        with pytest.raises(ValueError, match="not found"):
            mock_registry.get_client("nonexistent_model")

    def test_clients_are_cached(self, mock_registry):
        c1 = mock_registry.get_client("claude")
        c2 = mock_registry.get_client("claude")
        assert c1 is c2

    def test_all_roles_covered(self, mock_registry):
        clients = mock_registry.get_all_clients()
        roles = {c.model_config.role for c in clients.values()}
        assert roles == {
            "analytical_reasoner",
            "cautious_synthesizer",
            "multimodal_integrator",
            "pattern_matcher",
            "ensemble_thinker",
        }

    def test_real_registry_dispatches_qwen(self, monkeypatch):
        monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
        config = PipelineConfig(
            mock_mode=False,
            models=[ModelConfig(name="qwen", provider="qwen", model_id="qwen2.5-72b-instruct", role="pattern_matcher")],
        )
        registry = ModelRegistry(config)
        from src.mh_research.models.qwen import QwenClient

        qwen_client = registry.get_client("qwen")
        assert isinstance(qwen_client, QwenClient)

    def test_real_registry_dispatches_deepseek(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        config = PipelineConfig(
            mock_mode=False,
            models=[ModelConfig(name="deepseek", provider="deepseek", model_id="deepseek-reasoner", role="ensemble_thinker")],
        )
        registry = ModelRegistry(config)
        from src.mh_research.models.deepseek import DeepSeekClient

        deepseek_client = registry.get_client("deepseek")
        assert isinstance(deepseek_client, DeepSeekClient)


class TestBaseLLMClient:
    @pytest.mark.asyncio
    async def test_complete_with_retry(self, sample_messages):
        mc = ModelConfig(
            name="retry_test",
            provider="openai",
            model_id="gpt-4o",
            role="analytical_reasoner",
        )
        client = MockLLMClient(mc)
        resp = await client.complete_with_retry(sample_messages, max_retries=2)
        assert isinstance(resp, LLMResponse)

    def test_supports_local_peft_default_false(self):
        mc = ModelConfig(
            name="test",
            provider="openai",
            model_id="gpt-4o",
            role="analytical_reasoner",
        )
        client = MockLLMClient(mc)
        assert client.supports_local_peft() is False

    def test_local_models_support_peft(self):
        from src.mh_research.models.llama import LlamaClient
        from src.mh_research.models.mixtral import MixtralClient

        llama_mc = ModelConfig(name="llama", provider="local", model_id="ollama/llama3.1", role="pattern_matcher")
        assert LlamaClient(llama_mc).supports_local_peft() is True

        mixtral_mc = ModelConfig(name="mixtral", provider="local", model_id="ollama/mixtral", role="ensemble_thinker")
        assert MixtralClient(mixtral_mc).supports_local_peft() is True


class TestQwenClientUnit:
    def test_init_raises_without_key(self, monkeypatch):
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        monkeypatch.delenv("QWEN_API_KEY", raising=False)
        from src.mh_research.models.qwen import QwenClient

        mc = ModelConfig(name="qwen", provider="qwen", model_id="qwen2.5-72b-instruct", role="pattern_matcher")
        with pytest.raises(RuntimeError, match="DASHSCOPE_API_KEY"):
            QwenClient(mc)

    def test_init_accepts_dashscope_key(self, monkeypatch):
        monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
        monkeypatch.delenv("QWEN_API_KEY", raising=False)
        from src.mh_research.models.qwen import QwenClient

        mc = ModelConfig(name="qwen", provider="qwen", model_id="qwen2.5-72b-instruct", role="pattern_matcher")
        client = QwenClient(mc)
        assert client._api_key == "test-key"

    def test_init_accepts_qwen_key(self, monkeypatch):
        monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
        monkeypatch.setenv("QWEN_API_KEY", "qwen-test-key")
        from src.mh_research.models.qwen import QwenClient

        mc = ModelConfig(name="qwen", provider="qwen", model_id="qwen2.5-72b-instruct", role="pattern_matcher")
        client = QwenClient(mc)
        assert client._api_key == "qwen-test-key"

    @pytest.mark.asyncio
    async def test_fine_tune_returns_stub(self, monkeypatch):
        monkeypatch.setenv("DASHSCOPE_API_KEY", "test-key")
        from src.mh_research.models.qwen import QwenClient

        mc = ModelConfig(name="qwen", provider="qwen", model_id="qwen2.5-72b-instruct", role="pattern_matcher")
        client = QwenClient(mc)
        dataset = FineTuneDataset(name="test", examples=[], domain="neuropsychology")
        job = await client.fine_tune(dataset)
        assert job.status == "stub"


class TestDeepSeekClientUnit:
    def test_init_raises_without_key(self, monkeypatch):
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        from src.mh_research.models.deepseek import DeepSeekClient

        mc = ModelConfig(name="deepseek", provider="deepseek", model_id="deepseek-reasoner", role="ensemble_thinker")
        with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
            DeepSeekClient(mc)

    def test_init_accepts_key(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        from src.mh_research.models.deepseek import DeepSeekClient

        mc = ModelConfig(name="deepseek", provider="deepseek", model_id="deepseek-reasoner", role="ensemble_thinker")
        client = DeepSeekClient(mc)
        assert client._api_key == "test-key"

    @pytest.mark.asyncio
    async def test_fine_tune_returns_unavailable(self, monkeypatch):
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
        from src.mh_research.models.deepseek import DeepSeekClient

        mc = ModelConfig(name="deepseek", provider="deepseek", model_id="deepseek-reasoner", role="ensemble_thinker")
        client = DeepSeekClient(mc)
        dataset = FineTuneDataset(name="test", examples=[], domain="neuropsychology")
        job = await client.fine_tune(dataset)
        assert job.status == "unavailable"


class TestMockQwenDeepSeek:
    @pytest.mark.asyncio
    async def test_qwen_mock_response(self, sample_messages):
        mc = ModelConfig(name="qwen", provider="qwen", model_id="qwen2.5-72b-instruct", role="pattern_matcher")
        client = MockLLMClient(mc)
        resp = await client.complete(sample_messages)
        assert isinstance(resp, LLMResponse)
        assert resp.content

    @pytest.mark.asyncio
    async def test_deepseek_mock_response(self, sample_messages):
        mc = ModelConfig(name="deepseek", provider="deepseek", model_id="deepseek-reasoner", role="ensemble_thinker")
        client = MockLLMClient(mc)
        resp = await client.complete(sample_messages)
        assert isinstance(resp, LLMResponse)
        assert resp.content


class TestRewardConfig:
    def test_default_reward_config(self):
        from src.mh_research.config.models import RewardConfig

        cfg = RewardConfig()
        assert cfg.enabled is True
        assert cfg.rolling_window == 10
        assert cfg.accuracy_delta_scale == 0.5

    def test_pipeline_config_includes_reward(self):
        pc = PipelineConfig(models=[])
        assert hasattr(pc, "reward")
        assert pc.reward.enabled is True
