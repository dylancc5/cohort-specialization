# Agent Task: LLM Client Layer
**Wave 1 — No dependencies. Run in parallel with 01, 10, 11.**

---

## Your Job

Implement the **LLM client abstraction layer** for the `mh-agentic-research` pipeline. This includes the abstract base class, a complete mock client (critical for zero-API-key development), 5 provider clients, and a registry that wires them together.

---

## Project Context

**What this project is:** A research prototype using a 5-model cohort (GPT-4, Claude, Gemini, LLaMA, Mixtral) that debates neuropsychological cases to reach consensus. Every agent in the system needs to call an LLM. This layer provides a uniform async interface so agents don't care which provider they're using.

**Key design constraint:** `mock_mode=True` (the default) must make the entire system runnable with zero API keys. The `MockLLMClient` must be complete — it reads scripted responses from a fixtures file so the full debate loop can run deterministically in tests and demos.

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

**What's already done:** Directory structure and empty `__init__.py` files exist. YAML configs in `configs/` exist. The config/types module is being built in parallel (doc 01) — assume it exists and import from `src.mh_research.config.types`.

---

## Shared Types (assume these exist from doc 01)

```python
# Import these from src.mh_research.config.types
from src.mh_research.config.types import (
    ChatMessage, LLMResponse, FineTuneDataset, FineTuneJob
)
```

---

## Files to Create

### 1. `src/mh_research/models/base.py`

The abstract base class all clients implement.

```python
class BaseLLMClient(ABC):
    """Abstract base for all LLM provider clients."""

    def __init__(self, model_config: "ModelConfig"):
        self.model_config = model_config
        self.model_name = model_config.name

    @abstractmethod
    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate a completion. Async."""

    @abstractmethod
    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        """Initiate or stub a fine-tune job."""

    def supports_local_peft(self) -> bool:
        """Return True only for local models (LLaMA, Mixtral)."""
        return False

    async def complete_with_retry(
        self,
        messages: list[ChatMessage],
        max_retries: int = 3,
        **kwargs,
    ) -> LLMResponse:
        """Wrapper that applies exponential backoff on rate limit errors."""
        # implement retry logic here with asyncio.sleep and exponential backoff
```

### 2. `src/mh_research/models/mock.py`

The `MockLLMClient` — the most important file in this module.

**Behavior:**
- Reads `tests/fixtures/mock_responses.json` on init (if it exists); falls back to built-in defaults if not found.
- Maintains a per-`agent_id` call counter to cycle through scripted response sequences.
- `complete()` is instant (no network), deterministic given same call index.
- `fine_tune()` immediately returns a `FineTuneJob(status="stub", job_id="mock-job-123")`.
- `get_scripted_draft(agent_role, round_number)` is a helper that returns a pre-written neuropsych draft appropriate for the given role and round — used when no fixture file is found.

**Built-in scripted responses** (hardcoded fallback — these must be substantive, not placeholder text):

The mock must have hardcoded responses for:
- 5 agent roles × 2 rounds of debate = 10 initial drafts
- Round 1 drafts: Each agent gives a different interpretation of the sample TBI case (mild neurocognitive disorder following TBI). Drafts should differ meaningfully — GPT-4 gives a structured diagnostic breakdown, Claude flags uncertainty about depression's contribution, Gemini integrates multimodal reasoning about sleep, LLaMA pattern-matches to prior TBI cases, Mixtral hedges across three hypotheses.
- Round 2 drafts: Agents move toward convergence. Three agents agree with minor differences; one (Claude) still flags the complicating factor of depression; one (LLaMA) accepts the majority view.
- Vote responses: Each agent votes with confidence 0.75–0.95 for the majority position after round 2.

This lets the demo script run a complete 2-round debate that reaches ~85% consensus without any API keys.

```python
class MockLLMClient(BaseLLMClient):
    def __init__(self, model_config: "ModelConfig", fixtures_path: str | None = None):
        super().__init__(model_config)
        self._call_count: dict[str, int] = {}
        self._responses = self._load_fixtures(fixtures_path)

    def _load_fixtures(self, path: str | None) -> dict: ...
    def _get_builtin_response(self, agent_role: str, round_number: int) -> str: ...

    async def complete(self, messages, **kwargs) -> LLMResponse: ...
    async def fine_tune(self, dataset) -> FineTuneJob: ...
```

### 3. `src/mh_research/models/gpt4.py`

Thin wrapper over LiteLLM.

```python
class GPT4Client(BaseLLMClient):
    """OpenAI GPT-4 client via LiteLLM."""

    async def complete(self, messages, temperature=None, max_tokens=None) -> LLMResponse:
        import litellm
        start = time.time()
        resp = await litellm.acompletion(
            model=self.model_config.model_id,  # e.g. "gpt-4o"
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature or self.model_config.temperature,
            max_tokens=max_tokens or self.model_config.max_tokens,
        )
        return LLMResponse(
            content=resp.choices[0].message.content,
            model=self.model_config.model_id,
            usage={"prompt_tokens": resp.usage.prompt_tokens,
                   "completion_tokens": resp.usage.completion_tokens},
            latency_ms=(time.time() - start) * 1000,
        )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        """Initiate OpenAI fine-tuning job."""
        # Use openai.fine_tuning.jobs.create
        # Upload JSONL dataset, start job, return FineTuneJob with job_id and status="pending"
        import openai
        # ... implement
```

### 4. `src/mh_research/models/claude.py`

Same pattern, uses `litellm` with `anthropic/claude-sonnet-4-5-20250929`.

```python
class ClaudeClient(BaseLLMClient):
    async def complete(self, messages, **kwargs) -> LLMResponse: ...
    async def fine_tune(self, dataset) -> FineTuneJob:
        # Anthropic model customization is not yet generally available
        raise NotImplementedError(
            "Anthropic fine-tuning API not yet available. Use mock_mode=True or "
            "switch to a model that supports fine-tuning."
        )
```

### 5. `src/mh_research/models/gemini.py`

Same pattern, uses `litellm` with `gemini/gemini-1.5-pro`.

```python
class GeminiClient(BaseLLMClient):
    async def complete(self, messages, **kwargs) -> LLMResponse: ...
    async def fine_tune(self, dataset) -> FineTuneJob:
        raise NotImplementedError("Gemini/Vertex fine-tuning: stub. Implement via Vertex AI SDK.")
```

### 6. `src/mh_research/models/llama.py`

LLaMA 3.1 via Ollama, using LiteLLM's Ollama provider.

```python
class LlamaClient(BaseLLMClient):
    async def complete(self, messages, **kwargs) -> LLMResponse: ...

    def supports_local_peft(self) -> bool:
        return True  # LLaMA supports LoRA training

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        # Local PEFT training — delegate to PEFTTrainer (import and call)
        # For now: log that training would happen, return stub job
        import structlog
        log = structlog.get_logger()
        log.info("llama_fine_tune_stub", dataset=dataset.name,
                 note="Run scripts/run_training.py --model llama for actual LoRA training")
        return FineTuneJob(
            job_id=f"local-llama-{dataset.name}",
            model_name="llama",
            status="stub",
            adapter_path=f"data/adapters/llama_{dataset.name}",
        )
```

### 7. `src/mh_research/models/mixtral.py`

Same as LLaMA but for `ollama/mixtral`.

### 8. `src/mh_research/models/registry.py`

Maps model names to client instances.

```python
class ModelRegistry:
    """Factory for LLM clients. Respects mock_mode to swap all clients to MockLLMClient."""

    def __init__(self, config: "PipelineConfig"):
        self._config = config
        self._clients: dict[str, BaseLLMClient] = {}

    def get_client(self, model_name: str) -> BaseLLMClient:
        """Return (cached) client for the given model name."""
        if model_name not in self._clients:
            self._clients[model_name] = self._build_client(model_name)
        return self._clients[model_name]

    def get_all_clients(self) -> dict[str, BaseLLMClient]:
        """Return clients for all 5 models."""
        return {m.name: self.get_client(m.name) for m in self._config.models}

    def _build_client(self, model_name: str) -> BaseLLMClient:
        model_cfg = next(m for m in self._config.models if m.name == model_name)

        if self._config.mock_mode or model_cfg.is_mock:
            return MockLLMClient(model_cfg)

        provider_map = {
            "openai": GPT4Client,
            "anthropic": ClaudeClient,
            "google": GeminiClient,
        }
        local_map = {
            "llama": LlamaClient,
            "mixtral": MixtralClient,
        }
        if model_cfg.provider == "local":
            return local_map[model_name](model_cfg)
        return provider_map[model_cfg.provider](model_cfg)
```

---

### 9. `tests/fixtures/mock_responses.json`

Create this fixture file with scripted responses. Structure:

```json
{
  "agents": {
    "gpt4": {
      "role": "analytical_reasoner",
      "drafts": {
        "round_1": "...",
        "round_2": "..."
      },
      "vote": {
        "position": "...",
        "confidence": 0.88,
        "supporting_arguments": ["...", "..."],
        "dissenting_arguments": ["..."]
      }
    },
    "claude": { ... },
    "gemini": { ... },
    "llama": { ... },
    "mixtral": { ... }
  }
}
```

Write full, substantive content for each agent (100–200 words per draft). The case being analyzed is a 45-year-old male attorney with mild TBI (8 months post-injury) showing working memory (WMI=92) and processing speed (PSI=88) deficits on WAIS-IV, with preserved verbal abilities (VCI=118) and subclinical depression (PHQ-9=11). The correct diagnosis is Mild Neurocognitive Disorder (DSM-5 331.83).

---

## Implementation Rules

1. All `complete()` methods must be `async`.
2. All clients must handle the case where the API key is missing — raise a clear `RuntimeError` with instructions (not a cryptic SDK error).
3. `MockLLMClient` must never make network calls.
4. Use `structlog` for all logging (not `print` or `logging`). Import via `import structlog; log = structlog.get_logger()`.
5. `src/mh_research/models/__init__.py` should export: `BaseLLMClient`, `MockLLMClient`, `ModelRegistry`.

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.models import MockLLMClient, ModelRegistry
from src.mh_research.config.types import ChatMessage

# Assume get_mock_config exists from doc 01
# For standalone test, build a minimal mock config inline
from src.mh_research.config.models import ModelConfig, PipelineConfig, ConsensusConfig, TrainingConfig, RAGConfig

mock_cfg = PipelineConfig(
    mock_mode=True,
    models=[
        ModelConfig(name='gpt4', provider='openai', model_id='gpt-4o', role='analytical_reasoner'),
        ModelConfig(name='claude', provider='anthropic', model_id='claude-sonnet-4-5-20250929', role='cautious_synthesizer'),
        ModelConfig(name='gemini', provider='google', model_id='gemini-1.5-pro', role='multimodal_integrator'),
        ModelConfig(name='llama', provider='local', model_id='ollama/llama3.1', role='pattern_matcher'),
        ModelConfig(name='mixtral', provider='local', model_id='ollama/mixtral', role='ensemble_thinker'),
    ]
)

registry = ModelRegistry(mock_cfg)
clients = registry.get_all_clients()
assert len(clients) == 5
assert all(isinstance(c, MockLLMClient) for c in clients.values())

async def run():
    messages = [ChatMessage(role='user', content='Analyze this TBI case.')]
    resp = await clients['gpt4'].complete(messages)
    assert len(resp.content) > 50
    assert resp.model == 'gpt-4o'
    print('gpt4 mock response:', resp.content[:80], '...')

    # All 5 agents respond
    for name, client in clients.items():
        r = await client.complete(messages)
        assert len(r.content) > 20, f'{name} response too short'

    print('ALL CHECKS PASSED')

asyncio.run(run())
"
```
