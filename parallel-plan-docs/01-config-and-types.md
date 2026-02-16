# Agent Task: Config System & Core Runtime Types
**Wave 1 — No dependencies. Run this first (in parallel with 02, 10, 11).**

---

## Your Job

You are implementing the **configuration system and shared runtime data types** for a multi-agent LLM research pipeline called `mh-agentic-research`. This is the foundational module — every other module in the project imports from it. Get it right and complete.

---

## Project Context

**What this project is:** A research prototype that transforms general-purpose LLMs into domain experts through:
1. PEFT fine-tuning + Graph RAG knowledge base
2. A 5-agent cohort (GPT-4, Claude, Gemini, LLaMA, Mixtral) with distinct reasoning roles
3. A hybrid debate-consensus engine (collaborative + adversarial phases, 80% threshold, max 5 rounds)
4. Neuropsychology as the proof-of-concept domain

**What's already done:** The project scaffolding exists. Directory structure, `pyproject.toml`, YAML configs, and empty `__init__.py` files are all in place. You only need to write Python code.

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

**Python version:** 3.11+. Use Pydantic v2 syntax throughout.

---

## Files to Create

### 1. `src/mh_research/config/models.py`

All Pydantic v2 configuration models. This is the single source of truth for all tuneable parameters.

```python
# Key classes to implement (expand each fully):

class ModelConfig(BaseModel):
    name: str                    # "gpt4", "claude", "gemini", "llama", "mixtral"
    provider: Literal["openai", "anthropic", "google", "local"]
    model_id: str                # exact API/Ollama model string
    role: Literal["analytical_reasoner", "cautious_synthesizer",
                  "multimodal_integrator", "pattern_matcher", "ensemble_thinker"]
    max_tokens: int = 4096
    temperature: float = 0.7
    is_mock: bool = False        # set True to force MockLLMClient regardless of mock_mode

class LoRAConfig(BaseModel):
    rank: int = 16
    alpha: int = 32
    dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"
    target_modules: list[str] = ["q_proj", "v_proj", "k_proj", "o_proj"]
    learning_rate: float = 3e-4
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048

class CurriculumLevel(BaseModel):
    name: str           # "elementary", "middle", "high_school", "undergraduate", "graduate", "phd"
    complexity_score: int         # 1–6
    description: str
    reasoning_depth: int          # minimum CoT steps required
    sample_count: int
    case_filters: dict[str, Any] = {}

class TrainingConfig(BaseModel):
    cross_model_observation: bool = False
    joint_training: bool = False
    knowledge_strategy: Literal["shared", "separate", "hybrid"] = "separate"
    max_curriculum_level: str = "phd"
    peft: LoRAConfig = Field(default_factory=LoRAConfig)

class ConsensusConfig(BaseModel):
    threshold: float = 0.80       # 0–1 weighted agreement required
    max_rounds: int = 5
    stability_window: int = 2     # consecutive rounds without position change
    collaborative_turns: int = 1
    adversarial_turns: int = 1
    weight_decay: float = 0.95    # EMA decay for reliability/accuracy

    @field_validator("threshold")
    @classmethod
    def threshold_in_range(cls, v: float) -> float:
        if not 0.0 < v <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        return v

class RAGConfig(BaseModel):
    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    graph_max_hops: int = 2
    collection_prefix: str = "mh_research"

class PipelineConfig(BaseModel):
    domain: str = "neuropsychology"
    experiment_name: str = "default"
    mock_mode: bool = True        # SAFE DEFAULT: no real API calls
    models: list[ModelConfig]
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    consensus: ConsensusConfig = Field(default_factory=ConsensusConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
```

### 2. `src/mh_research/config/loader.py`

Load YAML config + apply env var overrides + validate with Pydantic.

```python
# Key function signatures:

def load_config(
    config_path: str | Path = "configs/default.yaml",
    domain_override: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """
    Load config from YAML, merge domain-specific overrides
    (configs/domains/<domain>.yaml if it exists), apply env var overrides
    (MH_ prefix, e.g. MH_MOCK_MODE=false → mock_mode=False),
    apply any explicit overrides dict, then validate via Pydantic.
    """

def get_mock_config() -> PipelineConfig:
    """Return a minimal valid PipelineConfig with mock_mode=True and all 5 models."""
```

**Env var override convention:** `MH_MOCK_MODE`, `MH_CONSENSUS_THRESHOLD`, `MH_MAX_ROUNDS`, `MH_DOMAIN`, `MH_EXPERIMENT_NAME`. Use `python-dotenv` to load `.env` file if present. Flat env vars map to nested config keys by a simple lookup table (don't do recursive parsing — just map the handful of overrideable keys explicitly).

### 3. `src/mh_research/config/types.py`

All shared runtime data types used across modules. These are **not** config — they are the live data flowing through the pipeline at inference time.

```python
# Implement all of these as Pydantic BaseModel or dataclass (prefer BaseModel for serialization):

@dataclass
class ChatMessage:
    role: Literal["system", "user", "assistant"]
    content: str

@dataclass
class LLMResponse:
    content: str
    model: str
    usage: dict[str, int]   # {"prompt_tokens": N, "completion_tokens": N}
    latency_ms: float

class FineTuneDataset(BaseModel):
    name: str
    examples: list[dict[str, str]]  # [{"prompt": ..., "completion": ...}]
    domain: str

class FineTuneJob(BaseModel):
    job_id: str
    model_name: str
    status: Literal["pending", "running", "succeeded", "failed", "stub"]
    adapter_path: str | None = None
    error: str | None = None

class TrainingCase(BaseModel):
    case_id: str
    domain: str
    curriculum_level: str
    input_text: str
    expected_output: str
    reasoning_trace: list[str] = []
    metadata: dict[str, Any] = {}

class DomainCase(BaseModel):
    case_id: str
    domain: str
    raw_input: str
    structured_data: dict[str, Any] = {}
    metadata: dict[str, Any] = {}

class AgentDraft(BaseModel):
    agent_id: str
    agent_role: str
    round_number: int
    content: str
    reasoning_trace: list[str] = []
    citations: list[str] = []
    confidence: float = 0.5         # 0.0–1.0
    position_hash: str = ""         # MD5 of core position for stability detection

    @model_validator(mode="after")
    def compute_position_hash(self) -> "AgentDraft":
        if not self.position_hash and self.content:
            import hashlib
            self.position_hash = hashlib.md5(self.content.encode()).hexdigest()
        return self

class AgentVote(BaseModel):
    agent_id: str
    vote_weight: float              # normalized 0–1
    position: str                   # brief statement of agent's position
    confidence: float
    supporting_arguments: list[str] = []
    dissenting_arguments: list[str] = []

class ConsensusResult(BaseModel):
    reached: bool
    agreement_score: float          # weighted fraction 0–1
    rounds_taken: int
    final_draft: AgentDraft
    all_votes: list[AgentVote] = []
    requires_escalation: bool = False
    stability_score: float = 0.0    # 0=unstable, 1=fully stable

class RetrievalResult(BaseModel):
    query: str
    chunks: list[str] = []
    chunk_ids: list[str] = []
    relevance_scores: list[float] = []
    graph_paths: list[list[str]] = []   # node ID sequences from graph traversal
    entity_context: dict[str, Any] = {}

class PipelineOutput(BaseModel):
    case_id: str
    domain: str
    report: dict[str, Any]              # validated domain-specific report
    consensus: ConsensusResult
    confidence: float
    audit_trail_path: str = ""
    escalated: bool = False
    processing_time_ms: float = 0.0

class AuditEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    case_id: str
    event_type: str   # "draft", "vote", "round_start", "round_end", "consensus", "escalation", "output"
    agent_id: str | None = None
    round_number: int | None = None
    payload: dict[str, Any] = {}
```

Also add a `HumanReviewPackage` model for escalation:

```python
class HumanReviewPackage(BaseModel):
    case_id: str
    domain: str
    original_case: DomainCase
    all_rounds: list[dict[str, Any]]    # serialized DebateRound records
    final_votes: list[AgentVote]
    disagreement_summary: str
    per_agent_final_positions: dict[str, str]
    recommended_actions: list[str]
    escalation_reason: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
```

---

## Implementation Rules

1. **Pydantic v2 syntax throughout** — use `model_validator(mode="after")`, `field_validator`, `Field(default_factory=...)`, not v1 `@validator`.
2. **No circular imports** — `config/types.py` must not import from any other `mh_research` module.
3. **`config/models.py`** must not import from `config/types.py` — they are separate concerns (config vs runtime data).
4. **`config/__init__.py`** should re-export: `from .models import PipelineConfig, ModelConfig, ConsensusConfig, TrainingConfig, RAGConfig` and `from .types import DomainCase, AgentDraft, AgentVote, ConsensusResult, PipelineOutput, AuditEvent, RetrievalResult, HumanReviewPackage, ChatMessage, LLMResponse, FineTuneJob, FineTuneDataset, TrainingCase`.
5. Make all models JSON-serializable (`model.model_dump()` must work).
6. Add docstrings to every class (one-line minimum).

---

## Verification

After writing, verify by running this from the project root:

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
from src.mh_research.config import PipelineConfig, DomainCase, AgentDraft, ConsensusResult
from src.mh_research.config.loader import load_config, get_mock_config

# Config loads and validates
cfg = load_config()
assert cfg.mock_mode == True
assert len(cfg.models) == 5
assert cfg.consensus.threshold == 0.80

# Validator catches bad threshold
try:
    from src.mh_research.config.models import ConsensusConfig
    ConsensusConfig(threshold=1.5)
    assert False, 'should have raised'
except Exception:
    pass

# Types serialize correctly
draft = AgentDraft(agent_id='gpt4', agent_role='analytical_reasoner', round_number=1, content='Test diagnosis')
assert draft.position_hash != ''
d = draft.model_dump()
assert 'position_hash' in d

cfg_mock = get_mock_config()
assert cfg_mock.mock_mode == True

print('ALL CHECKS PASSED')
"
```
