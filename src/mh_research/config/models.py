"""Pydantic v2 configuration models — single source of truth for all tuneable parameters."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


class ModelConfig(BaseModel):
    """Configuration for a single LLM agent in the cohort."""

    name: str
    provider: Literal["openai", "anthropic", "google", "qwen", "deepseek", "local"]
    model_id: str
    role: Literal[
        "analytical_reasoner",
        "cautious_synthesizer",
        "multimodal_integrator",
        "pattern_matcher",
        "ensemble_thinker",
    ]
    max_tokens: int = 4096
    temperature: float = 0.7
    is_mock: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoRAConfig(BaseModel):
    """Low-Rank Adaptation (LoRA) hyperparameters for PEFT fine-tuning."""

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
    """A single level in the progressive curriculum training schedule."""

    name: str
    complexity_score: int
    description: str
    reasoning_depth: int
    sample_count: int
    case_filters: dict[str, Any] = {}


class TrainingConfig(BaseModel):
    """Configuration for the PEFT fine-tuning training pipeline."""

    cross_model_observation: bool = False
    joint_training: bool = False
    knowledge_strategy: Literal["shared", "separate", "hybrid"] = "separate"
    max_curriculum_level: str = "phd"
    peft: LoRAConfig = Field(default_factory=LoRAConfig)


class ConsensusConfig(BaseModel):
    """Configuration for the hybrid debate-consensus engine."""

    threshold: float = 0.80
    max_rounds: int = 5
    stability_window: int = 2
    collaborative_turns: int = 1
    adversarial_turns: int = 1
    weight_decay: float = 0.95
    max_total_tokens: int = 0  # 0 = unlimited; >0 = hard token budget cap
    skip_nudge: bool = False   # Disable controller nudge (for ablation)

    @field_validator("threshold")
    @classmethod
    def threshold_in_range(cls, v: float) -> float:
        """Ensure threshold is in (0, 1]."""
        if not 0.0 < v <= 1.0:
            raise ValueError("threshold must be in (0, 1]")
        return v

    @field_validator("max_total_tokens")
    @classmethod
    def token_budget_non_negative(cls, v: int) -> int:
        if v < 0:
            raise ValueError("max_total_tokens must be >= 0 (0 = unlimited)")
        return v


class RAGConfig(BaseModel):
    """Configuration for the hybrid Graph RAG retrieval system."""

    embedding_model: str = "all-MiniLM-L6-v2"
    chunk_size: int = 512
    chunk_overlap: int = 64
    top_k: int = 5
    graph_max_hops: int = 2
    collection_prefix: str = "mh_research"
    include_normative_data: bool = True  # Inject domain normative constants into RAG on seeding


class RewardConfig(BaseModel):
    """Configuration for the RewardProcessor feedback loop."""

    enabled: bool = True
    rolling_window: int = 10
    retraining_threshold: float = 0.4
    accuracy_delta_scale: float = 0.5
    expert_feedback_weight: float = 2.0
    min_cases_before_retraining: int = 5


class PipelineConfig(BaseModel):
    """Top-level pipeline configuration — composes all sub-configs."""

    domain: str = "neuropsychology"
    experiment_name: str = "default"
    mock_mode: bool = True
    skip_rag: bool = False     # Disable RAG retrieval (for ablation)
    models: list[ModelConfig]
    training: TrainingConfig = Field(default_factory=TrainingConfig)
    consensus: ConsensusConfig = Field(default_factory=ConsensusConfig)
    rag: RAGConfig = Field(default_factory=RAGConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    mlflow: Optional[dict] = None
    wandb: Optional[dict] = None
