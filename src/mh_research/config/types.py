"""Shared runtime data types flowing through the pipeline at inference time.

These are NOT configuration — they are live data structures. This module must
not import from any other mh_research module to avoid circular imports.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


@dataclass
class ChatMessage:
    """A single message in an LLM conversation thread."""

    role: Literal["system", "user", "assistant"]
    content: str


@dataclass
class LLMResponse:
    """Raw response from an LLM client."""

    content: str
    model: str
    usage: dict[str, int]  # {"prompt_tokens": N, "completion_tokens": N}
    latency_ms: float


class FineTuneDataset(BaseModel):
    """A labelled dataset used for PEFT fine-tuning."""

    name: str
    examples: list[dict[str, str]]  # [{"prompt": ..., "completion": ...}]
    domain: str


class FineTuneJob(BaseModel):
    """Tracks the status of a fine-tuning job."""

    job_id: str
    model_name: str
    status: Literal["pending", "running", "succeeded", "failed", "stub", "not_available", "unavailable", "misconfigured"]
    adapter_path: str | None = None
    error: str | None = None


class TrainingCase(BaseModel):
    """A single training example with curriculum metadata."""

    case_id: str
    domain: str
    curriculum_level: str
    input_text: str
    expected_output: str
    reasoning_trace: list[str] = []
    metadata: dict[str, Any] = {}


class DomainCase(BaseModel):
    """A raw domain input case to be processed by the pipeline."""

    case_id: str
    domain: str
    raw_input: str
    structured_data: dict[str, Any] = {}
    metadata: dict[str, Any] = {}


class AgentDraft(BaseModel):
    """One agent's draft response for a given debate round."""

    agent_id: str
    agent_role: str
    round_number: int
    content: str
    reasoning_trace: list[str] = []
    citations: list[str] = []
    confidence: float = 0.5
    position_hash: str = ""

    @model_validator(mode="after")
    def compute_position_hash(self) -> "AgentDraft":
        """Auto-compute MD5 hash of content for stability detection."""
        if not self.position_hash and self.content:
            self.position_hash = hashlib.md5(self.content.encode()).hexdigest()
        return self


class AgentVote(BaseModel):
    """An agent's vote during the consensus scoring phase."""

    agent_id: str
    vote_weight: float
    position: str
    confidence: float
    supporting_arguments: list[str] = []
    dissenting_arguments: list[str] = []


class ConsensusResult(BaseModel):
    """The outcome of a full debate-consensus cycle."""

    reached: bool
    agreement_score: float
    rounds_taken: int
    final_draft: AgentDraft
    all_votes: list[AgentVote] = []
    requires_escalation: bool = False
    stability_score: float = 0.0
    tokens_used: int = 0  # total tokens consumed during consensus
    #: Per-round transcript: [{round, agreement, drafts, votes, summary}]. Needed by
    #: RewardExtractor._round_evolution, which is otherwise silently disabled -- the
    #: engine built this and then discarded it, so one of the three DPO pair sources
    #: could never fire.
    round_history: list[dict] = []


class RetrievalResult(BaseModel):
    """Results from the hybrid Graph RAG retrieval system."""

    query: str
    chunks: list[str] = []
    chunk_ids: list[str] = []
    relevance_scores: list[float] = []
    graph_paths: list[list[str]] = []
    entity_context: dict[str, Any] = {}


class PipelineOutput(BaseModel):
    """Final validated output from the full pipeline for a single case."""

    case_id: str
    domain: str
    report: dict[str, Any]
    consensus: ConsensusResult
    confidence: float
    audit_trail_path: str = ""
    escalated: bool = False
    processing_time_ms: float = 0.0
    total_tokens: int = 0
    total_cost_usd: float = 0.0


class AuditEvent(BaseModel):
    """An immutable audit log entry for pipeline observability."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    case_id: str
    event_type: str  # "draft", "vote", "round_start", "round_end", "consensus", "escalation", "output"
    agent_id: str | None = None
    round_number: int | None = None
    payload: dict[str, Any] = {}


class HumanReviewPackage(BaseModel):
    """Package sent for human review when consensus cannot be reached."""

    case_id: str
    domain: str
    original_case: DomainCase
    all_rounds: list[dict[str, Any]]
    final_votes: list[AgentVote]
    disagreement_summary: str
    per_agent_final_positions: dict[str, str]
    recommended_actions: list[str]
    escalation_reason: str
    created_at: datetime = Field(default_factory=datetime.utcnow)
