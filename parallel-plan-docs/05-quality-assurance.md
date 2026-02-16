# Agent Task: Quality Assurance Module
**Wave 2 — Depends on: 01 (config + types). Run after Wave 1 completes.**

---

## Your Job

Implement the **quality assurance module** — audit trail, explainability, confidence scoring, and report formatting. These are the components that make the pipeline production-auditable and meet healthcare compliance requirements.

---

## Project Context

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

---

## Dependencies (these will exist when this runs)

```python
from src.mh_research.config.types import (
    AuditEvent, AgentDraft, AgentVote, ConsensusResult, PipelineOutput, DomainCase
)
```

---

## Files to Create

### 1. `src/mh_research/quality/audit_trail.py`

Append-only JSONL audit log. Every pipeline event is recorded here.

```python
class AuditTrail:
    """
    Append-only event log for full pipeline auditability.
    Writes to a JSONL file (one JSON object per line).
    Supports replaying a case's full execution history.
    Designed for healthcare regulatory compliance.
    """

    def __init__(self, output_dir: str | Path = "data/audit_trails"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._current_file: Path | None = None
        self._file_handle = None
        self._event_count = 0

    def start_case(self, case_id: str) -> Path:
        """
        Open a new JSONL file for the given case_id.
        File name: audit_{case_id}_{timestamp}.jsonl
        Returns the file path.
        """

    def log(self, event: AuditEvent) -> None:
        """
        Append an AuditEvent to the current file as a JSON line.
        If no case is open (start_case not called), creates a default file.
        Thread-safe: use a threading.Lock.
        """

    def close(self) -> None:
        """Close the current file handle."""

    def replay(self, case_id: str) -> list[AuditEvent]:
        """
        Load and replay all events for a case_id.
        Scans output_dir for files matching audit_{case_id}_*.jsonl.
        Returns events sorted by timestamp.
        """

    def get_rounds_summary(self, case_id: str) -> list[dict]:
        """
        Return a list of round-level summaries:
        [{round_number, agreement_score, stability_counter, drafts_count}]
        Parsed from the audit trail.
        """

    @property
    def current_file_path(self) -> str | None:
        return str(self._current_file) if self._current_file else None

    def __enter__(self) -> "AuditTrail":
        return self

    def __exit__(self, *_) -> None:
        self.close()
```

**Event types to log (document in docstring):**
- `"case_start"` — case ingested by pipeline
- `"rag_retrieval"` — RAG query and result counts
- `"agent_draft"` — initial draft per agent
- `"round_start"` / `"round_end"` — debate round boundaries
- `"collaborative_response"` — each agent's collaborative phase output
- `"adversarial_response"` — each agent's adversarial phase output
- `"controller_nudge"` — nudge prompt sent
- `"vote_cast"` — each agent's structured vote
- `"consensus_reached"` / `"escalation_triggered"` — termination events
- `"report_generated"` — final output
- `"validation_result"` — report schema validation result

### 2. `src/mh_research/quality/explainability.py`

Extract and structure reasoning traces, citations, and per-claim confidence.

```python
class ExplainabilityModule:
    """
    Extracts structured explainability artifacts from pipeline outputs.
    Required for healthcare transparency requirements.
    """

    def extract_reasoning_trace(self, draft: AgentDraft) -> list[ReasoningStep]:
        """
        Parse draft.reasoning_trace (list of strings) into structured ReasoningStep objects.
        If reasoning_trace is empty, attempt to extract numbered steps from draft.content.
        """

    def extract_citations(
        self,
        draft: AgentDraft,
        known_test_names: list[str] | None = None,
    ) -> list[Citation]:
        """
        Extract test score references, DSM-5 codes, and literature references from draft.content.
        Uses regex patterns to find patterns like:
        - "WMI = 92" or "WMI=92 (30th percentile)"
        - "DSM-5 331.83" or "(DSM-5-TR)"
        - "APA guidelines" or "(Source: ...)"
        Returns list of Citation objects.
        """

    def compute_claim_confidence(
        self,
        claim: str,
        supporting_votes: list[AgentVote],
        weight_tracker_weights: dict[str, float],
    ) -> float:
        """
        For a specific claim, compute confidence as weighted fraction of votes that support it.
        """

    def build_explanation_report(
        self,
        output: PipelineOutput,
        agent_drafts: list[AgentDraft],
        votes: list[AgentVote],
        weights: dict[str, float],
    ) -> ExplanationReport:
        """
        Build a full structured explanation for a PipelineOutput.
        """

@dataclass
class ReasoningStep:
    step_number: int
    description: str
    evidence: list[str]     # specific test scores or facts cited
    conclusion: str

@dataclass
class Citation:
    citation_type: str      # "test_score", "dsm5_code", "guideline", "literature"
    text: str               # raw citation text
    normalized: str         # standardized form (e.g., "WMI = 92 (30th percentile)")
    agent_id: str

class ExplanationReport(BaseModel):
    case_id: str
    reasoning_steps: list[ReasoningStep]
    citations: list[Citation]
    per_agent_confidence: dict[str, float]
    overall_confidence: float
    key_evidence: list[str]         # top 5 pieces of supporting evidence
    key_uncertainties: list[str]    # top 3 unresolved points
```

### 3. `src/mh_research/quality/confidence_scorer.py`

Compute the final output confidence score from multiple signals.

```python
class ConfidenceScorer:
    """
    Compute final output confidence from four signals:
    1. Weighted vote distribution (higher agreement = higher confidence)
    2. Stability score from ConsensusResult (stable debate = higher confidence)
    3. Agent self-reported confidence (mean of individual confidence values)
    4. Convergence rate (reaching consensus early = higher confidence)
    """

    WEIGHTS = {
        "agreement": 0.40,
        "stability": 0.25,
        "agent_self_report": 0.20,
        "convergence_rate": 0.15,
    }

    def score(
        self,
        consensus_result: ConsensusResult,
        max_rounds: int = 5,
    ) -> float:
        """
        Compute final confidence score (0–1).

        convergence_rate = 1 - (rounds_taken - 1) / max_rounds
        (reaching consensus in round 1 = 1.0, round 5 = lower)
        """
        agreement = consensus_result.agreement_score
        stability = consensus_result.stability_score
        agent_self = (
            sum(v.confidence for v in consensus_result.all_votes) /
            len(consensus_result.all_votes)
            if consensus_result.all_votes else 0.5
        )
        convergence = 1.0 - (consensus_result.rounds_taken - 1) / max(1, max_rounds)

        return (
            self.WEIGHTS["agreement"] * agreement +
            self.WEIGHTS["stability"] * stability +
            self.WEIGHTS["agent_self_report"] * agent_self +
            self.WEIGHTS["convergence_rate"] * convergence
        )

    def requires_human_review(self, confidence: float, threshold: float = 0.65) -> bool:
        """Return True if confidence is too low for unsupervised output."""
        return confidence < threshold
```

### 4. `src/mh_research/quality/formatter.py`

Validate and format domain-specific reports.

```python
class ReportValidationError(ValueError):
    """Raised when a report fails schema validation."""
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(f"Report validation failed: {errors}")

class ReportFormatter:
    """
    Validate agent output against the domain report schema and format it.
    Domain-agnostic: works with any domain that has a registered report model.
    """

    def __init__(self, domain: "BaseDomain"):
        self._domain = domain

    def validate_and_format(
        self,
        raw_output: str | dict,
        case_id: str = "",
        confidence: float = 0.5,
    ) -> dict:
        """
        Parse raw_output into a domain report dict.
        If raw_output is a string, attempt to extract sections via regex/parsing.
        Validate the result against the domain's report model.
        Raises ReportValidationError if validation fails.
        Returns the validated report as a dict.
        """

    def extract_sections_from_text(self, text: str) -> dict[str, str]:
        """
        Parse a free-form text report into section dicts.
        Looks for section headers (ALL CAPS lines, numbered sections, or known section names).
        Falls back to splitting by double-newline if no headers found.
        For neuropsychology, maps extracted text to the 11 known section names.
        """

    def format_for_display(self, report_dict: dict) -> str:
        """
        Format a validated report dict as a clean human-readable string
        using the domain's report model's to_text() method if available.
        """
```

---

## `src/mh_research/quality/__init__.py`

Export: `AuditTrail`, `ExplainabilityModule`, `ConfidenceScorer`, `ReportFormatter`, `ReportValidationError`

---

## Implementation Rules

1. `AuditTrail` must be **thread-safe** (use `threading.Lock` around file writes).
2. `AuditTrail.log()` must never raise — catch all exceptions internally and log to stderr.
3. `ExplainabilityModule.extract_citations()` uses regex, not LLM calls.
4. `ConfidenceScorer.WEIGHTS` must sum to 1.0 — add an assertion in `__init__`.
5. `ReportFormatter` should be lenient on parsing (return partial report rather than crashing) but strict on validation (call `domain.validate_report()` and raise if invalid).
6. All classes must work without real LLM calls.

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import tempfile, os
from src.mh_research.config.types import AuditEvent, AgentDraft, AgentVote, ConsensusResult
from src.mh_research.quality import AuditTrail, ExplainabilityModule, ConfidenceScorer

# AuditTrail
with tempfile.TemporaryDirectory() as tmpdir:
    trail = AuditTrail(output_dir=tmpdir)
    trail.start_case('TEST-001')
    trail.log(AuditEvent(case_id='TEST-001', event_type='case_start', payload={'domain': 'neuropsychology'}))
    trail.log(AuditEvent(case_id='TEST-001', event_type='round_start', round_number=1, payload={}))
    trail.log(AuditEvent(case_id='TEST-001', event_type='consensus_reached', round_number=1, payload={'agreement': 0.87}))
    trail.close()

    events = trail.replay('TEST-001')
    assert len(events) == 3
    assert events[0].event_type == 'case_start'
    assert events[2].event_type == 'consensus_reached'

# ExplainabilityModule
from src.mh_research.quality import ExplainabilityModule
exp = ExplainabilityModule()
draft = AgentDraft(
    agent_id='gpt4', agent_role='analytical_reasoner', round_number=1,
    content='WMI = 92 (30th percentile) indicates working memory deficit. DSM-5 331.83 Mild NCD applies.',
    reasoning_trace=['1. Review test scores', '2. Apply DSM-5 criteria', '3. Conclude diagnosis'],
    confidence=0.88,
)
citations = exp.extract_citations(draft)
assert any(c.citation_type == 'test_score' for c in citations), citations
assert any(c.citation_type == 'dsm5_code' for c in citations), citations

steps = exp.extract_reasoning_trace(draft)
assert len(steps) >= 3

# ConfidenceScorer
scorer = ConfidenceScorer()
assert abs(sum(scorer.WEIGHTS.values()) - 1.0) < 1e-6

result = ConsensusResult(
    reached=True,
    agreement_score=0.87,
    rounds_taken=2,
    stability_score=0.8,
    final_draft=draft,
    all_votes=[
        AgentVote(agent_id='gpt4', vote_weight=0.2, position='Mild NCD', confidence=0.88,
                  supporting_arguments=[], dissenting_arguments=[]),
    ],
    requires_escalation=False,
)
conf = scorer.score(result, max_rounds=5)
assert 0 < conf <= 1, conf
assert not scorer.requires_human_review(conf)

print('ALL CHECKS PASSED')
"
```
