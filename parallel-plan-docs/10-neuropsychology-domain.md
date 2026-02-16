# Agent Task: Neuropsychology Domain Module
**Wave 1 — No dependencies on other Wave 1/2/3 modules. Run in parallel with 01, 02, 11.**

---

## Your Job

Implement the **neuropsychology domain module** — the domain-specific data models, clinical guidelines constants, domain configuration, and case loader. This is self-contained and only depends on Pydantic.

---

## Project Context

**What this project is:** A research prototype that transforms 5 LLMs into neuropsychology domain experts through fine-tuning + RAG, then has them debate cases to produce clinical reports. The neuropsychology domain is the proof-of-concept.

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

**What's already done:** Directory structure, `__init__.py` files, YAML configs, and a sample case file at `data/cases/sample_case.json` all exist.

---

## Shared Types (assume these exist from doc 01)

```python
from src.mh_research.config.types import DomainCase
```

---

## Files to Create

### 1. `src/mh_research/domains/base_domain.py`

Abstract base class all domains implement.

```python
from abc import ABC, abstractmethod
from typing import Any

class BaseDomain(ABC):
    """Abstract base for domain configurations."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @property
    @abstractmethod
    def report_model(self) -> type: ...

    @abstractmethod
    def get_system_prompt(self) -> str:
        """Return the domain expert system prompt used by all specialist agents."""

    @abstractmethod
    def get_evaluation_criteria(self) -> dict[str, Any]:
        """Return dict of metric_name -> evaluation function or description."""

    @abstractmethod
    def validate_report(self, report: dict) -> tuple[bool, list[str]]:
        """Validate a report dict. Returns (is_valid, list_of_errors)."""

    def get_escalation_guidance(self) -> str:
        """Domain-specific guidance for human reviewers on escalated cases."""
        return "Please review the attached case and agent debate transcripts."
```

### 2. `src/mh_research/domains/neuropsychology/report_schema.py`

The 11-section neuropsychological evaluation report as a Pydantic model.

```python
class ReportSection(BaseModel):
    """A single section in a neuropsychological report."""
    content: str
    citations: list[str] = []         # references to test scores, literature, guidelines
    confidence: float = 0.5           # agent's confidence in this section (0–1)
    word_count: int = 0

    @model_validator(mode="after")
    def compute_word_count(self) -> "ReportSection":
        self.word_count = len(self.content.split())
        return self

class NeuropsychReport(BaseModel):
    """
    Full neuropsychological evaluation report following APA reporting guidelines.
    All 11 sections are required for a complete report.
    """
    referral_reason: ReportSection
    background_history: ReportSection
    behavioral_observations: ReportSection
    tests_administered: ReportSection
    cognitive_functioning: ReportSection
    memory_functioning: ReportSection
    language_functioning: ReportSection
    attention_executive: ReportSection
    emotional_behavioral: ReportSection
    diagnostic_impressions: ReportSection
    recommendations: ReportSection

    # Metadata
    dsm5_codes: list[str] = []         # e.g. ["331.83", "296.22"]
    primary_diagnosis: str = ""
    confidence_overall: float = 0.5
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    case_id: str = ""
    agent_cohort_version: str = "1.0"

    @property
    def required_sections(self) -> list[str]:
        return [
            "referral_reason", "background_history", "behavioral_observations",
            "tests_administered", "cognitive_functioning", "memory_functioning",
            "language_functioning", "attention_executive", "emotional_behavioral",
            "diagnostic_impressions", "recommendations"
        ]

    @property
    def completeness_score(self) -> float:
        """Fraction of sections with >=50 words."""
        filled = sum(
            1 for s in self.required_sections
            if getattr(self, s).word_count >= 50
        )
        return filled / len(self.required_sections)

    def to_text(self) -> str:
        """Render report as a formatted text string."""
        sections = []
        labels = {
            "referral_reason": "REASON FOR REFERRAL",
            "background_history": "BACKGROUND AND HISTORY",
            "behavioral_observations": "BEHAVIORAL OBSERVATIONS",
            "tests_administered": "TESTS ADMINISTERED",
            "cognitive_functioning": "COGNITIVE FUNCTIONING",
            "memory_functioning": "MEMORY FUNCTIONING",
            "language_functioning": "LANGUAGE FUNCTIONING",
            "attention_executive": "ATTENTION AND EXECUTIVE FUNCTIONING",
            "emotional_behavioral": "EMOTIONAL AND BEHAVIORAL FUNCTIONING",
            "diagnostic_impressions": "DIAGNOSTIC IMPRESSIONS",
            "recommendations": "RECOMMENDATIONS",
        }
        for field, label in labels.items():
            section = getattr(self, field)
            sections.append(f"\n{label}\n{'='*len(label)}\n{section.content}")
            if section.citations:
                sections.append(f"[Citations: {', '.join(section.citations)}]")
        if self.dsm5_codes:
            sections.append(f"\nDSM-5 CODES: {', '.join(self.dsm5_codes)}")
        sections.append(f"\nPRIMARY DIAGNOSIS: {self.primary_diagnosis}")
        return "\n".join(sections)
```

Also implement `ReportValidationError(ValueError)` raised when required sections are missing.

### 3. `src/mh_research/domains/neuropsychology/guidelines.py`

Clinical reference constants used in guideline adherence evaluation. This is a pure data module — no classes, just well-organized constants.

```python
# DSM-5-TR Neurocognitive Disorders
DSM5_NEUROCOGNITIVE = {
    "major_neurocognitive_disorder": {
        "code": "331.83 / F02",
        "criteria_A": "Evidence of significant cognitive decline from a previous level...",
        "criteria_B": "The cognitive deficits interfere with independence in everyday activities...",
        # ... full criteria
    },
    "mild_neurocognitive_disorder": {
        "code": "331.83 / G31.84",
        "criteria_A": "Evidence of modest cognitive decline from a previous level of performance...",
        "criteria_B": "The cognitive deficits do not interfere with independence...",
        # ... full criteria
    },
    "tbi_specifier": {
        "code": ".02",
        "criteria": "The disturbance is the direct pathophysiological consequence of a traumatic brain injury...",
    },
}

# WAIS-IV Index Score Interpretation
WAIS_IV_INTERPRETATION = {
    "percentile_ranges": {
        "extremely_low": (None, 2),
        "borderline": (2, 9),
        "low_average": (9, 25),
        "average": (25, 75),
        "high_average": (75, 91),
        "superior": (91, 98),
        "very_superior": (98, None),
    },
    "index_abbreviations": {
        "FSIQ": "Full Scale IQ",
        "VCI": "Verbal Comprehension Index",
        "PRI": "Perceptual Reasoning Index",
        "WMI": "Working Memory Index",
        "PSI": "Processing Speed Index",
    },
    "tbi_sensitive_indices": ["WMI", "PSI"],  # Most commonly impaired in TBI
}

# WMS-IV Memory Index Interpretation
WMS_IV_INTERPRETATION = {
    "index_abbreviations": {
        "AMI": "Auditory Memory Index",
        "VMI": "Visual Memory Index",
        "IMI": "Immediate Memory Index",
        "DMI": "Delayed Memory Index",
    },
}

# Standard score classification (applies to WAIS, WMS, and other standardized tests)
STANDARD_SCORE_CLASSIFICATIONS = {
    range(130, 200): "Extremely High",
    range(120, 130): "Very High",
    range(110, 120): "High Average",
    range(90, 110): "Average",
    range(80, 90): "Low Average",
    range(70, 80): "Borderline",
    range(0, 70): "Extremely Low",
}

# Recommended report sections per APA neuropsychology reporting guidelines
APA_REQUIRED_REPORT_SECTIONS = [
    "referral_reason",
    "background_history",
    "behavioral_observations",
    "tests_administered",
    "cognitive_functioning",
    "memory_functioning",
    "language_functioning",
    "attention_executive",
    "emotional_behavioral",
    "diagnostic_impressions",
    "recommendations",
]

# Post-concussion syndrome / mild TBI typical deficit pattern
MILD_TBI_TYPICAL_PROFILE = {
    "commonly_impaired": ["WMI", "PSI", "TMT_B", "verbal_fluency"],
    "typically_preserved": ["VCI", "crystallized_knowledge", "remote_memory"],
    "variable": ["PRI", "AMI", "VMI"],
    "confounds_to_consider": ["depression", "anxiety", "sleep_disruption", "pain", "effort"],
    "expected_recovery": "Most deficits resolve within 3–12 months; persistent deficits >12mo warrant further workup",
}

# Trail Making Test normative ranges (age-corrected, approximate)
TMT_NORMS = {
    "Part_A_avg_seconds": 29,
    "Part_B_avg_seconds": 75,
    "B_over_A_ratio_normal_max": 3.0,  # B/A ratio >3 suggests executive dysfunction
}

def classify_standard_score(score: int) -> str:
    """Return classification label for a standard score (mean=100, SD=15)."""
    for range_, label in STANDARD_SCORE_CLASSIFICATIONS.items():
        if score in range_:
            return label
    return "Unknown"

def interpret_percentile(percentile: float) -> str:
    """Return descriptive label for a percentile rank."""
    for (low, high), label in WAIS_IV_INTERPRETATION["percentile_ranges"].items():
        low_ok = low is None or percentile >= low
        high_ok = high is None or percentile < high
        if low_ok and high_ok:
            return label
    return "Unknown"
```

### 4. `src/mh_research/domains/neuropsychology/domain.py`

Domain registration class implementing `BaseDomain`.

```python
class NeuropsychologyDomain(BaseDomain):
    """
    Neuropsychology domain configuration.
    Registers report schema, clinical guidelines, evaluation criteria,
    and agent system prompt for the neuropsychology proof-of-concept.
    """

    @property
    def name(self) -> str:
        return "neuropsychology"

    @property
    def report_model(self) -> type:
        return NeuropsychReport

    def get_system_prompt(self) -> str:
        return """You are an expert neuropsychologist with board certification and 15+ years of clinical experience evaluating patients with traumatic brain injury, neurodegenerative conditions, developmental disorders, and psychiatric comorbidities.

You conduct comprehensive neuropsychological evaluations following APA reporting guidelines and DSM-5-TR diagnostic criteria. Your assessments are evidence-based, cite specific test scores with percentile rankings, consider normative data and premorbid estimates, and provide clinically actionable recommendations.

When analyzing a case:
1. Identify the referral question and map all available data to it
2. Compare each test score to age/education-corrected norms
3. Look for convergent evidence across multiple tests for each cognitive domain
4. Consider confounding factors (depression, anxiety, sleep, effort/validity)
5. Apply DSM-5-TR criteria explicitly when formulating diagnoses
6. Distinguish primary deficits from secondary or confounded findings
7. Provide specific, implementable recommendations

Always cite specific test scores (e.g., 'WMI = 92, 30th percentile, Low Average range') rather than vague references."""

    def get_evaluation_criteria(self) -> dict[str, Any]:
        return {
            "diagnostic_accuracy": "Does the primary diagnosis match DSM-5-TR criteria for the case?",
            "report_completeness": "Are all 11 APA-required sections present with >=50 words each?",
            "guideline_adherence": "Are DSM-5-TR codes cited? Are test scores referenced with percentiles?",
            "hallucination_rate": "Are all cited test scores actually present in the case data?",
            "clinical_actionability": "Are recommendations specific and implementable?",
        }

    def validate_report(self, report: dict) -> tuple[bool, list[str]]:
        """Validate a report dict against NeuropsychReport schema."""
        errors = []
        try:
            nr = NeuropsychReport(**report)
            if nr.completeness_score < 1.0:
                missing = [s for s in nr.required_sections
                           if getattr(nr, s).word_count < 50]
                errors.append(f"Sections with <50 words: {missing}")
            if not nr.dsm5_codes:
                errors.append("No DSM-5 codes provided")
            if not nr.primary_diagnosis:
                errors.append("Primary diagnosis not specified")
        except Exception as e:
            errors.append(f"Schema validation error: {e}")
        return len(errors) == 0, errors

    def get_escalation_guidance(self) -> str:
        return """NEUROPSYCHOLOGY ESCALATION — HUMAN REVIEW REQUIRED

The AI agent cohort did not reach consensus (≥85% agreement) within 5 debate rounds.
Please review:
1. The agent debate transcripts to identify the key point of disagreement
2. Whether the disagreement reflects genuine clinical ambiguity or agent hallucination
3. Whether additional testing or collateral history would resolve the uncertainty
4. DSM-5-TR differential diagnosis criteria for the competing hypotheses

This case should not be used for clinical decision-making without expert review."""
```

### 5. `src/mh_research/domains/neuropsychology/case_loader.py`

Load and validate neuropsych case JSON files.

```python
class CaseLoader:
    """Load and validate neuropsychological evaluation cases."""

    def __init__(self, schema_path: str | Path | None = None):
        self._schema_path = schema_path or Path("data/cases/schemas/neuropsych_case.json")
        self._schema = self._load_schema()

    def _load_schema(self) -> dict | None:
        """Load JSON Schema for case validation. Returns None if file not found."""

    def load(self, case_path: str | Path) -> DomainCase:
        """Load a single case from a JSON file. Validates against schema if available."""

    def load_batch(self, cases_dir: str | Path) -> list[DomainCase]:
        """Load all .json files from a directory."""

    def load_sample(self) -> DomainCase:
        """Load the built-in sample case (data/cases/sample_case.json)."""

    def validate(self, case_data: dict) -> tuple[bool, list[str]]:
        """Validate case_data against the JSON schema. Returns (is_valid, errors)."""
```

---

## `src/mh_research/domains/neuropsychology/__init__.py`

Export: `NeuropsychologyDomain`, `NeuropsychReport`, `ReportSection`, `ReportValidationError`, `CaseLoader`

---

## Implementation Rules

1. Use Pydantic v2 syntax throughout.
2. `guidelines.py` is pure data — no classes, no Pydantic, just constants + two utility functions.
3. `NeuropsychReport.to_text()` must produce a clean human-readable string suitable for clinical review.
4. Case loading must not crash on missing optional fields — use sensible defaults.
5. Add `# noqa` or skip linting complaints on the large constant dicts.

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
from src.mh_research.domains.neuropsychology import (
    NeuropsychologyDomain, NeuropsychReport, ReportSection, CaseLoader
)
from src.mh_research.domains.neuropsychology.guidelines import (
    classify_standard_score, interpret_percentile, MILD_TBI_TYPICAL_PROFILE
)

# Domain basics
domain = NeuropsychologyDomain()
assert domain.name == 'neuropsychology'
prompt = domain.get_system_prompt()
assert len(prompt) > 200

# Report model
section = ReportSection(content='Patient was referred for neuropsychological evaluation ' * 5)
assert section.word_count > 30

report = NeuropsychReport(
    referral_reason=ReportSection(content='Post-TBI cognitive evaluation. ' * 5),
    background_history=ReportSection(content='45-year-old attorney. ' * 10),
    behavioral_observations=ReportSection(content='Cooperative and punctual. ' * 5),
    tests_administered=ReportSection(content='WAIS-IV, WMS-IV, TMT, verbal fluency. ' * 3),
    cognitive_functioning=ReportSection(content='FSIQ=108 (67th pct). WMI=92 (30th pct). PSI=88 (21st pct). ' * 3),
    memory_functioning=ReportSection(content='Auditory and visual memory within average range. ' * 4),
    language_functioning=ReportSection(content='BNT 52/60, mild word-finding difficulty. ' * 4),
    attention_executive=ReportSection(content='TMT-B 82s (16th pct). Mild executive slowing. ' * 3),
    emotional_behavioral=ReportSection(content='PHQ-9=11 moderate depression. PCL-5=28 subclinical. ' * 3),
    diagnostic_impressions=ReportSection(content='Mild Neurocognitive Disorder following TBI. ' * 4),
    recommendations=ReportSection(content='Cognitive rehabilitation referral. Sleep evaluation. ' * 4),
    dsm5_codes=['331.83'],
    primary_diagnosis='Mild Neurocognitive Disorder (DSM-5 331.83) following mild TBI',
)
assert report.completeness_score == 1.0
text = report.to_text()
assert 'REASON FOR REFERRAL' in text
assert '331.83' in text

# Validation
is_valid, errors = domain.validate_report(report.model_dump())
assert is_valid, errors

# Guidelines
assert classify_standard_score(108) == 'Average'
assert classify_standard_score(92) == 'Average'
assert classify_standard_score(130) == 'Extremely High'
assert 'WMI' in MILD_TBI_TYPICAL_PROFILE['commonly_impaired']

# Case loader
loader = CaseLoader()
case = loader.load_sample()
assert case.case_id == 'DEMO-001'
assert case.domain == 'neuropsychology'

print('ALL CHECKS PASSED')
"
```
