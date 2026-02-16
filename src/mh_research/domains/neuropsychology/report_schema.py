"""Neuropsychological evaluation report schema (Pydantic v2)."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field, model_validator


class ReportValidationError(ValueError):
    """Raised when required report sections are missing or invalid."""


class ReportSection(BaseModel):
    """A single section in a neuropsychological report."""

    content: str
    citations: list[str] = []
    confidence: float = 0.5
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
    dsm5_codes: list[str] = []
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
            "diagnostic_impressions", "recommendations",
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
        for field_name, label in labels.items():
            section = getattr(self, field_name)
            sections.append(f"\n{label}\n{'=' * len(label)}\n{section.content}")
            if section.citations:
                sections.append(f"[Citations: {', '.join(section.citations)}]")
        if self.dsm5_codes:
            sections.append(f"\nDSM-5 CODES: {', '.join(self.dsm5_codes)}")
        sections.append(f"\nPRIMARY DIAGNOSIS: {self.primary_diagnosis}")
        return "\n".join(sections)
