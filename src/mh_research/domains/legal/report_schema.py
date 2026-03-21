"""Legal contract review report schema."""

from typing import Literal

from pydantic import BaseModel, model_validator


class LegalReportSection(BaseModel):
    content: str
    cited_clauses: list[str] = []  # Contract section references (e.g., "Section 12.3")
    risk_level: Literal["low", "medium", "high", "critical"] = "low"
    word_count: int = 0

    @model_validator(mode="after")
    def compute_word_count(self):
        self.word_count = len(self.content.split())
        return self


class LegalReviewReport(BaseModel):
    case_id: str
    contract_type: str = ""  # e.g., "SaaS Agreement", "NDA", "Employment Contract"
    governing_law: str = ""  # Jurisdiction
    parties: LegalReportSection
    obligations: LegalReportSection
    risks: LegalReportSection
    penalties: LegalReportSection
    compliance: LegalReportSection
    recommendations: LegalReportSection

    def required_sections(self) -> list[str]:
        return [
            "parties",
            "obligations",
            "risks",
            "penalties",
            "compliance",
            "recommendations",
        ]

    def completeness_score(self) -> float:
        present = sum(
            1
            for s in self.required_sections()
            if getattr(self, s).word_count >= 30
        )
        return present / len(self.required_sections())

    def to_text(self) -> str:
        sections = [
            ("CONTRACT PARTIES & DEFINITIONS", self.parties),
            ("CORE OBLIGATIONS", self.obligations),
            ("RISK ANALYSIS", self.risks),
            ("PENALTIES & REMEDIES", self.penalties),
            ("COMPLIANCE & REGULATORY", self.compliance),
            ("RECOMMENDATIONS", self.recommendations),
        ]
        parts = [
            f"CONTRACT REVIEW REPORT\nType: {self.contract_type}\nGoverning Law: {self.governing_law}\n"
        ]
        for title, section in sections:
            parts.append(f"\n## {title}\n{section.content}")
            if section.cited_clauses:
                parts.append(
                    f"\nCited clauses: {', '.join(section.cited_clauses)}"
                )
            parts.append(f"\nRisk level: {section.risk_level}")
        return "\n".join(parts)
