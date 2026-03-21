"""Financial analysis report schema."""

from pydantic import BaseModel, model_validator


class FinancialReportSection(BaseModel):
    content: str
    cited_figures: list[str] = []  # e.g., ["Revenue Q3 2025: $12.4M", "YoY: +18%"]
    confidence: float = 0.5
    word_count: int = 0

    @model_validator(mode="after")
    def compute_word_count(self):
        self.word_count = len(self.content.split())
        return self


class FinancialAnalysisReport(BaseModel):
    case_id: str
    company_name: str = ""
    reporting_period: str = ""  # e.g., "Q3 2025" or "FY 2024"
    report_type: str = ""  # e.g., "10-K", "10-Q", "Annual Report"
    revenue_analysis: FinancialReportSection
    cost_structure: FinancialReportSection
    risk_factors: FinancialReportSection
    compliance: FinancialReportSection
    recommendations: FinancialReportSection
    forecasting: FinancialReportSection

    def required_sections(self) -> list[str]:
        return [
            "revenue_analysis",
            "cost_structure",
            "risk_factors",
            "compliance",
            "recommendations",
            "forecasting",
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
            ("REVENUE ANALYSIS", self.revenue_analysis),
            ("COST STRUCTURE", self.cost_structure),
            ("RISK FACTORS", self.risk_factors),
            ("REGULATORY COMPLIANCE", self.compliance),
            ("RECOMMENDATIONS", self.recommendations),
            ("FORECASTING NOTES", self.forecasting),
        ]
        parts = [
            f"FINANCIAL ANALYSIS REPORT\nCompany: {self.company_name}\n"
            f"Period: {self.reporting_period}\nReport Type: {self.report_type}\n"
        ]
        for title, section in sections:
            parts.append(f"\n## {title}\n{section.content}")
            if section.cited_figures:
                parts.append(
                    f"\nCited figures: {', '.join(section.cited_figures)}"
                )
            parts.append(f"\nConfidence: {section.confidence:.2f}")
        return "\n".join(parts)
