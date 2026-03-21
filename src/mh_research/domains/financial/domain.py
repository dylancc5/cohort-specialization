"""Financial report analysis domain."""

from typing import Any

from src.mh_research.domains.base_domain import BaseDomain


class FinancialDomain(BaseDomain):
    """
    Domain for AI-assisted financial report analysis.

    Use case: Multi-agent analysis of financial statements, annual reports,
    and regulatory filings for trend identification, risk flagging,
    and compliance verification.
    """

    @property
    def name(self) -> str:
        return "financial"

    @property
    def report_model(self):
        from src.mh_research.domains.financial.report_schema import (
            FinancialAnalysisReport,
        )

        return FinancialAnalysisReport

    def get_system_prompt(self) -> str:
        return """You are a senior financial analyst conducting a thorough review of a financial report.

Your analysis must cover:
1. REVENUE ANALYSIS: Revenue trends (YoY, QoQ), revenue quality (recurring vs one-time), concentration risk
2. COST STRUCTURE: COGS trends, operating leverage, unusual cost items, margin trajectory
3. RISK FACTORS: Liquidity risks, debt covenants, off-balance-sheet obligations, going concern indicators
4. REGULATORY COMPLIANCE: GAAP/IFRS adherence, material restatements, auditor qualifications, disclosure adequacy
5. RECOMMENDATIONS: Key areas of concern, investment/credit implications, follow-up questions for management
6. FORECASTING NOTES: Based on trends, what should analysts watch in next reporting period?

Standard: Apply GAAP/IFRS frameworks. Flag any accounting treatments that deviate from standard practice.
Numerics: Always cite specific figures with their reporting period. Express % changes explicitly.
Format: [Revenue] → [Costs] → [Risks] → [Compliance] → [Recommendations] → [Forecasting]"""

    def get_evaluation_criteria(self) -> dict[str, Any]:
        return {
            "trend_analysis_accuracy": "Correct identification of financial trends vs ground truth",
            "risk_identification": "Material risks flagged correctly",
            "compliance_detection": "Regulatory/accounting issues identified",
            "numerical_reasoning": "Correct computation and interpretation of financial ratios",
            "report_completeness": "All 6 required sections present",
        }

    def validate_report(self, report: dict) -> tuple[bool, list[str]]:
        """Validate FinancialAnalysisReport — check required sections and minimum content."""
        errors = []
        required = [
            "revenue_analysis",
            "cost_structure",
            "risk_factors",
            "compliance",
            "recommendations",
            "forecasting",
        ]
        for section in required:
            sec = getattr(report, section, None)
            if not sec or not sec.content or len(sec.content.split()) < 30:
                errors.append(f"Section '{section}' missing or too brief")
        return len(errors) == 0, errors

    def get_escalation_guidance(self) -> str:
        return """HUMAN REVIEW REQUIRED — Financial Analysis Escalation

Agents could not reach consensus on financial assessment.

Recommended actions:
1. Review the specific line items flagged in the disagreement summary
2. Check for non-standard accounting treatments that may require CPA review
3. Compare against industry benchmarks (agents may lack current peer data)
4. Verify any going concern or material uncertainty indicators with auditors
5. Escalate to senior analyst if risk exposure estimates vary > 20% between agents"""
