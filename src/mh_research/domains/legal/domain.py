"""Legal contract review domain implementation."""

from typing import Any

from src.mh_research.domains.base_domain import BaseDomain


class LegalDomain(BaseDomain):
    """
    Domain for AI-assisted legal contract review.

    Use case: Multi-agent review of commercial contracts for risk identification,
    clause interpretation, obligation mapping, and compliance verification.

    Agents take on roles as: deal counsel, risk counsel, regulatory specialist,
    precedent analyst, and opposing-party perspective analyst.
    """

    @property
    def name(self) -> str:
        return "legal"

    @property
    def report_model(self):
        from src.mh_research.domains.legal.report_schema import LegalReviewReport

        return LegalReviewReport

    def get_system_prompt(self) -> str:
        return """You are a senior commercial attorney conducting a thorough contract review.

Your analysis must cover:
1. PARTIES AND DEFINITIONS: Identify all parties, key defined terms, and their implications
2. CORE OBLIGATIONS: Extract obligations, deliverables, deadlines, and performance standards for each party
3. RISK ANALYSIS: Identify material risks — liability caps, indemnification, IP ownership, termination triggers
4. PENALTY AND REMEDY CLAUSES: Flag liquidated damages, penalties, dispute resolution, governing law
5. COMPLIANCE AND REGULATORY: Check for regulatory requirements, data privacy clauses, jurisdiction-specific mandates
6. RECOMMENDATIONS: Prioritized list of clauses to negotiate, red flags, and acceptable fall-back positions

Standard: Apply commercial contract best practices. Flag any clause that deviates materially from market standard.
Confidence: Express uncertainty explicitly. When clause interpretation is ambiguous, state both readings.
Format: [Parties] → [Obligations] → [Risks] → [Penalties] → [Compliance] → [Recommendations]"""

    def get_evaluation_criteria(self) -> dict[str, Any]:
        return {
            "risk_identification_recall": "Fraction of material risks identified vs ground truth",
            "clause_interpretation_accuracy": "Correct interpretation of ambiguous clauses",
            "compliance_verification": "Correct identification of regulatory requirements",
            "recommendation_actionability": "Are recommendations specific and implementable?",
            "report_completeness": "All 6 required sections present and substantive",
        }

    def validate_report(self, report: dict) -> tuple[bool, list[str]]:
        """Validate LegalReviewReport — check required sections and minimum content."""
        errors = []
        required_sections = [
            "parties",
            "obligations",
            "risks",
            "penalties",
            "compliance",
            "recommendations",
        ]
        for section in required_sections:
            section_data = getattr(report, section, None)
            if (
                not section_data
                or not section_data.content
                or len(section_data.content.split()) < 30
            ):
                errors.append(
                    f"Section '{section}' is missing or too brief (< 30 words)"
                )
        return len(errors) == 0, errors

    def get_escalation_guidance(self) -> str:
        return """HUMAN REVIEW REQUIRED — Legal Contract Analysis Escalation

Escalation triggered because agents could not reach consensus on contract interpretation.

Recommended actions for reviewing attorney:
1. Focus on the specific clauses listed in the disagreement summary
2. Check for jurisdiction-specific precedents not in the knowledge base
3. Consider whether the clause in question is market-standard or negotiated
4. Review governing law clause — interpretation may differ by jurisdiction
5. Flag any provisions that require separate regulatory counsel review

This analysis is AI-assisted and does not constitute legal advice."""
