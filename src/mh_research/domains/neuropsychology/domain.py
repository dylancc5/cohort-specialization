"""Neuropsychology domain registration implementing BaseDomain."""

from typing import Any

from src.mh_research.domains.base_domain import BaseDomain
from src.mh_research.domains.neuropsychology.report_schema import NeuropsychReport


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
                missing = [s for s in nr.required_sections if getattr(nr, s).word_count < 50]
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
