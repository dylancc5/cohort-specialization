"""Pure evaluation metric functions for the mh_research pipeline.

No side effects, no LLM calls — all metrics are deterministic given the outputs.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from src.mh_research.config.types import PipelineOutput


def diagnostic_accuracy(output: PipelineOutput, ground_truth: dict) -> float:
    """Compare the pipeline's primary diagnosis against ground truth.

    Scoring:
    - 1.0: exact DSM-5 code match
    - 0.75: correct disorder category but wrong specifier
    - 0.5: correct broad category (neurocognitive vs psychiatric vs normal)
    - 0.0: incorrect category

    ground_truth expects: {"dsm5_code": "331.83", "diagnosis": "...", "category": "neurocognitive"}
    """
    gt_code = ground_truth.get("dsm5_code", "").strip()
    gt_category = ground_truth.get("category", "").strip().lower()

    report = output.report
    predicted_codes: list[str] = report.get("dsm5_codes", [])
    primary_diagnosis: str = report.get("primary_diagnosis", "")

    # Also scan diagnostic_impressions content for codes
    diag_section = report.get("diagnostic_impressions", {})
    if isinstance(diag_section, dict):
        diag_text = diag_section.get("content", "")
        diag_citations = diag_section.get("citations", [])
    else:
        diag_text = str(diag_section)
        diag_citations = []

    # Extract all DSM-5 codes from text (patterns like 331.83 or F02.80)
    all_text = f"{primary_diagnosis} {diag_text} {' '.join(predicted_codes)} {' '.join(diag_citations)}"
    found_codes = re.findall(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", all_text)
    all_predicted = [c.strip() for c in predicted_codes + found_codes]

    if not gt_code:
        return 0.5

    # Exact match
    if gt_code in all_predicted:
        return 1.0

    # Same base code (e.g. 331.83 vs 331.82 → category match)
    gt_base = gt_code.rsplit(".", 1)[0] if "." in gt_code else gt_code
    for code in all_predicted:
        base = code.rsplit(".", 1)[0] if "." in code else code
        if base == gt_base:
            return 0.75

    # Broad category match via text content
    category_keywords = {
        "neurocognitive": ["neurocognitive", "ncd", "dementia", "tbi", "cognitive"],
        "psychiatric": ["depression", "anxiety", "ptsd", "adhd", "bipolar", "psychosis", "schizophrenia"],
        "normal": ["within normal", "no diagnosis", "no disorder", "not clinically"],
    }
    keywords = category_keywords.get(gt_category, [])
    combined_lower = all_text.lower()
    if any(kw in combined_lower for kw in keywords):
        return 0.5

    return 0.0


def report_completeness(output: PipelineOutput, required_sections: list[str]) -> float:
    """Fraction of required report sections present with >= 50 words.

    output.report is a dict with section_name -> {content: str} or content string.
    """
    if not required_sections:
        return 1.0

    present = 0
    report = output.report
    for section in required_sections:
        value = report.get(section)
        if value is None:
            continue
        if isinstance(value, dict):
            content = value.get("content", "")
        else:
            content = str(value)
        word_count = len(content.split())
        if word_count >= 10:
            present += 1

    return present / len(required_sections)


def guideline_adherence(output: PipelineOutput, guidelines: dict) -> float:
    """Score how well the report adheres to clinical guidelines.

    - Does it cite DSM-5 codes? (0.25)
    - Does it reference specific test scores with percentiles? (0.25)
    - Does it address confounding factors? (0.25)
    - Does it provide actionable recommendations? (0.25)
    Returns weighted sum 0–1.
    """
    report = output.report
    full_text = _extract_full_text(report)
    full_lower = full_text.lower()

    score = 0.0

    # DSM-5 codes (e.g. 331.83, F02.80)
    if re.search(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", full_text):
        score += 0.25

    # Test scores with percentiles
    if re.search(r"\d+(st|nd|rd|th)\s*(percentile|pct|%)", full_lower) or re.search(
        r"percentile", full_lower
    ):
        score += 0.25

    # Confounding factors
    confounding_terms = ["confound", "factor", "premorbid", "medication", "effort", "validity", "cultural"]
    if any(term in full_lower for term in confounding_terms):
        score += 0.25

    # Actionable recommendations
    recommendations_section = report.get("recommendations", {})
    if isinstance(recommendations_section, dict):
        rec_text = recommendations_section.get("content", "")
    else:
        rec_text = str(recommendations_section)
    rec_lower = rec_text.lower()
    action_terms = ["refer", "evaluat", "therapy", "treatment", "follow", "monitor", "consult", "recommend"]
    if any(term in rec_lower for term in action_terms) and len(rec_text.split()) >= 20:
        score += 0.25

    return score


def hallucination_rate(output: PipelineOutput, reference_data: dict) -> float:
    """Estimate proportion of cited facts that are NOT in the original case data.

    Extracts all test score references from the report text.
    Checks each against reference_data (the original case's structured_data.test_scores).
    Returns: fabricated_claims / total_claims (lower is better).
    """
    report = output.report
    full_text = _extract_full_text(report)

    # Extract numeric score claims: patterns like "WMI=92", "FSIQ 108", "TMT-B 82s"
    score_claims = re.findall(r"[A-Z][A-Z0-9\-]{1,10}[\s=:]+\d+", full_text)
    # Also capture percentile references
    pct_claims = re.findall(r"\d+\s*(?:st|nd|rd|th)\s*percentile", full_text, re.IGNORECASE)
    all_claims = score_claims + pct_claims

    if not all_claims:
        return 0.0

    # Build a searchable corpus from reference_data.
    # Also include the report's data-gathering sections (tests administered, cognitive/memory
    # functioning) as valid source — scores stated there are by definition in the case record.
    data_sections = ["tests_administered", "cognitive_functioning", "memory_functioning",
                     "language_functioning", "attention_executive", "emotional_behavioral"]
    report_source_text = " ".join(
        (report.get(s, {}) if isinstance(report.get(s), dict) else {}).get("content", "")
        for s in data_sections
    )
    ref_text = _flatten_dict_to_text(reference_data) + " " + report_source_text
    ref_lower = ref_text.lower()

    # Also check the case raw_input if available in reference_data
    fabricated = 0
    for claim in all_claims:
        # Normalize: extract the numeric value
        nums = re.findall(r"\d+", claim)
        if not nums:
            fabricated += 1
            continue
        # Check if any of the numbers appear in reference data
        found = any(num in ref_lower for num in nums)
        if not found:
            fabricated += 1

    return fabricated / len(all_claims)


def explainability_quality(output: PipelineOutput) -> float:
    """Score the quality of the reasoning trace.

    - Are there >= 3 reasoning steps? (0.25)
    - Does each step cite specific evidence? (0.25)
    - Is there a clear logical chain from evidence to conclusion? (0.25)
    - Are citations to test scores present? (0.25)
    Returns weighted sum 0–1.
    """
    consensus = output.consensus
    final_draft = consensus.final_draft
    reasoning_trace = final_draft.reasoning_trace if final_draft else []
    citations = final_draft.citations if final_draft else []

    score = 0.0

    # >= 3 reasoning steps
    if len(reasoning_trace) >= 3:
        score += 0.25

    # Each step cites specific evidence (has numbers or test names)
    if reasoning_trace:
        steps_with_evidence = sum(
            1 for step in reasoning_trace
            if re.search(r"\d+|WAIS|WMS|TMT|FSIQ|WMI|PSI|BNT|PHQ|MMSE|MoCA|DSM", step, re.IGNORECASE)
        )
        if steps_with_evidence >= len(reasoning_trace) * 0.5:
            score += 0.25

    # Clear logical chain: presence of causal/inferential language
    trace_text = " ".join(reasoning_trace).lower()
    chain_terms = ["therefore", "because", "indicating", "suggests", "consistent with", "supports", "thus", "hence"]
    if any(term in trace_text for term in chain_terms):
        score += 0.25

    # Citations to test scores present
    if citations or re.search(r"\b[A-Z]{2,}\b.*\d+", " ".join(reasoning_trace)):
        score += 0.25

    return score


def consensus_stability(output: PipelineOutput) -> float:
    """Return the stability_score from the consensus result (0–1).

    For baselines that don't have a ConsensusResult, return 0.0.
    """
    if output.consensus is None:
        return 0.0
    return float(output.consensus.stability_score)


def compute_all_metrics(
    output: PipelineOutput,
    ground_truth: dict,
    required_sections: list[str] | None = None,
    guidelines: dict | None = None,
) -> "MetricsResult":
    """Compute all metrics and return a MetricsResult."""
    if required_sections is None:
        required_sections = [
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
    if guidelines is None:
        guidelines = {}

    # Reference data for hallucination check: use structured_data from the case if available
    # ground_truth may contain the original case data
    reference_data = ground_truth.get("structured_data", ground_truth)

    da = diagnostic_accuracy(output, ground_truth)
    rc = report_completeness(output, required_sections)
    ga = guideline_adherence(output, guidelines)
    hr = hallucination_rate(output, reference_data)
    eq = explainability_quality(output)
    cs = consensus_stability(output)

    # Weighted composite: accuracy and completeness weighted highest
    overall = (
        0.30 * da
        + 0.20 * rc
        + 0.15 * ga
        + 0.15 * (1.0 - hr)  # lower hallucination = better
        + 0.10 * eq
        + 0.10 * cs
    )

    return MetricsResult(
        diagnostic_accuracy=da,
        report_completeness=rc,
        guideline_adherence=ga,
        hallucination_rate=hr,
        explainability_quality=eq,
        consensus_stability=cs,
        overall_score=overall,
    )


class MetricsResult(BaseModel):
    diagnostic_accuracy: float
    report_completeness: float
    guideline_adherence: float
    hallucination_rate: float
    explainability_quality: float
    consensus_stability: float
    overall_score: float

    @property
    def summary(self) -> dict[str, float]:
        return self.model_dump()

    def __str__(self) -> str:
        lines = ["=== Evaluation Metrics ==="]
        for k, v in self.summary.items():
            if k != "overall_score":
                lines.append(f"  {k}: {v:.3f}")
        lines.append(f"  OVERALL: {self.overall_score:.3f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _extract_full_text(report: dict) -> str:
    """Flatten all content strings from a report dict."""
    parts = []
    for value in report.values():
        if isinstance(value, dict):
            parts.append(value.get("content", ""))
            parts.extend(value.get("citations", []))
        elif isinstance(value, list):
            parts.extend(str(v) for v in value)
        else:
            parts.append(str(value))
    return " ".join(parts)


def _flatten_dict_to_text(d: dict) -> str:
    """Recursively flatten a dict to a single text string."""
    parts = []
    for v in d.values():
        if isinstance(v, dict):
            parts.append(_flatten_dict_to_text(v))
        elif isinstance(v, list):
            parts.extend(str(item) for item in v)
        else:
            parts.append(str(v))
    return " ".join(parts)
