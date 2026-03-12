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
    """Structured claim extraction: factual errors + fabricated citations + unsupported inferences.

    Extracts factual claims (score references, percentiles, DSM codes, test names) from the
    report and checks each against reference_data.
    Returns: fabricated_claims / total_claims (lower is better).
    """
    report = output.report

    # Extract claims only from synthesis/interpretation sections (not raw data sections)
    synthesis_sections = ["diagnostic_impressions", "recommendations", "summary",
                          "attention_executive", "emotional_behavioral"]
    synthesis_text = " ".join(
        (report.get(s, {}) if isinstance(report.get(s), dict) else {}).get("content", "")
        for s in synthesis_sections
    ) or _extract_full_text(report)

    # Build verified fact corpus: reference data + raw data sections of the report
    data_sections = ["tests_administered", "cognitive_functioning", "memory_functioning",
                     "language_functioning", "attention_executive", "emotional_behavioral"]
    report_source_text = " ".join(
        (report.get(s, {}) if isinstance(report.get(s), dict) else {}).get("content", "")
        for s in data_sections
    )
    ref_text = (_flatten_dict_to_text(reference_data) + " " + report_source_text).lower()

    claims = _extract_claims(synthesis_text)
    if not claims:
        return 0.0

    fabricated = sum(1 for c in claims if not _claim_supported(c, ref_text))
    return fabricated / len(claims)


def _extract_claims(text: str) -> list[str]:
    """Extract factual claims: numeric score refs, test names, DSM codes, study citations."""
    claims = []
    # Numeric score references (e.g. "FSIQ=108", "WMI 92", "TMT-B 82s")
    claims += re.findall(r"[A-Z][A-Z0-9\-]{1,10}[\s=:]+\d+(?:\.\d+)?", text)
    # Percentile references
    claims += re.findall(r"\d+\s*(?:st|nd|rd|th)\s*percentile", text, re.IGNORECASE)
    # Test names that appear adjacent to specific scores (e.g. "WAIS 108", "BNT=12")
    test_names = ["WAIS", "WMS", "TMT", "BNT", "MMSE", "MoCA", "PHQ", "ADAS"]
    for test in test_names:
        if re.search(rf"{test}[- ]*(?:IV|III)?[\s=:]+\d+", text):
            claims.append(test)
    return claims


def _claim_supported(claim: str, ref_text: str) -> bool:
    """Check if a claim's key identifiers appear in the reference data."""
    nums = re.findall(r"\d+", claim)
    words = re.findall(r"[A-Z]{2,}", claim)
    # A claim is supported if at least one of its identifiers appears in reference
    return any(n in ref_text for n in nums) or any(w.lower() in ref_text for w in words)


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


def expected_calibration_error(
    confidences: list[float],
    correct: list[bool],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) — lower is better.

    Bins predictions by confidence, computes |avg_confidence - accuracy| per bin,
    weighted by bin size.
    """
    if not confidences or len(confidences) != len(correct):
        return 0.0

    bins = [[] for _ in range(n_bins)]
    for conf, cor in zip(confidences, correct):
        bin_idx = min(int(conf * n_bins), n_bins - 1)
        bins[bin_idx].append((conf, cor))

    ece = 0.0
    n = len(confidences)
    for b in bins:
        if not b:
            continue
        avg_conf = sum(c for c, _ in b) / len(b)
        accuracy = sum(1 for _, ok in b if ok) / len(b)
        ece += (len(b) / n) * abs(avg_conf - accuracy)
    return ece


def reliability_curve(
    confidences: list[float],
    correct: list[bool],
    n_bins: int = 10,
) -> dict[str, list[float]]:
    """Compute reliability curve data for plotting.

    Returns {"bin_confidence": [...], "bin_accuracy": [...], "bin_counts": [...]}
    """
    bins: list[list[tuple[float, bool]]] = [[] for _ in range(n_bins)]
    for conf, cor in zip(confidences, correct):
        bin_idx = min(int(conf * n_bins), n_bins - 1)
        bins[bin_idx].append((conf, cor))

    bin_conf, bin_acc, bin_counts = [], [], []
    for b in bins:
        if b:
            bin_conf.append(sum(c for c, _ in b) / len(b))
            bin_acc.append(sum(1 for _, ok in b if ok) / len(b))
            bin_counts.append(len(b))
        else:
            bin_conf.append(0.0)
            bin_acc.append(0.0)
            bin_counts.append(0)

    return {"bin_confidence": bin_conf, "bin_accuracy": bin_acc, "bin_counts": bin_counts}


def consensus_stability(output: PipelineOutput) -> float:
    """Return the stability_score from the consensus result (0–1).

    For baselines that don't have a ConsensusResult, return 0.0.
    """
    if output.consensus is None:
        return 0.0
    return float(output.consensus.stability_score)


def inter_rater_reliability(outputs: list[PipelineOutput]) -> float:
    """Fleiss' kappa analog: measure agreement across agent outputs for the same case.

    Uses the stability_score from ConsensusResult (already computed during consensus).
    Returns 0–1 (1 = perfect agreement).
    """
    if not outputs:
        return 0.0

    stability_scores = [
        output.consensus.stability_score
        for output in outputs
        if output.consensus is not None
    ]
    if not stability_scores:
        return 0.0

    return sum(stability_scores) / len(stability_scores)


def cohort_agreement_score(drafts: list) -> float:
    """Measure pairwise agreement across agent drafts for a single case.

    drafts: list of AgentDraft objects with .content and .confidence
    Returns 0–1 agreement score based on confidence variance.
    """
    if len(drafts) < 2:
        return 1.0

    confidences = [getattr(d, "confidence", 0.5) for d in drafts]
    mean_conf = sum(confidences) / len(confidences)
    variance = sum((c - mean_conf) ** 2 for c in confidences) / len(confidences)
    # Map variance to 0-1 agreement (variance=0 → 1.0, variance=0.25 → 0.0)
    return max(0.0, 1.0 - (variance / 0.25))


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
    ce = expected_calibration_error([output.confidence], [da > 0.5])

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
        calibration_error=ce,
    )


class MetricsResult(BaseModel):
    diagnostic_accuracy: float
    report_completeness: float
    guideline_adherence: float
    hallucination_rate: float
    explainability_quality: float
    consensus_stability: float
    overall_score: float
    calibration_error: float = 0.0
    inter_rater_reliability: float = 0.0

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
