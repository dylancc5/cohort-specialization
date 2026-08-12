"""Pure evaluation metric functions for the mh_research pipeline.

No side effects, no LLM calls — all metrics are deterministic given the outputs.
"""

from __future__ import annotations

import re

from src.mh_research.evaluation.dsm_codes import find_codes, find_first_code
from pydantic import BaseModel

from src.mh_research.config.types import PipelineOutput

# A report section shorter than this is not a section. The docstring for
# report_completeness always documented 50; only the code disagreed.
MIN_SECTION_WORDS = 50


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
    found_codes = find_codes(all_text)
    all_predicted = [c.strip() for c in predicted_codes + found_codes]

    # No code AND no category means the case is genuinely unlabelled -- 0.5 is a
    # "cannot score this" sentinel. A labelled but legitimately codeless diagnosis
    # ("Normal aging, no diagnosable NCD") used to hit this same branch and score
    # 0.5 no matter what the pipeline said, so the negative controls in a corpus
    # were unscoreable. Those now fall through to category matching below.
    if not gt_code and gt_category in ("", "unknown"):
        return 0.5

    if gt_code:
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


def report_completeness(
    output: PipelineOutput,
    required_sections: list[str],
    min_section_words: int = MIN_SECTION_WORDS,
) -> float:
    """Fraction of required report sections present with >= ``min_section_words`` words.

    The docstring previously promised 50 words while the code checked 10, so reported
    completeness was measured against a bar four-fifths lower than the one documented.
    The documented threshold wins: a ten-word paragraph is not a complete section of a
    neuropsychological evaluation. Callers that need the old leniency can pass
    ``min_section_words=10`` explicitly.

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
        if word_count >= min_section_words:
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
    if find_codes(full_text):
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


def hallucination_rate(
    output: PipelineOutput,
    reference_data: dict,
    trust_report_data_sections: bool = False,
) -> float:
    """Structured claim extraction: factual errors + fabricated citations + unsupported inferences.

    Extracts factual claims (score references, percentiles, DSM codes, test names) from the
    report and checks each against reference_data.
    Returns: fabricated_claims / total_claims (lower is better).

    ``reference_data`` must be the *case's* data -- the scores the pipeline was given.
    Passing anything derived from the report makes this circular.

    ``trust_report_data_sections`` adds the report's own data sections to the corpus of
    accepted facts. That was the unconditional behaviour, and it made the metric grade
    the report against itself: a score invented in cognitive_functioning and repeated in
    diagnostic_impressions counted as supported. A real 10-case run scored 0.000
    hallucinations that way, which reads as a strong result and measured almost nothing.
    Left available because a claim may legitimately restate a value the report itself
    computed, but it defaults off and should stay off for any reported number.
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
    ref_text = _flatten_dict_to_text(reference_data)
    if trust_report_data_sections:
        ref_text += " " + report_source_text
    ref_text = ref_text.lower()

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
    """Check whether a claim's key identifiers appear in the reference data.

    Numbers are matched on digit boundaries, not as raw substrings. The previous
    implementation used ``n in ref_text``, so a claim citing "WMI 8" counted as
    supported by any reference containing 18, 85, or the year 2018 -- which drove
    hallucination_rate toward 0 for essentially any output.

    When a claim carries both a test identifier and a score (the "WMI=92" shape this
    metric exists to check), both must appear. Matching either alone lets a report
    attach a real test name to a fabricated number and still score as supported.
    """
    # Decimal-aware: a DSM-5 code like "331.83" is one number, not "331" and "83".
    nums = re.findall(r"\d+(?:\.\d+)?", claim)
    words = re.findall(r"[A-Z]{2,}", claim)

    def _num_present(n: str) -> bool:
        # (?<!\d) / (?!\d) so "92" does not match inside "1928" or "92.5"
        return re.search(rf"(?<![\d.]){re.escape(n)}(?![\d.])", ref_text) is not None

    def _word_present(w: str) -> bool:
        # Anchored at a word start but not at its end: instrument identifiers carry
        # version suffixes and appear as "DSM-5", "dsm5_codes", "WAIS-IV". Requiring a
        # closing boundary would fail all of those, while the opening boundary still
        # stops "dsm" from matching inside "wisdom".
        return re.search(rf"\b{re.escape(w.lower())}", ref_text.lower()) is not None

    nums_ok = all(_num_present(n) for n in nums) if nums else None
    words_ok = any(_word_present(w) for w in words) if words else None

    # Both identifier kinds present: require both to check out.
    if nums_ok is not None and words_ok is not None:
        return nums_ok and words_ok
    if nums_ok is not None:
        return nums_ok
    if words_ok is not None:
        return words_ok
    # No identifiers to verify -- nothing checkable, so not counted as a violation.
    return True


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


def corpus_calibration_error(
    outputs: list[PipelineOutput],
    ground_truths: list[dict],
    n_bins: int = 10,
) -> float | None:
    """ECE over a whole case set — the only level at which calibration is defined.

    compute_all_metrics used to call expected_calibration_error with a single
    prediction per case, which puts one point in one bin and reduces the whole
    computation to |confidence - correct|. Calibration asks whether predictions made
    with confidence p are right about p of the time, so it needs many predictions.

    Returns None for fewer than ``n_bins`` predictions, where binned ECE is too sparse
    to mean anything, rather than returning a confident-looking small number.
    """
    if not outputs or len(outputs) != len(ground_truths):
        return None
    if len(outputs) < n_bins:
        return None

    confidences = [o.confidence for o in outputs]
    correct = [
        diagnostic_accuracy(o, gt) > 0.5 for o, gt in zip(outputs, ground_truths)
    ]
    return expected_calibration_error(confidences, correct, n_bins=n_bins)


def expected_calibration_error(
    confidences: list[float],
    correct: list[bool],
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE) — lower is better.

    Bins predictions by confidence, computes |avg_confidence - accuracy| per bin,
    weighted by bin size. Prefer :func:`corpus_calibration_error`, which supplies the
    full case set; calling this with a single prediction is degenerate.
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


def mean_defined(metrics_list: list["MetricsResult"], key: str) -> float | None:
    """Mean of one metric across results, skipping cases where it is undefined.

    Returns None when no result defines it. Use this everywhere metrics are averaged:
    metrics that do not apply to a system (consensus stability for a single-shot
    baseline) are None, and ``sum()`` over them raises. Five separate call sites
    aggregate metrics -- harness, reporter, stats, ablation, run_manifest -- and
    patching them one at a time is how the fifth got missed.
    """
    values = [v for v in (getattr(m, key, None) for m in metrics_list) if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


def is_single_shot(output: PipelineOutput) -> bool:
    """True when the output came from a one-pass, one-rater system.

    Detected structurally, so it holds for any single-shot producer without the
    baselines needing to declare themselves. Distinct from
    :func:`has_multi_round_debate`: a 1-round 5-agent configuration has raters but no
    rounds to compare, while a 1-rater multi-round configuration has the reverse.
    Conflating the two drops metrics that were genuinely measurable.
    """
    consensus = output.consensus
    if consensus is None:
        return True
    return consensus.rounds_taken <= 1 and len(consensus.all_votes) <= 1


def has_multi_round_debate(output: PipelineOutput) -> bool:
    """True when there was more than one round, i.e. stability is measurable."""
    return output.consensus is not None and output.consensus.rounds_taken > 1


def consensus_stability(output: PipelineOutput) -> float | None:
    """Stability of agreement across debate rounds (0–1), or None if undefined.

    Undefined whenever there was only one round -- for the single-shot baselines,
    whose ``stability_score=1.0`` is filler rather than a measurement, and equally for
    a multi-agent config running a single round (the ``1_round`` ablation arm). Those
    previously reported 0.0, which reads as "maximally unstable" for a property that
    was never measurable, penalising the arm rather than abstaining on it.
    """
    if not has_multi_round_debate(output):
        return None
    return float(output.consensus.stability_score)


def mean_consensus_stability(outputs: list[PipelineOutput]) -> float | None:
    """Mean stability across multi-round outputs, or None if none qualify.

    This was named ``inter_rater_reliability`` and documented as a "Fleiss' kappa
    analog" while computing a plain mean of self-reported stability scores -- no
    chance correction, no rater-by-category matrix. Publishing that under the kappa
    name would have been a false claim, so it is named for what it computes.

    A genuine Fleiss kappa is not currently computable here: AgentVote.position is
    free text, and kappa requires each rater to assign a case to one of a fixed set
    of categories. Adding that categorisation is the prerequisite for a real kappa.
    """
    stability_scores = [
        s for s in (consensus_stability(o) for o in outputs) if s is not None
    ]
    if not stability_scores:
        return None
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
    reference_data: dict | None = None,
) -> "MetricsResult":
    """Compute all metrics and return a MetricsResult.

    ``reference_data`` is the case's own data (structured_data / raw_input), used to
    decide whether a cited score was actually given to the pipeline. Callers that omit
    it get a hallucination_rate computed against the ground-truth label alone, which
    carries almost no numbers and therefore says almost nothing -- pass it.
    """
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

    # Reference data for the hallucination check. Callers should pass the case's own
    # data; the ground-truth label is a poor stand-in but better than the report itself.
    if reference_data is None:
        reference_data = ground_truth.get("structured_data", ground_truth)

    da = diagnostic_accuracy(output, ground_truth)
    rc = report_completeness(output, required_sections)
    ga = guideline_adherence(output, guidelines)
    hr = hallucination_rate(output, reference_data)
    eq = explainability_quality(output)
    cs = consensus_stability(output)

    # Calibration is a property of a set of predictions, not of one prediction.
    # Computing it here from a single (confidence, correct) pair collapsed every bin
    # but one and just returned |confidence - correct|. Use corpus_calibration_error()
    # over all outputs instead; this per-case field is kept as that absolute error and
    # named accordingly so nothing downstream mistakes it for ECE.
    ce = abs(output.confidence - (1.0 if da > 0.5 else 0.0))

    # Weighted composite. Stability is undefined for single-shot systems, so its weight
    # is redistributed proportionally rather than scored as 0 (which would penalise
    # baselines for a metric that does not apply) or as 1.0 (which would reward them
    # for stability they never demonstrated).
    terms = [
        (0.30, da),
        (0.20, rc),
        (0.15, ga),
        (0.15, 1.0 - hr),  # lower hallucination = better
        (0.10, eq),
    ]
    if cs is not None:
        terms.append((0.10, cs))
    total_weight = sum(w for w, _ in terms)
    overall = sum(w * v for w, v in terms) / total_weight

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
    # None for single-shot systems, where these are undefined rather than zero.
    consensus_stability: float | None = None
    overall_score: float
    # Per-case |confidence - correct|. Corpus-level ECE is corpus_calibration_error().
    calibration_error: float = 0.0
    mean_consensus_stability: float | None = None
    # ECE binned over the whole case set; None when there are too few cases to bin.
    corpus_calibration_error: float | None = None

    @property
    def summary(self) -> dict[str, float]:
        """Numeric metrics only -- undefined (None) metrics are omitted, not zeroed."""
        return {k: v for k, v in self.model_dump().items() if v is not None}

    def __str__(self) -> str:
        lines = ["=== Evaluation Metrics ==="]
        for k, v in self.model_dump().items():
            if k == "overall_score":
                continue
            lines.append(f"  {k}: " + ("n/a" if v is None else f"{v:.3f}"))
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
    """Recursively flatten a dict to a single text string, keys included.

    Keys carry the identifiers claims are checked against: ``{"test_scores": {"WMI": 92}}``
    is the reference's assertion that WMI is a real instrument scoring 92. Dropping keys
    left only the bare numbers, so a claim's test name could be corroborated only by the
    report's own data sections -- the report vouching for itself.
    """
    parts = []
    for k, v in d.items():
        parts.append(str(k))
        if isinstance(v, dict):
            parts.append(_flatten_dict_to_text(v))
        elif isinstance(v, list):
            parts.extend(str(item) for item in v)
        else:
            parts.append(str(v))
    return " ".join(parts)


def case_reference_data(case) -> dict:
    """The facts a report is allowed to cite: what the case actually provided.

    hallucination_rate is only meaningful against the input the pipeline was given.
    Callers used to pass the ground-truth label, which carries almost no numbers, and
    the metric then topped its corpus up from the report's own sections -- grading the
    report against itself.
    """
    data = dict(getattr(case, "structured_data", None) or {})
    raw = getattr(case, "raw_input", "") or ""
    if raw:
        data["_raw_input"] = raw
    return data
