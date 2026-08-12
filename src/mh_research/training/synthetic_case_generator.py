"""Synthetic neuropsychology case generator using DeepSeek-Reasoner.

Generates DomainCase objects + expert reasoning traces for Phase 3 CoT training.
Uses DeepSeek-Reasoner's native <think> blocks (surfaced as [REASONING]...[/REASONING])
as the initial expert trace, which is later verified/superseded by specialist debate.
"""

from __future__ import annotations

import json
import random
import re
import uuid
from typing import Any

import structlog

from src.mh_research.config.types import ChatMessage, DomainCase
from src.mh_research.models.base import BaseLLMClient
from src.mh_research.training.rag_seeder import _SYNTHETIC_NEUROPSYCHOLOGY_DOCS

logger = structlog.get_logger(__name__)

# Maps curriculum tier names to prompt difficulty framing
_DIFFICULTY_PROMPTS: dict[str, str] = {
    "elementary": (
        "Create a straightforward case with clear-cut findings, minimal confounds, "
        "and an unambiguous primary diagnosis. Test scores fall clearly in impaired ranges "
        "across multiple domains. The differential should be narrow with one obvious answer."
    ),
    "intermediate": (
        "Create a moderately complex case with 1-2 confounds (e.g., depression, sleep disruption) "
        "and a differential between two plausible diagnoses. Test scores show a mixed profile "
        "with domain-specific weaknesses. The correct diagnosis requires weighing the confounds."
    ),
    "advanced": (
        "Create a diagnostically challenging case with multiple overlapping confounds, an atypical "
        "presentation, and a narrow differential requiring careful criterion-by-criterion analysis. "
        "Test scores show significant scatter with some counterintuitive patterns."
    ),
    "graduate": (
        "Create a complex case requiring integration of behavioral, quantitative, and contextual "
        "data. Include a validity concern (borderline SVT/PVT performance) and comorbidity. "
        "The clinician must decide whether to qualify or disqualify results based on validity indicators."
    ),
    "expert": (
        "Create a rare-presentation case with conflicting evidence across cognitive domains, "
        "requiring expert-level synthesis. Include an ethical or medicolegal complexity (e.g., "
        "disability claim, litigation). The 'correct' conclusion depends on how you weight evidence."
    ),
    "phd": (
        "Create a research-grade edge case that challenges current DSM-5-TR diagnostic frameworks. "
        "Include genuinely ambiguous validity indicators where the examiner cannot be certain of "
        "effort, and a differential where two diagnoses are nearly equally supported. "
        "There is no clean answer — the response should reflect calibrated uncertainty."
    ),
}

# Diagnosis targets — used to ensure distribution diversity across cases
_DIAGNOSIS_TARGETS = [
    "Major Neurocognitive Disorder due to TBI (DSM-5 294.11)",
    "Mild Neurocognitive Disorder due to TBI (DSM-5 331.83)",
    "Major Depressive Disorder with cognitive symptoms — no structural NCD (DSM-5 296.22)",
    "Mild NCD due to Alzheimer's Disease (DSM-5 331.83)",
    "Post-Concussion Syndrome with subclinical cognitive sequelae",
    "Attention-Deficit/Hyperactivity Disorder, Combined Presentation (DSM-5 314.01)",
    "Specific Learning Disorder with impairment in reading (DSM-5 315.00)",
    "Vascular Neurocognitive Disorder, Mild (DSM-5 331.83)",
    "Malingering / Feigned Cognitive Impairment (DSM-5 V65.2)",
    "Normal aging — no diagnosable NCD",
]

# Demographic seeds — ensure variety across age, sex, education, occupation
_DEMOGRAPHIC_SEEDS = [
    {"age_range": "25-35", "sex": "F", "education_hint": "college graduate", "occupation_hint": "teacher or nurse"},
    {"age_range": "36-50", "sex": "M", "education_hint": "graduate degree", "occupation_hint": "engineer or attorney"},
    {"age_range": "51-65", "sex": "F", "education_hint": "some college", "occupation_hint": "administrative or retail"},
    {"age_range": "66-80", "sex": "M", "education_hint": "high school diploma", "occupation_hint": "retired tradesperson"},
    {"age_range": "18-24", "sex": "NB", "education_hint": "currently in college", "occupation_hint": "student"},
    {"age_range": "55-70", "sex": "F", "education_hint": "advanced degree", "occupation_hint": "physician or academic"},
]

_CASE_SCHEMA = """{
  "demographics": {
    "age": int,
    "sex": "M" | "F" | "NB",
    "education_years": int,
    "occupation": str,
    "handedness": "R" | "L" | "ambidextrous",
    "primary_language": str
  },
  "referral_reason": str,
  "behavioral_observations": str,
  "test_battery": {
    "WAIS-IV": {"VCI": int, "PRI": int, "WMI": int, "PSI": int, "FSIQ": int},
    "WMS-IV": {"IMI": int, "DMI": int, "VWMI": int},
    "TRAILS": {
      "A_seconds": float, "B_seconds": float,
      "A_percentile": int, "B_percentile": int
    },
    "CVLT-II": {
      "total_trials": int, "short_delay_free": int,
      "long_delay_free": int, "recognition_hits": int,
      "recognition_false_positives": int
    },
    "additional_tests": [{"name": str, "score": number, "percentile": int}]
  },
  "validity_indicators": {
    "svt_name": str,
    "svt_score": str,
    "svt_passed": bool,
    "pvt_notes": str
  },
  "history": {
    "medical": str,
    "psychiatric": str,
    "substance": str,
    "developmental": str,
    "family_neurological": str
  },
  "current_complaints": str,
  "ground_truth": {
    "primary_diagnosis": str,
    "dsm5_code": str,
    "differential_diagnoses": [str],
    "key_evidence": [str],
    "confidence": "high" | "moderate" | "low"
  }
}"""

# One complete worked example so DeepSeek has a structural template to mirror
_WORKED_EXAMPLE = """EXAMPLE — intermediate difficulty:

INPUT (user prompt): Generate a synthetic neuropsychological evaluation case. Difficulty: intermediate.

OUTPUT (your response):
{
  "structured_data": {
    "demographics": {"age": 47, "sex": "M", "education_years": 16, "occupation": "software engineer", "handedness": "R", "primary_language": "English"},
    "referral_reason": "Referred by neurologist 8 months post-mild TBI (MVA). Complaints of forgetfulness, word-finding difficulty, and slowed thinking affecting work performance.",
    "behavioral_observations": "Well-groomed, cooperative. Speech fluent with occasional word-retrieval pauses. Mild anxiety noted. Effort appeared adequate throughout; no gross signs of malingering.",
    "test_battery": {
      "WAIS-IV": {"VCI": 108, "PRI": 96, "WMI": 82, "PSI": 74, "FSIQ": 91},
      "WMS-IV": {"IMI": 88, "DMI": 84, "VWMI": 92},
      "TRAILS": {"A_seconds": 42.0, "B_seconds": 118.0, "A_percentile": 25, "B_percentile": 10},
      "CVLT-II": {"total_trials": 48, "short_delay_free": 8, "long_delay_free": 9, "recognition_hits": 14, "recognition_false_positives": 2},
      "additional_tests": [
        {"name": "TOMM Trial 2", "score": 48, "percentile": 99},
        {"name": "Beck Depression Inventory-II", "score": 14, "percentile": null}
      ]
    },
    "validity_indicators": {"svt_name": "TOMM", "svt_score": "48/50", "svt_passed": true, "pvt_notes": "Effort deemed adequate; TOMM Trial 2 well above chance. Mild depression (BDI-II=14) may independently affect PSI/WMI."},
    "history": {"medical": "Mild TBI 8 months prior (LOC <1 min, GCS 14). Hypertension controlled with lisinopril.", "psychiatric": "Mild depression onset post-injury, treated with SSRIs.", "substance": "Social alcohol use only.", "developmental": "No learning disabilities. High academic achiever.", "family_neurological": "Father with late-onset Alzheimer's."},
    "current_complaints": "Forgetfulness (misplacing items, forgetting appointments), slowed processing at work, word-finding pauses, fatigue.",
    "ground_truth": {
      "primary_diagnosis": "Mild Neurocognitive Disorder due to TBI",
      "dsm5_code": "331.83",
      "differential_diagnoses": ["Major Depressive Disorder with cognitive symptoms", "Normal post-concussive recovery"],
      "key_evidence": ["PSI=74 (4th %ile) and WMI=82 (12th %ile) with preserved VCI=108 — classic TBI fluid/crystallized split", "TMT-B at 10th %ile confirms executive slowing beyond depression alone", "Symptom onset temporally linked to TBI", "Depression present but severity (mild) insufficient to explain full cognitive profile"],
      "confidence": "moderate"
    }
  },
  "raw_input": "A 47-year-old right-handed male software engineer was referred for neuropsychological evaluation by his neurologist 8 months following a mild traumatic brain injury sustained in a motor vehicle accident (loss of consciousness < 1 minute, GCS 14 at scene). The patient reports persistent difficulties with memory, word retrieval, and processing speed that have impacted his ability to manage complex coding tasks at work.\\n\\nNeuropsychological testing revealed a pattern consistent with acquired cognitive dysfunction. The WAIS-IV demonstrated preserved verbal comprehension (VCI=108, 70th %ile) with notably impaired processing speed (PSI=74, 4th %ile) and working memory (WMI=82, 12th %ile), yielding a Full Scale IQ of 91. Trail Making Test performance was within normal limits for Part A (42 seconds, 25th %ile) but markedly slowed for Part B (118 seconds, 10th %ile), suggesting specific executive dysfunction beyond basic processing speed. Memory consolidation was mildly reduced on the WMS-IV (IMI=88, DMI=84) and CVLT-II (LDFR=9, 25th %ile). Symptom validity testing (TOMM Trial 2=48/50) confirmed adequate effort.\\n\\nRelevant history includes mild depression (BDI-II=14) treated with SSRIs following the injury, controlled hypertension, and a family history of late-onset Alzheimer's disease in the patient's father. No premorbid cognitive or learning concerns were identified. The presentation must be differentiated from a depressive pseudodementia, though the pattern of selective processing speed and executive dysfunction with preserved crystallized abilities is more consistent with TBI sequelae than with depression alone."
}"""

# Build few-shot reference context from existing synthetic docs
_CLINICAL_REFERENCES = "\n\n".join(
    f"[Clinical Reference {i+1}: {doc[1]}]\n{doc[2]}"
    for i, doc in enumerate(_SYNTHETIC_NEUROPSYCHOLOGY_DOCS)
)

_SYSTEM_PROMPT = f"""You are an expert neuropsychologist generating realistic synthetic clinical cases \
for training AI diagnostic systems. Your cases must be clinically accurate, internally consistent, \
and diagnostically rich enough to challenge expert-level reasoning.

CLINICAL KNOWLEDGE BASE:
{_CLINICAL_REFERENCES}

STANDARD SCORE ↔ PERCENTILE REFERENCE (critical — do not deviate):
SS=130 → 98th %ile | SS=120 → 91st | SS=115 → 84th | SS=110 → 75th | SS=100 → 50th
SS=90 → 25th | SS=85 → 16th | SS=80 → 9th | SS=75 → 5th | SS=70 → 2nd

WORKED EXAMPLE (mirror this exact structure):
{_WORKED_EXAMPLE}

OUTPUT FORMAT:
Return a single valid JSON object with exactly two top-level keys:
  "structured_data": {{...schema below...}}
  "raw_input": "narrative referral summary (3-4 paragraphs, written as a clinical referral)"

SCHEMA for structured_data:
{_CASE_SCHEMA}

REQUIREMENTS:
- WAIS-IV FSIQ must be within 3 points of the arithmetic mean of VCI, PRI, WMI, PSI
- All percentiles must exactly match the SS↔%ile table above
- ground_truth.key_evidence must cite specific scores (e.g., "PSI=74, 4th %ile")
- raw_input must read like a real clinical referral letter — not a bulleted list
- Do not include any text outside the JSON object
- BLINDING: raw_input must NEVER name, abbreviate or paraphrase the target diagnosis,
  and must not state a diagnostic conclusion. Report only the referral question,
  history, observations and test scores, exactly as a referring clinician would before
  the evaluation is interpreted. Words such as "malingering", "feigning", "normal
  aging", "post-concussion", "ADHD", "learning disorder", "neurocognitive disorder",
  "depressive disorder", "vascular" or "Alzheimer" must not appear in raw_input when
  they are the answer. The diagnosis belongs in structured_data.ground_truth only."""

_USER_TEMPLATE = """Generate a synthetic neuropsychological evaluation case.

Difficulty tier: {difficulty}
Difficulty guidance: {difficulty_guidance}

Demographic seed (use approximately): age {age_range}, sex {sex}, {education_hint}, {occupation_hint}.

Target diagnosis (build the case toward this — ensure the evidence supports it):
{diagnosis_target}

Generate the case now."""


# Provider rate limits, not local CPU, are the binding constraint on generation.
DEFAULT_GENERATION_CONCURRENCY = 3


class SyntheticCaseGenerator:
    """
    Generates synthetic DomainCase objects + expert reasoning traces using DeepSeek-Reasoner.

    Returns tuples of (DomainCase, expert_trace) where expert_trace is the
    step-by-step reasoning extracted from DeepSeek's native [REASONING] block.
    """

    def __init__(
        self,
        client: BaseLLMClient,
        domain: str = "neuropsychology",
        max_concurrency: int = DEFAULT_GENERATION_CONCURRENCY,
    ) -> None:
        self._client = client
        self._domain = domain
        self._max_concurrency = max(1, max_concurrency)

    async def generate_case(
        self,
        difficulty: str = "intermediate",
        diagnosis_target: str | None = None,
        demographic_seed: dict | None = None,
    ) -> tuple[DomainCase, list[str]]:
        """Generate a single synthetic case. Returns (DomainCase, expert_trace)."""
        if difficulty not in _DIFFICULTY_PROMPTS:
            raise ValueError(
                f"Unknown difficulty {difficulty!r}. Valid: {list(_DIFFICULTY_PROMPTS)}"
            )

        demo = demographic_seed or random.choice(_DEMOGRAPHIC_SEEDS)
        dx_target = diagnosis_target or random.choice(_DIAGNOSIS_TARGETS)

        messages = [
            ChatMessage(role="system", content=_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=_USER_TEMPLATE.format(
                    difficulty=difficulty,
                    difficulty_guidance=_DIFFICULTY_PROMPTS[difficulty],
                    age_range=demo["age_range"],
                    sex=demo["sex"],
                    education_hint=demo["education_hint"],
                    occupation_hint=demo["occupation_hint"],
                    diagnosis_target=dx_target,
                ),
            ),
        ]

        # Lower temperature for structural JSON reliability; difficulty prompt drives variation
        response = await self._client.complete_with_retry(messages, temperature=0.7)
        expert_trace = self._extract_reasoning_trace(response.content)
        case = self._parse_case(response.content, difficulty, dx_target)

        logger.info(
            "case_generated",
            case_id=case.case_id,
            difficulty=difficulty,
            diagnosis_target=dx_target,
            trace_steps=len(expert_trace),
        )
        return case, expert_trace

    async def generate_batch(
        self,
        n: int,
        difficulty_mix: dict[str, float] | None = None,
    ) -> list[tuple[DomainCase, list[str]]]:
        """Generate n cases with the given difficulty distribution.

        Rotates through all diagnosis targets and demographic seeds to maximize diversity.
        difficulty_mix: e.g. {"elementary": 0.2, "intermediate": 0.5, "advanced": 0.3}
        """
        import asyncio

        if difficulty_mix is None:
            tiers = list(_DIFFICULTY_PROMPTS.keys())
            difficulty_mix = {t: 1.0 / len(tiers) for t in tiers}

        # Build difficulty list according to mix ratios
        difficulties: list[str] = []
        for tier, ratio in difficulty_mix.items():
            count = max(1, round(n * ratio))
            difficulties.extend([tier] * count)
        difficulties = (difficulties * (n // len(difficulties) + 1))[:n]

        # Interleave diagnosis targets and demographic seeds for diversity
        dx_targets = (_DIAGNOSIS_TARGETS * (n // len(_DIAGNOSIS_TARGETS) + 1))[:n]
        demo_seeds = (_DEMOGRAPHIC_SEEDS * (n // len(_DEMOGRAPHIC_SEEDS) + 1))[:n]
        random.shuffle(dx_targets)

        # Bounded concurrency, matching how DatasetPipeline bounds its pipeline stage.
        # This previously fired all n requests at once, which hits provider rate limits
        # on any batch beyond a handful of cases -- exactly the shape of a first real
        # generation run.
        sem = asyncio.Semaphore(self._max_concurrency)

        async def _generate_with_sem(
            difficulty: str, dx_target: str, demo_seed: dict
        ) -> tuple[DomainCase, list[str]]:
            async with sem:
                return await self.generate_case(difficulty, dx_target, demo_seed)

        tasks = [
            _generate_with_sem(d, dx_targets[i], demo_seeds[i])
            for i, d in enumerate(difficulties)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning("case_generation_failed", index=i, error=str(result))
            else:
                valid.append(result)

        logger.info("batch_generated", requested=n, succeeded=len(valid))
        return valid

    def _extract_reasoning_trace(self, content: str) -> list[str]:
        """Extract reasoning steps from [REASONING]...[/REASONING] block.

        DeepSeek-Reasoner wraps its native thinking in these sentinels.
        Falls back to extracting numbered steps from the content body.
        """
        match = re.search(r"\[REASONING\](.*?)\[/REASONING\]", content, re.DOTALL)
        if match:
            reasoning_text = match.group(1).strip()
            steps = re.findall(r"^\s*\d+[\.\)]\s+(.+)", reasoning_text, re.MULTILINE)
            if steps:
                return steps
            lines = [l.strip() for l in reasoning_text.splitlines() if len(l.strip()) > 20]
            return lines[:20]

        steps = re.findall(r"^\s*\d+[\.\)]\s+(.+)", content, re.MULTILINE)
        return steps

    def _parse_case(self, content: str, difficulty: str, diagnosis_target: str) -> DomainCase:
        """Parse DeepSeek response into a DomainCase. Handles malformed JSON gracefully."""
        clean = re.sub(r"\[REASONING\].*?\[/REASONING\]", "", content, flags=re.DOTALL).strip()

        structured_data: dict[str, Any] = {}
        raw_input = ""

        try:
            json_match = re.search(r"\{.*\}", clean, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
                structured_data = parsed.get("structured_data", {})
                raw_input = parsed.get("raw_input", "")
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("case_json_parse_failed", error=str(e))
            raw_input = clean[:2000]

        if not raw_input:
            raw_input = f"Synthetic {self._domain} case (difficulty: {difficulty}). Structured data available."

        case_id = f"synthetic_{self._domain}_{uuid.uuid4().hex[:8]}"

        # Render the nested label as the flat string form too. The DSM-5 code is
        # embedded in the text because extract_dsm5_code() reads it back out of there.
        ground_truth = structured_data.get("ground_truth", {}) or {}
        _dx = str(ground_truth.get("primary_diagnosis", "") or "")
        _code = str(ground_truth.get("dsm5_code", "") or "")
        flat_diagnosis = f"{_dx} (DSM-5 {_code})" if _dx and _code else (_dx or _code)

        return DomainCase(
            case_id=case_id,
            domain=self._domain,
            raw_input=raw_input,
            structured_data=structured_data,
            metadata={
                "difficulty": difficulty,
                "source": f"synthetic_{self._client.model_name}",
                "diagnosis_target": diagnosis_target,
                # Carry ground_truth into metadata so downstream can use it for eval
                "ground_truth": ground_truth,
                # Also emit the flat keys the hand-written cases use, so a generated
                # case is labelled identically to a curated one no matter which
                # extractor path a caller takes.
                "ground_truth_diagnosis": flat_diagnosis,
                "ground_truth_primary_findings": ground_truth.get("key_evidence", []),
            },
        )
