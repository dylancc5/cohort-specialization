"""INSPECT benchmark adapter — clinical inference and diagnostic accuracy subset."""

from __future__ import annotations

import structlog

from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.benchmarks.errors import (
    BenchmarkUnavailableError,
    load_failed,
    missing_dependency,
)

from src.mh_research.domains.neuropsychology.guidelines import DSM5_NEUROCOGNITIVE

log = structlog.get_logger(__name__)


def _lookup_dsm5_code(diagnosis: str) -> str:
    """Match a diagnosis string against DSM5_NEUROCOGNITIVE and return the code if found."""
    diagnosis_lower = diagnosis.lower()
    for disorder_key, data in DSM5_NEUROCOGNITIVE.items():
        # Match against the disorder key (e.g. "mild_neurocognitive_disorder")
        if disorder_key.replace("_", " ") in diagnosis_lower:
            return data.get("code", "")
        # Also match common abbreviations / partial labels
        if "mild ncd" in diagnosis_lower and "mild" in disorder_key:
            return data.get("code", "")
        if "major ncd" in diagnosis_lower and "major" in disorder_key:
            return data.get("code", "")
        if "tbi" in diagnosis_lower and "tbi" in disorder_key:
            return data.get("code", "")
    return ""


class INSPECTAdapter:
    """Adapter for INSPECT AI evaluation framework — neuropsych subset."""

    def load_cases(
        self,
        task_name: str = "medqa",
        max_cases: int = 50,
    ) -> tuple[list[DomainCase], list[dict]]:
        """Load INSPECT clinical cases. Returns (cases, ground_truths)."""
        try:
            from inspect_ai.dataset import hf_dataset

            ds = hf_dataset(task_name, split="test")
            cases, ground_truths = [], []
            for i, sample in enumerate(ds):
                if i >= max_cases:
                    break
                case = self._to_domain_case(sample, i)
                gt = self._extract_ground_truth(sample)
                cases.append(case)
                ground_truths.append(gt)
            log.info("inspect_loaded", task=task_name, cases=len(cases))
            return cases, ground_truths
        except ImportError:
            log.warning("inspect_ai_not_installed", note="pip install inspect-ai inspect-evals")
            return self._load_medqa_fallback(max_cases)
        except Exception as e:
            raise load_failed("INSPECT", e) from e

    def _load_medqa_fallback(self, max_cases: int) -> tuple[list[DomainCase], list[dict]]:
        """Fall back to MedQA from HuggingFace as a proxy for INSPECT clinical tasks."""
        try:
            from datasets import load_dataset

            ds = load_dataset("bigbio/med_qa", name="med_qa_en_source", split="test")
            cases, ground_truths = [], []
            for i, record in enumerate(ds):
                if i >= max_cases:
                    break
                question = record.get("question", "")
                options = record.get("options", {})
                raw_input = f"{question}\n\nOptions: {options}"
                case = DomainCase(
                    case_id=f"inspect_medqa_{i}",
                    domain="neuropsychology",
                    raw_input=raw_input,
                    metadata={"source": "inspect_medqa_fallback"},
                )
                answer_idx = record.get("answer_idx", "")
                cases.append(case)
                answer_text = str(options.get(answer_idx, ""))
                ground_truths.append({
                    "dsm5_code": _lookup_dsm5_code(answer_text),
                    "diagnosis": answer_text,
                    "category": "unknown",
                })
            log.info("inspect_medqa_fallback_loaded", cases=len(cases))
            return cases, ground_truths
        except Exception as e:
            raise load_failed(
                "INSPECT MedQA fallback",
                e,
                hint="bigbio/med_qa is public; this usually means no network access.",
            ) from e

    def _to_domain_case(self, sample, idx: int) -> DomainCase:
        raw_input = getattr(sample, "input", str(sample))
        return DomainCase(
            case_id=f"inspect_{idx}",
            domain="neuropsychology",
            raw_input=str(raw_input),
            metadata={"source": "inspect"},
        )

    def _extract_ground_truth(self, sample) -> dict:
        target = getattr(sample, "target", "")
        diagnosis = str(target)
        return {
            "dsm5_code": _lookup_dsm5_code(diagnosis),
            "diagnosis": diagnosis,
            "category": "unknown",
        }
