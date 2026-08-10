"""EHRSHOT benchmark adapter — neuropsychology subset."""

from __future__ import annotations

import structlog

from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.benchmarks.errors import (
    BenchmarkUnavailableError,
    load_failed,
    missing_dependency,
)


log = structlog.get_logger(__name__)

NEUROPSYCH_EHRSHOT_TASKS = [
    "guo_los",
    "guo_readmission",
]


class EHRSHOTAdapter:
    """EHRSHOT benchmark adapter — neuropsychology subset."""

    def load_cases(
        self,
        subset: str = "neuropsych",
        max_cases: int = 50,
    ) -> tuple[list[DomainCase], list[dict]]:
        """Load EHRSHOT cases. Returns (cases, ground_truths)."""
        try:
            from datasets import load_dataset

            ds = load_dataset("StanfordShahLab/ehrshot-benchmark", split="test")
            cases, ground_truths = [], []
            for i, record in enumerate(ds):
                if i >= max_cases:
                    break
                case = self._to_domain_case(record, i)
                gt = self._extract_ground_truth(record)
                cases.append(case)
                ground_truths.append(gt)
            log.info("ehrshot_loaded", cases=len(cases))
            return cases, ground_truths
        except ImportError as e:
            raise missing_dependency("EHRSHOT", "datasets", e) from e
        except Exception as e:
            raise load_failed(
                "EHRSHOT",
                e,
                hint=(
                    "EHRSHOT is gated behind a Stanford data-use agreement -- an "
                    "unauthorised download fails exactly like this. Apply at "
                    "https://huggingface.co/datasets/StanfordShahLab/ehrshot-benchmark"
                ),
            ) from e

    def _to_domain_case(self, record: dict, idx: int) -> DomainCase:
        raw_input = record.get("note", record.get("text", str(record)))
        return DomainCase(
            case_id=f"ehrshot_{idx}",
            domain="neuropsychology",
            raw_input=raw_input,
            metadata={"source": "ehrshot", "record_id": str(record.get("patient_id", idx))},
        )

    def _extract_ground_truth(self, record: dict) -> dict:
        icd_code = record.get("code", "")
        return {
            "dsm5_code": icd_code,
            "diagnosis": record.get("label", ""),
            "category": "neurocognitive",
        }
