"""MedAlign benchmark adapter — neuropsychology subset."""

from __future__ import annotations

import re

import structlog

from src.mh_research.config.types import DomainCase

log = structlog.get_logger(__name__)

NEUROPSYCH_KEYWORDS = [
    "cognitive",
    "dementia",
    "alzheimer",
    "neuropsych",
    "memory",
    "psychiatric",
    "dsm",
    "adhd",
    "depression",
    "anxiety",
    "ptsd",
]


class MedAlignAdapter:
    """MedAlign benchmark adapter — neuropsychology subset."""

    def load_cases(
        self,
        max_cases: int = 50,
    ) -> tuple[list[DomainCase], list[dict]]:
        """Load MedAlign neuropsych subset. Returns (cases, ground_truths)."""
        try:
            from datasets import load_dataset

            ds = load_dataset("stanfordmlgroup/medalign", split="test")
            cases, ground_truths = [], []
            for record in ds:
                if len(cases) >= max_cases:
                    break
                instruction = record.get("instruction", "").lower()
                if not any(kw in instruction for kw in NEUROPSYCH_KEYWORDS):
                    continue
                case = self._to_domain_case(record, len(cases))
                gt = self._extract_ground_truth(record)
                cases.append(case)
                ground_truths.append(gt)
            log.info("medalign_loaded", cases=len(cases))
            return cases, ground_truths
        except ImportError:
            log.warning("medalign_datasets_not_installed", note="pip install datasets")
            return [], []
        except Exception as e:
            log.warning("medalign_load_failed", error=str(e))
            return [], []

    def _to_domain_case(self, record: dict, idx: int) -> DomainCase:
        raw_input = f"{record.get('instruction', '')}\n\n{record.get('note', '')}"
        return DomainCase(
            case_id=f"medalign_{idx}",
            domain="neuropsychology",
            raw_input=raw_input,
            metadata={"source": "medalign"},
        )

    def _extract_ground_truth(self, record: dict) -> dict:
        response = record.get("response", "")
        codes = re.findall(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", response)
        dsm_code = codes[0] if codes else ""
        return {
            "dsm5_code": dsm_code,
            "diagnosis": response[:100],
            "category": self._infer_category(response),
        }

    def _infer_category(self, text: str) -> str:
        text_lower = text.lower()
        if any(k in text_lower for k in ["cognitive", "dementia", "alzheimer", "ncd"]):
            return "neurocognitive"
        if any(k in text_lower for k in ["depression", "anxiety", "adhd", "ptsd"]):
            return "psychiatric"
        return "unknown"
