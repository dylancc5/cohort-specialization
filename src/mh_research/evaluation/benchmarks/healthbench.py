"""Adapter for OpenAI HealthBench evaluation format."""

from __future__ import annotations

import json
from pathlib import Path

from src.mh_research.config.types import DomainCase
from src.mh_research.evaluation.benchmarks.errors import BenchmarkUnavailableError


class HealthBenchAdapter:
    """Adapter for OpenAI HealthBench evaluation format.

    Downloads and formats HealthBench evaluation cases for use in EvaluationHarness.
    """

    DATASET_URL = "https://github.com/openai/healthbench"  # informational

    def load_cases(self, split: str = "test", max_cases: int = 50) -> list[DomainCase]:
        """Load HealthBench cases and convert to DomainCase format.

        NOTE: Requires downloading the dataset. Raises FileNotFoundError if not present.
        Data location: data/benchmarks/healthbench/
        """
        data_path = Path("data/benchmarks/healthbench")
        if not data_path.exists():
            raise BenchmarkUnavailableError(
                f"HealthBench data not found at {data_path}. Download from "
                "https://github.com/openai/healthbench and place the split files there."
            )

        split_file = data_path / f"{split}.jsonl"
        if not split_file.exists():
            # Try JSON fallback
            split_file = data_path / f"{split}.json"
        if not split_file.exists():
            raise BenchmarkUnavailableError(
                f"HealthBench split {split!r} not found at {data_path} "
                f"(looked for {split}.jsonl and {split}.json)."
            )

        cases: list[DomainCase] = []
        with open(split_file) as f:
            for i, line in enumerate(f):
                if i >= max_cases:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    hb_case = json.loads(line)
                except json.JSONDecodeError:
                    continue
                cases.append(self.convert_to_domain_case(hb_case))

        return cases

    def convert_to_domain_case(self, hb_case: dict) -> DomainCase:
        """Convert a HealthBench case dict to DomainCase."""
        case_id = str(hb_case.get("id", hb_case.get("case_id", "hb_unknown")))
        # HealthBench stores the conversation as a list of messages
        messages = hb_case.get("messages", [])
        if messages:
            # Concatenate all user turns as the raw input
            user_turns = [m.get("content", "") for m in messages if m.get("role") == "user"]
            raw_input = "\n\n".join(user_turns)
        else:
            raw_input = hb_case.get("prompt", hb_case.get("input", ""))

        return DomainCase(
            case_id=case_id,
            domain="neuropsychology",
            raw_input=raw_input,
            structured_data=hb_case.get("metadata", {}),
            metadata={"source": "healthbench", "split": hb_case.get("split", "")},
        )
