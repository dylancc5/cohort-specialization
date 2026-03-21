"""Load and validate financial report analysis cases from JSON files."""

import json
from pathlib import Path

from src.mh_research.config.types import DomainCase

DEFAULT_CASE_PATH = "data/cases/financial/sample_financial_case.json"


class CaseLoader:
    """Load and validate financial report analysis cases."""

    def __init__(self, case_dir: str | Path = "data/cases/financial"):
        self.case_dir = Path(case_dir)

    def load(self, path: str | Path | None = None) -> DomainCase:
        path = Path(path) if path else Path(DEFAULT_CASE_PATH)
        with open(path) as f:
            data = json.load(f)

        return DomainCase(
            case_id=data["case_id"],
            domain=data.get("domain", "financial"),
            raw_input=data["raw_input"],
            structured_data=data.get("structured_data", {}),
            metadata=data.get("metadata", {}),
        )

    def load_all(self) -> list[DomainCase]:
        cases = []
        for path in sorted(self.case_dir.glob("*.json")):
            cases.append(self.load(path))
        return cases
