"""Load and validate legal contract review cases from JSON files."""

import json
from pathlib import Path

from src.mh_research.config.types import DomainCase

DEFAULT_CASE_PATH = "data/cases/legal/sample_contract_case.json"


class CaseLoader:
    """Load and validate legal contract review cases."""

    def __init__(self, case_dir: str | Path = "data/cases/legal"):
        self.case_dir = Path(case_dir)

    def load(self, path: str | Path | None = None) -> DomainCase:
        path = Path(path) if path else Path(DEFAULT_CASE_PATH)
        with open(path) as f:
            data = json.load(f)

        return DomainCase(
            case_id=data["case_id"],
            domain=data.get("domain", "legal"),
            raw_input=data["raw_input"],
            structured_data=data.get("structured_data", {}),
            metadata=data.get("metadata", {}),
        )

    def load_all(self) -> list[DomainCase]:
        cases = []
        for path in sorted(self.case_dir.glob("*.json")):
            cases.append(self.load(path))
        return cases
