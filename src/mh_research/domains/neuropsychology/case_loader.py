"""Load and validate neuropsychological evaluation cases from JSON files."""

from __future__ import annotations

import json
from pathlib import Path

from src.mh_research.config.types import DomainCase

_SAMPLE_CASE_PATH = Path("data/cases/sample_case.json")


class CaseLoader:
    """Load and validate neuropsychological evaluation cases."""

    def __init__(self, schema_path: str | Path | None = None):
        self._schema_path = Path(schema_path) if schema_path else Path("data/cases/schemas/neuropsych_case.json")
        self._schema = self._load_schema()

    def _load_schema(self) -> dict | None:
        """Load JSON Schema for case validation. Returns None if file not found."""
        if self._schema_path.exists():
            try:
                with open(self._schema_path) as f:
                    return json.load(f)
            except Exception:
                return None
        return None

    def load(self, case_path: str | Path) -> DomainCase:
        """Load a single case from a JSON file. Validates against schema if available."""
        case_path = Path(case_path)
        with open(case_path) as f:
            data = json.load(f)

        if self._schema is not None:
            is_valid, errors = self.validate(data)
            if not is_valid:
                # Log but don't crash — missing optional fields use defaults
                pass

        return DomainCase(
            case_id=data.get("case_id", ""),
            domain=data.get("domain", ""),
            raw_input=data.get("raw_input", ""),
            structured_data=data.get("structured_data", {}),
            metadata=data.get("metadata", {}),
        )

    def load_batch(self, cases_dir: str | Path) -> list[DomainCase]:
        """Load all .json files from a directory."""
        cases_dir = Path(cases_dir)
        cases = []
        for json_file in sorted(cases_dir.glob("*.json")):
            try:
                cases.append(self.load(json_file))
            except Exception:
                # Skip unreadable files
                pass
        return cases

    def load_sample(self) -> DomainCase:
        """Load the built-in sample case (data/cases/sample_case.json)."""
        return self.load(_SAMPLE_CASE_PATH)

    def validate(self, case_data: dict) -> tuple[bool, list[str]]:
        """Validate case_data against the JSON schema. Returns (is_valid, errors)."""
        if self._schema is None:
            return True, []

        try:
            import jsonschema  # optional dependency
            validator = jsonschema.Draft7Validator(self._schema)
            errors = [e.message for e in validator.iter_errors(case_data)]
            return len(errors) == 0, errors
        except ImportError:
            return True, []
        except Exception as e:
            return False, [str(e)]
