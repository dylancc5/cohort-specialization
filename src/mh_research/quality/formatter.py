"""Validate and format domain-specific pipeline reports."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.mh_research.domains.base_domain import BaseDomain

# Known neuropsychology section names and their aliases for text extraction
_NEURO_SECTION_ALIASES: dict[str, list[str]] = {
    "referral_reason": [
        "referral reason", "reason for referral", "reason for evaluation",
        "referral", "purpose",
    ],
    "background_history": [
        "background", "history", "background and history",
        "developmental history", "relevant history",
    ],
    "behavioral_observations": [
        "behavioral observations", "behaviour", "observations",
        "test behavior", "behavioral",
    ],
    "tests_administered": [
        "tests administered", "assessment measures", "instruments",
        "measures administered", "battery",
    ],
    "cognitive_functioning": [
        "cognitive functioning", "cognitive", "intellectual",
        "general cognitive", "iq", "intelligence",
    ],
    "memory_functioning": [
        "memory functioning", "memory", "learning and memory",
        "verbal memory", "visual memory",
    ],
    "language_functioning": [
        "language functioning", "language", "speech and language",
        "verbal ability", "linguistic",
    ],
    "attention_executive": [
        "attention", "executive", "executive functioning",
        "attention and executive", "frontal",
    ],
    "emotional_behavioral": [
        "emotional", "behavioral", "emotional and behavioral",
        "social-emotional", "psychological",
    ],
    "diagnostic_impressions": [
        "diagnostic impressions", "diagnosis", "impressions",
        "diagnostic conclusions", "clinical impressions",
    ],
    "recommendations": [
        "recommendations", "recommendation", "treatment recommendations",
        "suggested interventions", "treatment plan",
    ],
}


class ReportValidationError(ValueError):
    """Raised when a report fails schema validation."""

    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(f"Report validation failed: {errors}")


class ReportFormatter:
    """
    Validate agent output against the domain report schema and format it.
    Domain-agnostic: works with any domain that has a registered report model.
    """

    def __init__(self, domain: "BaseDomain"):
        self._domain = domain

    def validate_and_format(
        self,
        raw_output: str | dict,
        case_id: str = "",
        confidence: float = 0.5,
    ) -> dict:
        """
        Parse raw_output into a domain report dict.
        If raw_output is a string, attempt to extract sections via regex/parsing.
        Validate the result against the domain's report model.
        Raises ReportValidationError if validation fails.
        Returns the validated report as a dict.
        """
        if isinstance(raw_output, dict):
            report_dict = raw_output
        else:
            sections = self.extract_sections_from_text(raw_output)
            # Wrap plain strings in ReportSection-compatible dicts
            report_dict = {
                k: {"content": v, "citations": [], "confidence": confidence}
                for k, v in sections.items()
            }

        # Inject metadata if not already present
        if case_id and "case_id" not in report_dict:
            report_dict["case_id"] = case_id
        if "confidence_overall" not in report_dict:
            report_dict["confidence_overall"] = confidence

        is_valid, errors = self._domain.validate_report(report_dict)
        if not is_valid:
            raise ReportValidationError(errors)

        return report_dict

    def extract_sections_from_text(self, text: str) -> dict[str, str]:
        """
        Parse a free-form text report into section dicts.
        Looks for section headers (ALL CAPS lines, numbered sections, or known section names).
        Falls back to splitting by double-newline if no headers found.
        For neuropsychology, maps extracted text to the 11 known section names.
        """
        # Strategy 1: ALL CAPS headers
        all_caps_pattern = re.compile(r"^([A-Z][A-Z\s/&\-]{3,})\s*$", re.MULTILINE)
        sections = self._split_by_pattern(text, all_caps_pattern)
        if sections:
            return self._map_to_domain_sections(sections)

        # Strategy 2: Numbered sections  e.g. "1. Background"
        numbered_pattern = re.compile(r"^\d+[.)]\s+(.+)$", re.MULTILINE)
        sections = self._split_by_pattern(text, numbered_pattern, group=1)
        if sections:
            return self._map_to_domain_sections(sections)

        # Strategy 3: Title-case headers on their own line
        title_pattern = re.compile(r"^([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,5})\s*$", re.MULTILINE)
        sections = self._split_by_pattern(text, title_pattern)
        if sections:
            return self._map_to_domain_sections(sections)

        # Fallback: split by double newlines and assign sequentially
        blocks = [b.strip() for b in re.split(r"\n{2,}", text) if b.strip()]
        domain_keys = list(_NEURO_SECTION_ALIASES.keys())
        fallback: dict[str, str] = {}
        for i, block in enumerate(blocks):
            key = domain_keys[i] if i < len(domain_keys) else f"section_{i}"
            fallback[key] = block
        return fallback

    def format_for_display(self, report_dict: dict) -> str:
        """
        Format a validated report dict as a clean human-readable string
        using the domain's report model's to_text() method if available.
        """
        report_model_cls = self._domain.report_model
        try:
            report_obj = report_model_cls(**report_dict)
            if hasattr(report_obj, "to_text"):
                return report_obj.to_text()
        except Exception:
            pass

        # Generic fallback
        lines = []
        for key, value in report_dict.items():
            if isinstance(value, dict):
                content = value.get("content", str(value))
            else:
                content = str(value)
            header = key.replace("_", " ").upper()
            lines.append(f"\n{header}\n{'=' * len(header)}\n{content}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _split_by_pattern(
        self,
        text: str,
        pattern: re.Pattern,
        group: int = 0,
    ) -> dict[str, str]:
        """Split text by header pattern. Returns {header: body} dict."""
        matches = list(pattern.finditer(text))
        if len(matches) < 2:
            return {}

        result: dict[str, str] = {}
        for i, m in enumerate(matches):
            header = m.group(group).strip()
            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            result[header] = body
        return result

    def _map_to_domain_sections(self, raw_sections: dict[str, str]) -> dict[str, str]:
        """
        Map extracted section headers to canonical domain section names.
        Uses fuzzy alias matching from _NEURO_SECTION_ALIASES.
        Unrecognized sections are kept under their original key.
        """
        mapped: dict[str, str] = {}
        used_keys: set[str] = set()

        for header, body in raw_sections.items():
            header_lower = header.lower()
            best_key: str | None = None
            for canonical, aliases in _NEURO_SECTION_ALIASES.items():
                if canonical in used_keys:
                    continue
                if any(alias in header_lower or header_lower in alias for alias in aliases):
                    best_key = canonical
                    break
            if best_key:
                used_keys.add(best_key)
                mapped[best_key] = body
            else:
                mapped[header.lower().replace(" ", "_")] = body

        return mapped
