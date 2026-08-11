"""Best-effort parsing of free-text LLM reports into the standard 11 sections.

Every single-shot baseline produces prose; the metrics score a section dict. This
parser is the bridge, and it is shared rather than private to any one baseline --
all four baselines and the completeness metric depend on emitting the same shape.

Section detection is header-keyword based *on lines that look like headers*. It used
to test every line, so body prose mentioning "history", "attention" or "diagnosis"
was read as a new heading, which reset the section under collection and discarded
everything gathered so far. A correctly formatted eleven-section report from
gpt-4o-mini parsed to one populated section and scored 0.09 completeness.

Known limitation: a report written as unbroken prose with no headings still parses to
zero sections. That is an unparseable input rather than a scoring failure, and
report_completeness correctly reads 0.0 for it.
"""

from __future__ import annotations

import re

#: A heading is short. Body prose that merely mentions "history" or "attention" is not.
#: Without this bound, every sentence containing a section keyword was read as a new
#: heading -- which reset the section being collected and threw its content away. A
#: real gpt-4o-mini report with eleven correct markdown headings parsed to exactly one
#: populated section because of it, and report_completeness scored 0.09.
_MAX_HEADER_WORDS = 8

#: Leading markdown/numbering noise to strip before matching: "## ", "**", "3. ", "- ".
_HEADER_DECORATION = re.compile(r"^[\s>#*_\-]*(?:\d+[.)]\s*)?|[\s*_:#]+$")


def _match_header(line: str, section_map: dict[str, list[str]]) -> str | None:
    """Return the section a line *heads*, or None if it is body text.

    Markdown headings (``# Reason for Referral``) and bold/plain headings are all
    accepted; a sentence that happens to contain a keyword is not.
    """
    stripped = line.strip()
    if not stripped:
        return None

    is_markdown_heading = stripped.startswith("#")
    core = _HEADER_DECORATION.sub("", stripped).strip().lower()
    if not core:
        return None

    # Anything sentence-length is body text. This applies even to a markdown line:
    # "# The patient's history of hypertension is relevant" heads nothing.
    if len(core.split()) > _MAX_HEADER_WORDS:
        return None

    for section_key, keywords in section_map.items():
        if any(kw in core for kw in keywords):
            return section_key
    return None


def parse_report_sections(text: str) -> dict:
    """Best-effort parse of LLM-generated report into standard sections."""

    section_map = {
        "referral_reason": ["reason for referral", "referral reason"],
        "background_history": ["background", "history", "background history"],
        "behavioral_observations": ["behavioral observation", "behavioural observation"],
        "tests_administered": ["tests administered", "assessment instruments"],
        "cognitive_functioning": ["cognitive functioning", "cognitive performance"],
        "memory_functioning": ["memory functioning", "memory performance"],
        "language_functioning": ["language functioning", "language performance"],
        "attention_executive": ["attention", "executive functioning"],
        "emotional_behavioral": ["emotional", "behavioral functioning"],
        "diagnostic_impressions": ["diagnostic impression", "diagnosis"],
        "recommendations": ["recommendation"],
    }

    report: dict = {
        "primary_diagnosis": "",
        "dsm5_codes": [],
    }

    # Extract DSM-5 codes from full text
    codes = re.findall(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", text)
    report["dsm5_codes"] = list(dict.fromkeys(codes))  # deduplicate preserving order

    # Split text into lines to find section headers
    lines = text.split("\n")
    current_section = None
    section_content: dict[str, list[str]] = {}

    for line in lines:
        matched = _match_header(line, section_map)
        if matched:
            # A section may legitimately be introduced once. Re-matching the same
            # heading later (a summary that repeats it) must not wipe what was
            # already collected.
            section_content.setdefault(matched, [])
            current_section = matched
        elif current_section:
            section_content[current_section].append(line)

    for key, content_lines in section_content.items():
        content = "\n".join(content_lines).strip()
        report[key] = {"content": content, "citations": [], "confidence": 0.7}

    # Fill missing sections with empty content
    for key in section_map:
        if key not in report:
            report[key] = {"content": "", "citations": [], "confidence": 0.5}

    # Extract primary diagnosis from diagnostic impressions
    diag = report.get("diagnostic_impressions", {})
    if isinstance(diag, dict):
        diag_text = diag.get("content", "")
        if diag_text:
            # Use first sentence as primary diagnosis
            first_sentence = diag_text.split(".")[0].strip()
            report["primary_diagnosis"] = first_sentence

    return report


#: Every system compared in the harness must be told the same output contract.
#: Baselines asked for "a complete 11-section report" without ever naming the
#: sections, while the pipeline's ReportSynthesizer lists them exactly -- so
#: report_completeness (1.000 vs 0.245-0.518 in the first real run) was substantially
#: measuring which system was told the headings, not which system reasons better.
#: Any comparison that does not hold the output contract fixed is confounded.
def required_sections_instruction() -> str:
    from src.mh_research.quality.report_synthesizer import NEUROPSYCH_SECTIONS

    return (
        "Use EXACTLY these section headings, each on its own line, in this order:\n"
        + "\n".join(NEUROPSYCH_SECTIONS)
        + "\n\nEvery section must contain at least 50 words. Cite specific test scores "
        "with percentiles, and state the primary diagnosis with its DSM-5 code "
        "(e.g. 331.83) in the Diagnostic Impressions section."
    )
