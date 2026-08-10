"""Best-effort parsing of free-text LLM reports into the standard 11 sections.

Every single-shot baseline produces prose; the metrics score a section dict. This
parser is the bridge, and it is shared rather than private to any one baseline --
all four baselines and the completeness metric depend on emitting the same shape.

Known limitation: section detection is header-keyword based, so a report written as
unbroken prose with no section headings parses to zero sections. That is not a
scoring failure, it is an unparseable input, and report_completeness will correctly
read 0.0 for it.
"""

from __future__ import annotations

import re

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
        line_lower = line.lower().strip()
        matched = None
        for section_key, keywords in section_map.items():
            if any(kw in line_lower for kw in keywords):
                matched = section_key
                break
        if matched:
            current_section = matched
            section_content[current_section] = []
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
