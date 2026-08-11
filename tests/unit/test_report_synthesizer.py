"""The synthesizer's headings must stay in sync with what the parser looks for.

report_completeness read 0.000 in every run this project ever did, because no prompt
asked for the schema's sections and the "report" was whichever debate artifact won
the last vote. These tests pin the contract between the two halves.
"""
import pytest

from src.mh_research.evaluation.report_parsing import parse_report_sections
from src.mh_research.quality.report_synthesizer import NEUROPSYCH_SECTIONS


def test_every_emitted_heading_is_recognised_by_the_parser():
    """A heading the synthesizer emits but the parser ignores scores as a missing section."""
    body = "\n\n".join(f"{h}\n{'clinical detail ' * 60}" for h in NEUROPSYCH_SECTIONS)
    parsed = parse_report_sections(body)
    empty = [
        k for k, v in parsed.items()
        if isinstance(v, dict) and not v.get("content", "").strip()
    ]
    assert empty == [], f"headings the parser did not populate: {empty}"


def test_all_eleven_schema_sections_are_covered():
    from src.mh_research.domains.neuropsychology.report_schema import NeuropsychReport

    body = "\n\n".join(f"{h}\n{'clinical detail ' * 60}" for h in NEUROPSYCH_SECTIONS)
    parsed = parse_report_sections(body)
    required = [
        f for f, info in NeuropsychReport.model_fields.items() if info.is_required()
    ]
    missing = [f for f in required if f not in parsed]
    assert missing == [], f"schema fields never produced by synthesis: {missing}"


@pytest.mark.asyncio
async def test_synthesizer_asks_for_the_case_and_the_position():
    """The prompt must carry both, or the report is written from thin air."""
    from src.mh_research.config.types import (
        AgentDraft, AgentVote, ConsensusResult, DomainCase, LLMResponse,
    )
    from src.mh_research.quality.report_synthesizer import ReportSynthesizer

    captured = {}

    class _Spy:
        async def complete_with_retry(self, messages, **kwargs):
            captured["prompt"] = messages[0].content
            return LLMResponse(content="ok", model="spy", usage={}, latency_ms=1.0)

    draft = AgentDraft(agent_id="a", agent_role="analytical_reasoner",
                       content="Mild NCD due to TBI", confidence=0.8, round_number=1)
    consensus = ConsensusResult(
        reached=True, agreement_score=0.9, rounds_taken=2, stability_score=0.8,
        final_draft=draft, all_votes=[], requires_escalation=False,
    )
    case = DomainCase(case_id="C1", domain="neuropsychology",
                      raw_input="WAIS-IV FSIQ = 108", metadata={})

    out = await ReportSynthesizer(_Spy()).synthesize(case, consensus)
    assert out == "ok"
    assert "WAIS-IV FSIQ = 108" in captured["prompt"]
    assert "Mild NCD due to TBI" in captured["prompt"]
    for heading in NEUROPSYCH_SECTIONS:
        assert heading in captured["prompt"]


class TestHeaderDetection:
    """Body prose must never be mistaken for a section heading.

    The parser tested every line against the keyword table, so a sentence like
    "The patient's medical history includes hypertension" matched
    background_history, was treated as a new heading, and reset the section under
    collection. A correctly formatted 11-section gpt-4o-mini report parsed to ONE
    populated section and scored 0.09 completeness.
    """

    def _report(self):
        return "\n".join([
            "# Reason for Referral",
            "The patient was referred by a neurologist following mild TBI. " * 6,
            "",
            "# Background History",
            "The patient's medical history includes controlled hypertension and no "
            "prior psychiatric diagnosis worth noting here. " * 4,
            "",
            "# Cognitive Functioning",
            "Attention and memory performance were assessed; the diagnosis of record "
            "informs this interpretation of executive functioning. " * 4,
        ])

    def test_prose_mentioning_keywords_stays_in_its_section(self):
        parsed = parse_report_sections(self._report())
        assert len(parsed["background_history"]["content"].split()) > 20
        assert len(parsed["cognitive_functioning"]["content"].split()) > 20

    def test_plain_text_headings_without_markdown_still_parse(self):
        text = "\n".join([
            "Reason for Referral:",
            "Referred following mild TBI for cognitive evaluation. " * 8,
            "Recommendations:",
            "Cognitive rehabilitation and sleep evaluation are advised. " * 8,
        ])
        parsed = parse_report_sections(text)
        assert len(parsed["referral_reason"]["content"].split()) >= 50
        assert len(parsed["recommendations"]["content"].split()) >= 50

    def test_a_repeated_heading_does_not_erase_collected_content(self):
        text = "\n".join([
            "# Recommendations",
            "Cognitive rehabilitation is advised for this patient. " * 10,
            "# Recommendations",
        ])
        parsed = parse_report_sections(text)
        assert len(parsed["recommendations"]["content"].split()) >= 50

    def test_long_markdown_line_is_not_a_heading(self):
        assert parse_report_sections(
            "# Reason for Referral\n"
            + "text " * 60
            + "\n# The patient's long history of hypertension is clinically relevant here\n"
        )["referral_reason"]["content"].strip() != ""
