"""Render a finished debate into the structured report the domain schema expects.

Why this exists
---------------
No prompt in the pipeline ever told an agent what shape the final report should take.
The domain system prompt describes *how to think* like a neuropsychologist; the
collaborative prompt asks for "a refined position"; the adversarial prompt asks the
agent to challenge the majority and overwrites its draft with the critique. So the
"report" handed to the formatter was whichever debate artifact won the final vote --
in a real two-vendor run, a devil's-advocate essay beginning "In challenging the
emerging consensus...".

That is why ``report_completeness`` read 0.000 in every run this project has ever
done, mock and real alike. It was previously attributed to the mock fixture being
headerless prose; the fixture was innocent. The pipeline never asked for sections.

Debate position and deliverable report are different artifacts, and this module is
the seam between them: the debate decides *what is true*, this step renders it in the
form the schema, the parser, and the metrics all agree on.

The section headings emitted here are matched to the keywords
:func:`report_parsing.parse_report_sections` actually looks for. Change one and you
must change the other, or reports will parse to empty sections and score 0.0 while
looking fine to a human reader.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage

if TYPE_CHECKING:
    from src.mh_research.config.types import ConsensusResult, DomainCase
    from src.mh_research.models.base import BaseLLMClient

log = structlog.get_logger()

#: Headings the synthesizer emits, in report order. Each maps to a key that
#: parse_report_sections() recognises via its keyword table.
NEUROPSYCH_SECTIONS: tuple[str, ...] = (
    "Reason for Referral",
    "Background History",
    "Behavioral Observations",
    "Tests Administered",
    "Cognitive Functioning",
    "Memory Functioning",
    "Language Functioning",
    "Attention and Executive Functioning",
    "Emotional and Behavioral Functioning",
    "Diagnostic Impressions",
    "Recommendations",
)

_PROMPT = """You are writing the final neuropsychological evaluation report.

A panel of specialists has debated this case and reached the position below. Your job \
is NOT to re-open the debate -- it is to render the agreed position as a formal report.

PANEL'S FINAL POSITION:
{position}

PANEL AGREEMENT: {agreement:.0%} across {rounds} round(s) of debate.

--- BEGIN CASE DATA ---
{case_text}
--- END CASE DATA ---

Write the report using EXACTLY these section headings, each on its own line, in this \
order:

{sections}

Requirements:
- Every section must contain at least 50 words of substantive clinical content.
- Cite specific test scores with percentiles (e.g. "WMI = 92, 30th percentile, Low \
Average range"). Use ONLY scores that appear in the case data above -- do not invent \
scores.
- The "Diagnostic Impressions" section must state the primary diagnosis explicitly and \
include its DSM-5 code in numeric form (e.g. 331.83).
- Write prose under each heading. Do not use bullet-only sections.
"""


class ReportSynthesizer:
    """Turns a consensus position into a schema-shaped report."""

    def __init__(self, client: "BaseLLMClient", sections: tuple[str, ...] = NEUROPSYCH_SECTIONS):
        self._client = client
        self._sections = sections

    async def synthesize(self, case: "DomainCase", consensus: "ConsensusResult") -> str:
        """Return report text with the standard headings.

        One extra LLM call per case. At gpt-4o-mini rates that is a fraction of a cent
        against a debate that costs dollars, and it is the only call in the pipeline
        whose output is the actual deliverable.
        """
        prompt = _PROMPT.format(
            position=consensus.final_draft.content,
            agreement=consensus.agreement_score,
            rounds=consensus.rounds_taken,
            case_text=case.raw_input,
            sections="\n".join(self._sections),
        )
        response = await self._client.complete_with_retry(
            [ChatMessage(role="user", content=prompt)]
        )
        log.info(
            "report_synthesized",
            case_id=case.case_id,
            chars=len(response.content),
        )
        return response.content
