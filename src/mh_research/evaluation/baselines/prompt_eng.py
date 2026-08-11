"""Baseline 3: Prompt engineering — zero-shot and few-shot GPT-4."""

from __future__ import annotations

import time

from src.mh_research.config.models import PipelineConfig
from src.mh_research.evaluation.report_parsing import required_sections_instruction
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ChatMessage,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.models import BaseLLMClient

from src.mh_research.evaluation.report_parsing import parse_report_sections

_FEW_SHOT_EXAMPLES = """\
--- Example 1 (abbreviated) ---
Case: 52yo female, WAIS-IV FSIQ=85, WMI=78 (7th pct), PSI=81 (10th pct). Referred for memory concerns post-COVID.
Report excerpt:
  Diagnostic Impressions: Mild Neurocognitive Disorder (DSM-5 331.83) related to COVID-19. WMI and PSI scores
  fall below average, consistent with neurocognitive sequelae.
  Recommendations: Neuropsychological re-evaluation in 12 months. Cognitive rehabilitation referral. Sleep study.

--- Example 2 (abbreviated) ---
Case: 34yo male, PHQ-9=18, WAIS-IV FSIQ=102, no significant cognitive deficits. Referred for concentration issues.
Report excerpt:
  Diagnostic Impressions: Major Depressive Disorder (DSM-5 296.22), moderate severity. Cognitive complaints
  appear secondary to depressive symptomatology rather than primary NCD.
  Recommendations: Psychiatric consultation for pharmacotherapy. CBT referral. Re-evaluate cognition when
  depression is in remission.
"""


class PromptEngineeringBaseline:
    """Baseline 3: Prompt engineering — zero-shot and few-shot GPT-4.

    Two variants: zero-shot (no examples) and few-shot (2-3 worked examples in prompt).
    """

    name = "prompt_engineering"

    #: This baseline was the only one that named the report's sections, and it scored
    #: highest of the four on completeness (0.518 vs 0.245-0.336) in the first real run
    #: -- which says more about the prompt than about prompt engineering as a technique.
    #: All systems now share one output contract so the comparison isolates reasoning.
    @property
    def ZERO_SHOT_SYSTEM(self) -> str:  # noqa: N802 - kept as the original name
        return (
            "You are an expert neuropsychologist. Analyze the following case and provide "
            "a complete neuropsychological evaluation report.\n\n"
            + required_sections_instruction()
            + "\n\nApply DSM-5-TR criteria explicitly."
        )

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient, variant: str = "zero_shot"):
        """variant: "zero_shot" or "few_shot" """
        self._config = config
        self._llm = llm_client
        self._variant = variant

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"prompt_engineering_{self._variant}"

    async def run(self, case: DomainCase) -> PipelineOutput:
        """Generate report with carefully engineered prompt, no RAG."""
        start = time.monotonic()

        if self._variant == "few_shot":
            system_content = self.ZERO_SHOT_SYSTEM + "\n\n" + self._build_few_shot_examples()
        else:
            system_content = self.ZERO_SHOT_SYSTEM

        messages = [
            ChatMessage(role="system", content=system_content),
            ChatMessage(
                role="user",
                content="Please analyze the following case:\n\n" + case.raw_input,
            ),
        ]

        response = await self._llm.complete_with_retry(messages)
        elapsed_ms = (time.monotonic() - start) * 1000.0

        draft = AgentDraft(
            agent_id=self._llm.model_name,
            agent_role=f"prompt_engineering_{self._variant}",
            round_number=1,
            content=response.content,
            reasoning_trace=[
                f"Applied {self._variant} prompt engineering",
                "Generated structured report",
            ],
            confidence=0.72,
        )
        vote = AgentVote(
            agent_id=self._llm.model_name,
            vote_weight=1.0,
            position=response.content[:200],
            confidence=0.72,
            supporting_arguments=[f"{self._variant} expert prompt"],
            dissenting_arguments=[],
        )
        consensus = ConsensusResult(
            reached=True,
            agreement_score=1.0,
            rounds_taken=1,
            stability_score=1.0,
            final_draft=draft,
            all_votes=[vote],
            requires_escalation=False,
        )

        report = parse_report_sections(response.content)

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report,
            consensus=consensus,
            confidence=0.72,
            processing_time_ms=elapsed_ms,
        )

    def _build_few_shot_examples(self) -> str:
        """Return 1-2 abbreviated worked examples as few-shot demonstrations."""
        return "Here are two abbreviated example cases and report excerpts to guide your format:\n\n" + _FEW_SHOT_EXAMPLES
