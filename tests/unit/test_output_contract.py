"""Every compared system must be given the same output contract.

report_completeness was 1.000 for the pipeline and 0.245-0.518 for the baselines in
the first real 10-case run. The pipeline's ReportSynthesizer names the eleven headings
exactly; three of the four baselines only asked for "a complete 11-section report"
without ever saying what the sections were. The one baseline that did name them
(prompt_engineering) scored highest of the four -- which says more about its prompt
than about prompt engineering as a technique.

A comparison that does not hold the output contract fixed measures formatting
instructions, not reasoning. These tests pin the contract across all systems.
"""

import pytest

from src.mh_research.config.loader import get_mock_config
from src.mh_research.config.models import ModelConfig
from src.mh_research.config.types import ChatMessage, DomainCase, LLMResponse
from src.mh_research.evaluation.report_parsing import required_sections_instruction
from src.mh_research.quality.report_synthesizer import NEUROPSYCH_SECTIONS


class _SpyClient:
    """Captures the prompt a baseline sends instead of calling a model."""

    model_name = "spy"

    def __init__(self):
        self.model_config = ModelConfig(
            name="spy", provider="openai", model_id="gpt-4o-mini",
            role="analytical_reasoner",
        )
        self.prompts: list[str] = []
        self.cost_tracker = None
        self.cost_phase = ""
        self.cost_round = 0

    async def _respond(self, messages):
        self.prompts.append(" ".join(m.content for m in messages))
        return LLMResponse(content="Reason for Referral\n" + "word " * 60,
                           model="spy", usage={}, latency_ms=1.0)

    async def complete(self, messages, **kwargs):
        return await self._respond(messages)

    async def complete_with_retry(self, messages, **kwargs):
        return await self._respond(messages)


def _case():
    return DomainCase(case_id="C1", domain="neuropsychology",
                      raw_input="WAIS-IV FSIQ = 108", metadata={})


def test_instruction_lists_every_section_the_synthesizer_emits():
    text = required_sections_instruction()
    for heading in NEUROPSYCH_SECTIONS:
        assert heading in text, heading


@pytest.mark.asyncio
@pytest.mark.parametrize("baseline_name", ["rag_only", "finetune_only", "cot", "prompt_eng"])
async def test_every_baseline_is_told_the_headings(baseline_name):
    cfg = get_mock_config()
    spy = _SpyClient()

    if baseline_name == "rag_only":
        from src.mh_research.evaluation.baselines.rag_only import RAGOnlyBaseline
        from src.mh_research.rag import VectorStore

        class _EmptyStore:
            def query(self, **kwargs):
                return [], [], []

        baseline = RAGOnlyBaseline(cfg, _EmptyStore(), spy)
    elif baseline_name == "finetune_only":
        from src.mh_research.evaluation.baselines.finetune_only import FinetuneOnlyBaseline
        baseline = FinetuneOnlyBaseline(cfg, spy)
    elif baseline_name == "cot":
        from src.mh_research.evaluation.baselines.cot_baseline import CoTBaseline
        baseline = CoTBaseline(cfg, spy, mock_mode=False)
    else:
        from src.mh_research.evaluation.baselines.prompt_eng import PromptEngineeringBaseline
        baseline = PromptEngineeringBaseline(cfg, spy, variant="zero_shot")

    await baseline.run(_case())

    assert spy.prompts, f"{baseline_name} made no LLM call"
    sent = spy.prompts[0]
    missing = [h for h in NEUROPSYCH_SECTIONS if h not in sent]
    assert missing == [], f"{baseline_name} was not told: {missing}"
