"""MockLLMClient — deterministic, no-network LLM client for testing and demos."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse
from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()

# Default fixtures path relative to project root
_DEFAULT_FIXTURES = Path(__file__).parent.parent.parent.parent / "tests" / "fixtures" / "mock_responses.json"

# Built-in scripted responses for the TBI case demo
# Case: 45yo male attorney, mild TBI 8 months post-injury
# WAIS-IV: WMI=92, PSI=88, VCI=118; PHQ-9=11 (subclinical depression)
# Correct dx: Mild Neurocognitive Disorder (DSM-5 331.83)
_BUILTIN_RESPONSES: dict[str, dict[str, dict[str, str]]] = {
    "analytical_reasoner": {  # gpt4
        "round_1": (
            "Analyzing this case systematically: The 45-year-old attorney presents 8 months "
            "post-mild TBI with a clear neuropsychological profile. WAIS-IV data shows selective "
            "cognitive impairment — Working Memory Index (WMI=92) and Processing Speed Index "
            "(PSI=88) fall in the low-average range, while Verbal Comprehension (VCI=118) remains "
            "superior, consistent with premorbid intellectual functioning. This dissociation is "
            "characteristic of post-concussive neurocognitive sequelae. The pattern is not "
            "explained by depression alone (PHQ-9=11 is subclinical and insufficient to produce "
            "this degree of processing speed deficit). Duration exceeds the acute phase threshold. "
            "DSM-5 criteria for Mild Neurocognitive Disorder (331.83) are met: (1) modest decline "
            "from premorbid baseline, (2) does not interfere with independence, (3) not better "
            "explained by delirium or major psychiatric disorder. Primary diagnosis: Mild "
            "Neurocognitive Disorder due to Traumatic Brain Injury (DSM-5 331.83). Confidence: 0.88."
        ),
        "round_2": (
            "After reviewing the cohort's arguments, I maintain my primary diagnosis of Mild "
            "Neurocognitive Disorder due to TBI (DSM-5 331.83). The neuropsychological signature — "
            "domain-specific deficits in working memory and processing speed with preserved verbal "
            "abilities — is well-established in mild TBI literature. I acknowledge Claude's point "
            "about depression's potential contribution; however, a PHQ-9 of 11 typically does not "
            "produce the magnitude of PSI deficit seen here without concurrent neuropathology. "
            "The temporal relationship (8 months post-injury, persistent symptoms) further supports "
            "a structural rather than purely affective etiology. I concur with the consensus "
            "position. Recommended specifier: due to traumatic brain injury. Treatment should "
            "address both the neurocognitive deficits and the subclinical depression, which may "
            "be amplifying symptom burden."
        ),
    },
    "cautious_synthesizer": {  # claude
        "round_1": (
            "I approach this case with measured caution. The neuropsychological data are consistent "
            "with post-TBI neurocognitive disorder, but I want to flag an important complicating "
            "factor before reaching consensus. The PHQ-9 score of 11 places this patient in the "
            "moderate depression range, and depression is well-documented to impair both working "
            "memory (WMI=92) and processing speed (PSI=88) independently of structural brain "
            "injury. Before confidently attributing these deficits solely to TBI sequelae, we "
            "should consider: (1) Was a formal depression evaluation conducted? (2) What is the "
            "timeline — did cognitive symptoms precede or follow the mood symptoms? (3) Are the "
            "WMI/PSI deficits of a magnitude typical for mild TBI or more consistent with "
            "affective interference? I provisionally support Mild NCD due to TBI, but would "
            "code it as: Mild Neurocognitive Disorder due to TBI with comorbid depressive "
            "features. This dual coding preserves diagnostic accuracy while ensuring the "
            "depression is not undertreated."
        ),
        "round_2": (
            "Having reviewed the other agents' analyses, I am moving toward the consensus position "
            "while maintaining my caveat about depression. I agree that Mild Neurocognitive "
            "Disorder due to TBI (DSM-5 331.83) is the primary diagnosis — the pattern of "
            "selective WMI and PSI impairment with preserved VCI is more characteristic of "
            "focal post-TBI deficits than of pure affective disorder. However, I continue to "
            "flag that the PHQ-9=11 score represents a clinically meaningful complication. "
            "My updated position: primary diagnosis Mild NCD due to TBI, with a secondary "
            "notation of subclinical depressive disorder (PHQ-9=11) that warrants monitoring "
            "and may be contributing to the reported functional difficulties. Confidence in "
            "primary diagnosis: 0.82. I join the consensus with this qualifier preserved."
        ),
    },
    "multimodal_integrator": {  # gemini
        "round_1": (
            "Integrating across multiple evidence streams for this case: The neuropsychometric "
            "data (WMI=92, PSI=88 vs. VCI=118) provides the quantitative backbone, but a "
            "complete picture requires considering the patient's occupational demands and "
            "chronobiological factors. As a practicing attorney, this patient's baseline "
            "cognitive demands are high — a WMI of 92 represents a substantial functional "
            "decrement from a likely premorbid level in the 115-125 range. Additionally, "
            "sleep disruption is highly prevalent post-TBI and independently degrades processing "
            "speed and working memory through hippocampal consolidation interference. The "
            "multimodal profile — TBI mechanism + neuropsychometric signature + occupational "
            "impact + subclinical mood symptoms — coheres most strongly with Mild Neurocognitive "
            "Disorder due to Traumatic Brain Injury (DSM-5 331.83). The Gestalt here is "
            "post-TBI neurocognitive syndrome with possible sleep-mediated amplification. "
            "Confidence: 0.85. Recommend polysomnography to evaluate sleep architecture."
        ),
        "round_2": (
            "Converging toward consensus: The cohort analysis reinforces my Round 1 assessment. "
            "Mild Neurocognitive Disorder due to TBI (DSM-5 331.83) integrates all available "
            "evidence streams most parsimoniously. I note the productive tension between the "
            "analytical and cautious perspectives — the depression flag is valid, but as GPT-4 "
            "correctly notes, the PSI=88 deficit magnitude exceeds what subclinical depression "
            "typically produces alone. My multimodal synthesis: the selective fronto-parietal "
            "network vulnerability common in mild TBI explains the WMI/PSI pattern; depression "
            "is likely reactive (injury-related life disruption) rather than primary; sleep "
            "disruption may amplify both. Diagnosis: Mild NCD due to TBI with secondary "
            "monitoring of depressive symptoms and sleep quality. Confidence: 0.87."
        ),
    },
    "pattern_matcher": {  # llama
        "round_1": (
            "Pattern matching against documented mild TBI cases in the neuropsychological "
            "literature: This presentation closely matches the canonical post-concussive "
            "neurocognitive profile described in McCrea et al. (2013), Bigler (2008), and "
            "the ACRM mild TBI task force reports. The key pattern: dissociated WAIS-IV profile "
            "with working memory and processing speed deficits against a background of preserved "
            "or superior verbal comprehension. This triple dissociation (WMI impaired, PSI "
            "impaired, VCI preserved) appears in approximately 68% of chronic mild TBI cases "
            "at the 6-12 month mark. Prior case matching returns: Mild Neurocognitive Disorder "
            "due to TBI in >80% of structurally analogous presentations. Alternative hypotheses "
            "— ADHD presentation, depression-related cognitive interference, malingering — "
            "each fail to account for the selective PSI impairment without VCI involvement. "
            "Diagnosis: Mild NCD due to TBI (DSM-5 331.83). High similarity match. "
            "Confidence: 0.86."
        ),
        "round_2": (
            "Accepting the majority view. The pattern evidence converges unambiguously on "
            "Mild Neurocognitive Disorder due to TBI (DSM-5 331.83). My case-base reasoning "
            "from Round 1 aligns with the analytical decomposition from GPT-4, the multimodal "
            "synthesis from Gemini, and the ensemble weighting from Mixtral. I acknowledge "
            "Claude's depression qualifier — it is clinically sound and should be documented "
            "in the formulation. Final position: Mild NCD due to TBI as primary diagnosis; "
            "subclinical depression as complicating factor requiring monitoring. Confidence "
            "updated to 0.90 given cohort convergence."
        ),
    },
    "ensemble_thinker": {  # mixtral
        "round_1": (
            "Applying ensemble weighting across three candidate hypotheses for this presentation: "
            "H1 — Mild Neurocognitive Disorder due to TBI (DSM-5 331.83): The selective WMI/PSI "
            "deficits with preserved VCI, combined with 8-month post-TBI timeline, yield a "
            "posterior probability of ~0.72. H2 — Depressive pseudodementia with comorbid TBI: "
            "PHQ-9=11 is not diagnostic of MDD; the cognitive profile is more lateralized than "
            "typical depressive cognitive interference; posterior ~0.18. H3 — Persistent "
            "post-concussive syndrome without formal NCD criteria: Would require evidence that "
            "deficits do not represent a meaningful decline from baseline; given VCI=118 and "
            "occupational demands, this seems unlikely; posterior ~0.10. Ensemble vote: H1 wins "
            "with 72% probability mass. Diagnosis: Mild NCD due to TBI. Confidence: 0.75. "
            "Note: uncertainty is higher than other agents due to the unresolved depression "
            "contribution — recommend structured differential workup."
        ),
        "round_2": (
            "Ensemble update after cohort deliberation: incorporating the analytical framework "
            "from GPT-4 and the pattern-matching evidence from LLaMA, I am revising posterior "
            "estimates. H1 (Mild NCD due to TBI): 0.85. H2 (Depression-primary): 0.10. "
            "H3 (Post-concussive syndrome without NCD): 0.05. The cohort has provided "
            "sufficient evidence to shift the ensemble toward H1. Key updating factors: "
            "(1) PSI=88 magnitude inconsistent with subclinical depression alone; "
            "(2) 8-month duration meets NCD persistence criterion; "
            "(3) VCI preservation argues against global affective suppression. "
            "Consensus diagnosis: Mild Neurocognitive Disorder due to TBI (DSM-5 331.83). "
            "Confidence: 0.83. I endorse the majority position."
        ),
    },
}

_VOTE_RESPONSES: dict[str, dict] = {
    "analytical_reasoner": {
        "position": "Mild Neurocognitive Disorder due to Traumatic Brain Injury (DSM-5 331.83)",
        "confidence": 0.88,
        "supporting_arguments": [
            "Selective WMI/PSI deficits with preserved VCI is the canonical post-TBI neuropsychological signature",
            "8-month duration meets persistence criterion for NCD diagnosis",
            "PHQ-9=11 insufficient to account for the magnitude of PSI impairment without structural etiology",
        ],
        "dissenting_arguments": [
            "Depression's contribution cannot be fully ruled out without longitudinal cognitive testing",
        ],
    },
    "cautious_synthesizer": {
        "position": "Mild Neurocognitive Disorder due to TBI with comorbid subclinical depression",
        "confidence": 0.82,
        "supporting_arguments": [
            "TBI mechanism with neuropsychometric signature supports NCD diagnosis",
            "Dual coding ensures depressive complication is not undertreated",
        ],
        "dissenting_arguments": [
            "Depression contribution (PHQ-9=11) warrants ongoing differential monitoring",
        ],
    },
    "multimodal_integrator": {
        "position": "Mild Neurocognitive Disorder due to Traumatic Brain Injury (DSM-5 331.83)",
        "confidence": 0.87,
        "supporting_arguments": [
            "Multimodal convergence: neurometrics + occupational impact + injury mechanism",
            "Sleep disruption may amplify but does not replace the structural NCD etiology",
        ],
        "dissenting_arguments": [
            "Polysomnography not yet obtained — sleep-mediated amplification unquantified",
        ],
    },
    "pattern_matcher": {
        "position": "Mild Neurocognitive Disorder due to Traumatic Brain Injury (DSM-5 331.83)",
        "confidence": 0.90,
        "supporting_arguments": [
            "High match to documented mild TBI case profiles in literature",
            "Triple dissociation pattern (WMI low, PSI low, VCI preserved) present in >68% of mild TBI at 6-12 months",
        ],
        "dissenting_arguments": [
            "No access to pre-injury baseline testing for definitive comparison",
        ],
    },
    "ensemble_thinker": {
        "position": "Mild Neurocognitive Disorder due to Traumatic Brain Injury (DSM-5 331.83)",
        "confidence": 0.83,
        "supporting_arguments": [
            "Ensemble posterior H1=0.85 after cohort deliberation",
            "All alternative hypotheses have low posterior probability given full evidence",
        ],
        "dissenting_arguments": [
            "Residual 15% probability mass across alternative hypotheses warrants documentation",
        ],
    },
}


class MockLLMClient(BaseLLMClient):
    """Deterministic mock LLM client. No network calls. Uses scripted responses."""

    def __init__(self, model_config: "ModelConfig", fixtures_path: str | None = None):
        super().__init__(model_config)
        self._call_count: dict[str, int] = {}
        self._responses = self._load_fixtures(fixtures_path)

    def _load_fixtures(self, path: str | None) -> dict:
        fixtures_file = Path(path) if path else _DEFAULT_FIXTURES
        if fixtures_file.exists():
            try:
                with open(fixtures_file) as f:
                    data = json.load(f)
                log.info("mock_fixtures_loaded", path=str(fixtures_file))
                return data
            except (json.JSONDecodeError, OSError) as exc:
                log.warning("mock_fixtures_load_failed", path=str(fixtures_file), error=str(exc))
        log.info("mock_using_builtin_responses", model=self.model_name)
        return {}

    def _get_builtin_response(self, agent_role: str, round_number: int) -> str:
        role_responses = _BUILTIN_RESPONSES.get(agent_role, {})
        round_key = f"round_{round_number}"
        if round_key in role_responses:
            return role_responses[round_key]
        # Fallback: cycle through available rounds
        available = list(role_responses.values())
        if available:
            return available[round_number % len(available)]
        return (
            f"[Mock response for {agent_role} round {round_number}] "
            "Assessment: Mild Neurocognitive Disorder due to TBI (DSM-5 331.83) is the most "
            "supported diagnosis given the neuropsychometric profile."
        )

    def get_scripted_draft(self, agent_role: str, round_number: int) -> str:
        """Return a pre-written neuropsych draft for the given role and round."""
        return self._get_builtin_response(agent_role, round_number)

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        agent_id = self.model_name
        call_idx = self._call_count.get(agent_id, 0)
        self._call_count[agent_id] = call_idx + 1

        # Try to get response from loaded fixtures first
        if self._responses:
            role = self.model_config.role
            agent_key = self.model_name
            agents_data = self._responses.get("agents", {})
            if agent_key in agents_data:
                agent_data = agents_data[agent_key]
                drafts = agent_data.get("drafts", {})
                # Cycle through rounds based on call count
                round_num = (call_idx % 2) + 1
                round_key = f"round_{round_num}"
                if round_key in drafts:
                    content = drafts[round_key]
                    log.debug("mock_complete_fixture", model=self.model_name, call_idx=call_idx)
                    return LLMResponse(
                        content=content,
                        model=self.model_config.model_id,
                        usage={"prompt_tokens": 150, "completion_tokens": len(content.split())},
                        latency_ms=0.0,
                    )

        # Fall back to built-in responses
        role = self.model_config.role
        round_num = (call_idx % 2) + 1
        content = self._get_builtin_response(role, round_num)
        log.debug("mock_complete_builtin", model=self.model_name, role=role, round=round_num)
        return LLMResponse(
            content=content,
            model=self.model_config.model_id,
            usage={"prompt_tokens": 150, "completion_tokens": len(content.split())},
            latency_ms=0.0,
        )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        log.info("mock_fine_tune_stub", model=self.model_name, dataset=dataset.name)
        return FineTuneJob(
            job_id="mock-job-123",
            model_name=self.model_name,
            status="stub",
        )
