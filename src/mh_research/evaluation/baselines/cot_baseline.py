"""Baseline 4: Single-model CoT with self-consistency."""

from __future__ import annotations

import asyncio
import re
import time
from collections import Counter

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ChatMessage,
    ConsensusResult,
    DomainCase,
    PipelineOutput,
)
from src.mh_research.models import BaseLLMClient

from src.mh_research.evaluation.baselines.rag_only import _parse_report_sections


class ChainOfThoughtBaseline:
    """Baseline 4: Single-model CoT with self-consistency.

    Runs GPT-4 with explicit chain-of-thought prompt 3 times, then majority votes.
    """

    name = "chain_of_thought"

    COT_SYSTEM = (
        "You are an expert neuropsychologist. Think step-by-step before reaching your conclusion.\n\n"
        "Before providing your final report, work through the following steps:\n"
        "Step 1: List all cognitive domains and their test scores\n"
        "Step 2: Classify each score (Average/Low Average/Borderline/etc.)\n"
        "Step 3: Identify the pattern of deficits\n"
        "Step 4: Consider confounding factors\n"
        "Step 5: Apply DSM-5 criteria\n"
        "Step 6: Formulate diagnosis and recommendations\n\n"
        "Then provide your complete 11-section report."
    )

    def __init__(self, config: PipelineConfig, llm_client: BaseLLMClient, n_samples: int = 3):
        self._config = config
        self._llm = llm_client
        self._n_samples = n_samples

    async def run_case(self, case: DomainCase) -> PipelineOutput:
        """Run n_samples CoT completions, then majority vote on diagnosis.

        Use the highest-confidence sample as the final report.
        """
        start = time.monotonic()

        completions = await asyncio.gather(
            *[self._single_cot_completion(case) for _ in range(self._n_samples)]
        )

        majority_diagnosis = self._majority_vote_diagnosis(list(completions))

        # Use the completion whose extracted diagnosis best matches the majority
        best_completion = completions[0]
        for comp in completions:
            extracted = _extract_diagnosis(comp)
            if extracted and extracted.lower() in majority_diagnosis.lower():
                best_completion = comp
                break

        elapsed_ms = (time.monotonic() - start) * 1000.0

        # Extract step-by-step reasoning trace from the best completion
        reasoning_steps = _extract_cot_steps(best_completion)

        draft = AgentDraft(
            agent_id=self._llm.model_name,
            agent_role="chain_of_thought_baseline",
            round_number=1,
            content=best_completion,
            reasoning_trace=reasoning_steps,
            confidence=0.78,
        )

        # Build votes from all completions for stability score
        votes = []
        for i, comp in enumerate(completions):
            diag = _extract_diagnosis(comp)
            votes.append(
                AgentVote(
                    agent_id=f"{self._llm.model_name}_sample_{i}",
                    vote_weight=1.0 / self._n_samples,
                    position=diag or comp[:100],
                    confidence=0.78,
                    supporting_arguments=["CoT reasoning"],
                    dissenting_arguments=[],
                )
            )

        # Stability = fraction of samples that agree with majority
        majority_lower = majority_diagnosis.lower()
        agreeing = sum(
            1 for v in votes
            if majority_lower[:30] in v.position.lower()
        )
        stability = agreeing / len(votes) if votes else 0.0

        consensus = ConsensusResult(
            reached=True,
            agreement_score=stability,
            rounds_taken=1,
            stability_score=stability,
            final_draft=draft,
            all_votes=votes,
            requires_escalation=False,
        )

        report = _parse_report_sections(best_completion)
        if majority_diagnosis:
            report["primary_diagnosis"] = majority_diagnosis

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report,
            consensus=consensus,
            confidence=0.78,
            processing_time_ms=elapsed_ms,
        )

    async def _single_cot_completion(self, case: DomainCase) -> str:
        """One CoT completion."""
        messages = [
            ChatMessage(role="system", content=self.COT_SYSTEM),
            ChatMessage(
                role="user",
                content="Please analyze the following case:\n\n" + case.raw_input,
            ),
        ]
        response = await self._llm.complete(messages, temperature=0.7)
        return response.content

    def _majority_vote_diagnosis(self, completions: list[str]) -> str:
        """Extract and majority-vote on the diagnostic impression from n completions."""
        diagnoses = [_extract_diagnosis(c) for c in completions]
        diagnoses = [d for d in diagnoses if d]
        if not diagnoses:
            return ""
        # Normalize by lowercasing and count
        counter: Counter = Counter(d.lower() for d in diagnoses)
        most_common = counter.most_common(1)
        if most_common:
            winner_lower = most_common[0][0]
            # Return the original-case version
            for d in diagnoses:
                if d.lower() == winner_lower:
                    return d
        return diagnoses[0]


def _extract_diagnosis(text: str) -> str:
    """Extract the primary diagnosis from a CoT completion."""
    # Look for DSM-5 code patterns
    code_match = re.search(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", text)
    if code_match:
        # Return the surrounding context (up to 80 chars)
        start = max(0, code_match.start() - 20)
        end = min(len(text), code_match.end() + 60)
        return text[start:end].strip()

    # Look for diagnostic impressions section
    lines = text.split("\n")
    capture = False
    for line in lines:
        lower = line.lower()
        if "diagnostic impression" in lower or "diagnosis" in lower:
            capture = True
            continue
        if capture and line.strip():
            return line.strip()[:200]

    return ""


def _extract_cot_steps(text: str) -> list[str]:
    """Extract Step N: ... lines from a CoT completion."""
    steps = re.findall(r"Step\s+\d+[:\.]?\s*[^\n]+", text)
    if steps:
        return [s.strip() for s in steps]
    # Fallback: first 6 non-empty lines
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines[:6]
