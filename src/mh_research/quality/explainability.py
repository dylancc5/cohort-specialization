"""Explainability artifacts for pipeline transparency and healthcare compliance."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from pydantic import BaseModel

from src.mh_research.config.types import AgentDraft, AgentVote, PipelineOutput


@dataclass
class ReasoningStep:
    step_number: int
    description: str
    evidence: list[str] = field(default_factory=list)
    conclusion: str = ""


@dataclass
class Citation:
    citation_type: str   # "test_score", "dsm5_code", "guideline", "literature"
    text: str            # raw citation text
    normalized: str      # standardized form
    agent_id: str


class ExplanationReport(BaseModel):
    case_id: str
    reasoning_steps: list[dict]          # serialized ReasoningStep dicts
    citations: list[dict]                # serialized Citation dicts
    per_agent_confidence: dict[str, float]
    overall_confidence: float
    key_evidence: list[str]              # top 5 pieces of supporting evidence
    key_uncertainties: list[str]         # top 3 unresolved points


# Regex patterns for citation extraction
_TEST_SCORE_RE = re.compile(
    r"\b([A-Z]{2,6})\s*=\s*(\d{1,3}(?:\s*\([^)]+\))?)",
    re.IGNORECASE,
)
_DSM5_RE = re.compile(
    r"DSM-5(?:-TR)?\s*([\d.]+)?",
    re.IGNORECASE,
)
_GUIDELINE_RE = re.compile(
    r"\b(?:APA|WHO|AAIDD|NASP|NIH)\s+guidelines?\b",
    re.IGNORECASE,
)
_SOURCE_RE = re.compile(
    r"\(Source:\s*([^)]+)\)",
    re.IGNORECASE,
)
_NUMBERED_STEP_RE = re.compile(
    r"^\s*(\d+)[.)]\s+(.+)$",
    re.MULTILINE,
)


class ExplainabilityModule:
    """
    Extracts structured explainability artifacts from pipeline outputs.
    Required for healthcare transparency requirements.
    """

    def extract_reasoning_trace(self, draft: AgentDraft) -> list[ReasoningStep]:
        """
        Parse draft.reasoning_trace (list of strings) into structured ReasoningStep objects.
        If reasoning_trace is empty, attempt to extract numbered steps from draft.content.
        """
        if draft.reasoning_trace:
            steps = []
            for i, raw in enumerate(draft.reasoning_trace, start=1):
                # Try to split off a numbered prefix if present
                m = re.match(r"^\s*\d+[.)]\s*(.+)$", raw)
                description = m.group(1).strip() if m else raw.strip()
                steps.append(ReasoningStep(
                    step_number=i,
                    description=description,
                    evidence=self._extract_evidence_from_text(description),
                    conclusion=description,
                ))
            return steps

        # Fall back: parse numbered lines from content
        steps = []
        for m in _NUMBERED_STEP_RE.finditer(draft.content):
            num = int(m.group(1))
            desc = m.group(2).strip()
            steps.append(ReasoningStep(
                step_number=num,
                description=desc,
                evidence=self._extract_evidence_from_text(desc),
                conclusion=desc,
            ))
        if not steps:
            # Last resort: treat entire content as a single step
            steps.append(ReasoningStep(
                step_number=1,
                description=draft.content[:200],
                evidence=[],
                conclusion="",
            ))
        return steps

    def extract_citations(
        self,
        draft: AgentDraft,
        known_test_names: list[str] | None = None,
    ) -> list[Citation]:
        """
        Extract test score references, DSM-5 codes, and literature references from draft.content.
        Uses regex patterns to find:
        - "WMI = 92" or "WMI=92 (30th percentile)"
        - "DSM-5 331.83" or "(DSM-5-TR)"
        - "APA guidelines" or "(Source: ...)"
        Returns list of Citation objects.
        """
        citations: list[Citation] = []
        content = draft.content

        # Test scores
        for m in _TEST_SCORE_RE.finditer(content):
            raw = m.group(0).strip()
            abbrev = m.group(1).upper()
            score_part = m.group(2).strip()
            normalized = f"{abbrev} = {score_part}"
            citations.append(Citation(
                citation_type="test_score",
                text=raw,
                normalized=normalized,
                agent_id=draft.agent_id,
            ))

        # DSM-5 codes
        for m in _DSM5_RE.finditer(content):
            raw = m.group(0).strip()
            code = m.group(1) or ""
            normalized = f"DSM-5 {code}".strip() if code else "DSM-5"
            citations.append(Citation(
                citation_type="dsm5_code",
                text=raw,
                normalized=normalized,
                agent_id=draft.agent_id,
            ))

        # Guidelines
        for m in _GUIDELINE_RE.finditer(content):
            raw = m.group(0).strip()
            citations.append(Citation(
                citation_type="guideline",
                text=raw,
                normalized=raw,
                agent_id=draft.agent_id,
            ))

        # Literature / source references
        for m in _SOURCE_RE.finditer(content):
            raw = m.group(0).strip()
            src = m.group(1).strip()
            citations.append(Citation(
                citation_type="literature",
                text=raw,
                normalized=src,
                agent_id=draft.agent_id,
            ))

        return citations

    def compute_claim_confidence(
        self,
        claim: str,
        supporting_votes: list[AgentVote],
        weight_tracker_weights: dict[str, float],
    ) -> float:
        """
        For a specific claim, compute confidence as weighted fraction of votes that support it.
        """
        if not supporting_votes:
            return 0.0

        total_weight = sum(
            weight_tracker_weights.get(v.agent_id, v.vote_weight)
            for v in supporting_votes
        )
        supporting_weight = sum(
            weight_tracker_weights.get(v.agent_id, v.vote_weight)
            for v in supporting_votes
            if claim.lower() in v.position.lower() or
               any(claim.lower() in arg.lower() for arg in v.supporting_arguments)
        )

        return supporting_weight / total_weight if total_weight > 0 else 0.0

    def build_explanation_report(
        self,
        output: PipelineOutput,
        agent_drafts: list[AgentDraft],
        votes: list[AgentVote],
        weights: dict[str, float],
    ) -> ExplanationReport:
        """
        Build a full structured explanation for a PipelineOutput.
        """
        all_steps: list[ReasoningStep] = []
        all_citations: list[Citation] = []
        per_agent_confidence: dict[str, float] = {}

        for draft in agent_drafts:
            steps = self.extract_reasoning_trace(draft)
            all_steps.extend(steps)
            citations = self.extract_citations(draft)
            all_citations.extend(citations)
            per_agent_confidence[draft.agent_id] = draft.confidence

        # Key evidence: top citations as evidence strings
        key_evidence = [c.normalized for c in all_citations[:5]]

        # Key uncertainties: agents with low confidence
        low_conf = sorted(
            [(aid, conf) for aid, conf in per_agent_confidence.items() if conf < 0.7],
            key=lambda x: x[1],
        )
        key_uncertainties = [
            f"Agent {aid} reported low confidence ({conf:.2f})"
            for aid, conf in low_conf[:3]
        ]

        return ExplanationReport(
            case_id=output.case_id,
            reasoning_steps=[
                {
                    "step_number": s.step_number,
                    "description": s.description,
                    "evidence": s.evidence,
                    "conclusion": s.conclusion,
                }
                for s in all_steps
            ],
            citations=[
                {
                    "citation_type": c.citation_type,
                    "text": c.text,
                    "normalized": c.normalized,
                    "agent_id": c.agent_id,
                }
                for c in all_citations
            ],
            per_agent_confidence=per_agent_confidence,
            overall_confidence=output.confidence,
            key_evidence=key_evidence,
            key_uncertainties=key_uncertainties,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _extract_evidence_from_text(self, text: str) -> list[str]:
        """Pull score/code references out of a short text snippet."""
        evidence = []
        for m in _TEST_SCORE_RE.finditer(text):
            evidence.append(m.group(0).strip())
        for m in _DSM5_RE.finditer(text):
            evidence.append(m.group(0).strip())
        return evidence
