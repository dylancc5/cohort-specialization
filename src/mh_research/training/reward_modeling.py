"""Extract preference pairs from consensus debate outcomes for DPO/RLHF training."""

from __future__ import annotations

from dataclasses import dataclass, field

import structlog

from src.mh_research.config.types import (
    AgentDraft,
    AgentVote,
    ConsensusResult,
    DomainCase,
)

logger = structlog.get_logger(__name__)


#: Sources where preference is established by the debate mechanism itself, not by
#: comparing two numbers. The consensus draft won the vote; a later round supersedes
#: an earlier one. Their scores are provenance, not the basis of the preference.
PREFERENCE_BY_CONSTRUCTION = frozenset({"consensus_vs_minority", "round_evolution"})

#: Shorter than this and the "position" is a truncation artefact, not a claim worth
#: training a preference on.
MIN_PAIR_TEXT_CHARS = 20


@dataclass
class PreferencePair:
    """A single preference pair for DPO/RLHF training."""
    case_id: str
    prompt: str
    chosen: str
    rejected: str
    chosen_score: float
    rejected_score: float
    source: str = ""
    agent_id: str = ""

    def is_usable(self) -> bool:
        """Whether this pair should be written to a DPO dataset.

        The pipeline previously applied a blanket ``chosen_score > rejected_score``
        filter to every source. For consensus_vs_minority that compares
        ``result.agreement_score`` (a cohort-level agreement measure) against
        ``vote.confidence`` (one agent's self-reported confidence) -- two different
        scales. Whenever cohort agreement fell below an individual's confidence, which
        is common, every pair was discarded and the DPO file came out empty.

        Preference is now checked per source: by construction where the debate already
        decided it, and by score margin only where the score margin is the criterion.
        """
        if not self.chosen.strip() or not self.rejected.strip():
            return False
        if self.chosen.strip() == self.rejected.strip():
            return False
        if len(self.chosen) < MIN_PAIR_TEXT_CHARS or len(self.rejected) < MIN_PAIR_TEXT_CHARS:
            return False
        if self.source in PREFERENCE_BY_CONSTRUCTION:
            return True
        return self.chosen_score > self.rejected_score


@dataclass
class PreferenceDataset:
    """Collection of preference pairs extracted from debate transcripts."""
    pairs: list[PreferencePair] = field(default_factory=list)
    domain: str = ""
    case_count: int = 0

    def to_dpo_format(self) -> list[dict[str, str]]:
        """Convert to trl DPOTrainer format: [{prompt, chosen, rejected}]."""
        return [
            {"prompt": p.prompt, "chosen": p.chosen, "rejected": p.rejected}
            for p in self.pairs
        ]

    def to_api_format(self) -> list[dict]:
        """Convert to OpenAI/Anthropic fine-tuning preference format."""
        return [
            {
                "input": [{"role": "user", "content": p.prompt}],
                "preferred_output": [{"role": "assistant", "content": p.chosen}],
                "non_preferred_output": [{"role": "assistant", "content": p.rejected}],
            }
            for p in self.pairs
        ]

    def filter_by_agent(self, agent_id: str) -> "PreferenceDataset":
        """Return only pairs relevant to a specific agent."""
        filtered = [p for p in self.pairs if p.agent_id == agent_id or p.agent_id == ""]
        return PreferenceDataset(pairs=filtered, domain=self.domain)


class RewardExtractor:
    """Extracts preference pairs from consensus debate results."""

    def extract_from_result(
        self,
        case: DomainCase,
        result: ConsensusResult,
        round_history: list[dict] | None = None,
    ) -> list[PreferencePair]:
        """Extract all preference pairs from a single consensus run."""
        pairs = []
        prompt = f"Domain: {case.domain}\nCase: {case.raw_input}"

        pairs.extend(self._consensus_vs_minority(prompt, case.case_id, result))
        pairs.extend(self._high_vs_low_confidence(prompt, case.case_id, result))

        if round_history:
            pairs.extend(self._round_evolution(prompt, case.case_id, round_history, result))

        logger.info("preference_pairs_extracted",
                    case_id=case.case_id, pair_count=len(pairs))
        return pairs

    def _consensus_vs_minority(self, prompt: str, case_id: str, result: ConsensusResult) -> list[PreferencePair]:
        pairs = []
        if not result.all_votes or not result.final_draft:
            return pairs

        chosen = result.final_draft.content
        # The winning draft's own confidence, so chosen_score and rejected_score are on
        # the same scale. This used to be result.agreement_score -- a cohort-level
        # measure being compared against an individual vote's confidence.
        chosen_score = result.final_draft.confidence

        for vote in result.all_votes:
            if self._texts_similar(chosen, vote.position, threshold=0.5):
                continue
            pairs.append(PreferencePair(
                case_id=case_id,
                prompt=prompt,
                chosen=chosen,
                rejected=vote.position,
                chosen_score=chosen_score,
                rejected_score=vote.confidence,
                source="consensus_vs_minority",
                agent_id=vote.agent_id,
            ))
        return pairs

    def _high_vs_low_confidence(self, prompt: str, case_id: str, result: ConsensusResult) -> list[PreferencePair]:
        pairs = []
        votes = result.all_votes
        if len(votes) < 2:
            return pairs

        sorted_votes = sorted(votes, key=lambda v: v.confidence, reverse=True)
        high = sorted_votes[0]
        low = sorted_votes[-1]

        if high.confidence - low.confidence >= 0.15:
            pairs.append(PreferencePair(
                case_id=case_id,
                prompt=prompt,
                chosen=high.position,
                rejected=low.position,
                chosen_score=high.confidence,
                rejected_score=low.confidence,
                source="high_conf_vs_low_conf",
            ))
        return pairs

    def _round_evolution(
        self, prompt: str, case_id: str, round_history: list[dict], result: ConsensusResult
    ) -> list[PreferencePair]:
        pairs = []
        if len(round_history) < 2:
            return pairs

        first_round = round_history[0].get("drafts", [])
        last_round = round_history[-1].get("drafts", [])

        for first_draft, last_draft in zip(first_round, last_round):
            first_content = first_draft.get("content", "") if isinstance(first_draft, dict) else first_draft.content
            last_content = last_draft.get("content", "") if isinstance(last_draft, dict) else last_draft.content
            agent_id = first_draft.get("agent_id", "") if isinstance(first_draft, dict) else first_draft.agent_id

            if first_content != last_content:
                pairs.append(PreferencePair(
                    case_id=case_id,
                    prompt=prompt,
                    chosen=last_content,
                    rejected=first_content,
                    chosen_score=result.agreement_score,
                    rejected_score=0.5,
                    source="round_evolution",
                    agent_id=agent_id,
                ))
        return pairs

    def build_dataset(
        self,
        cases: list[DomainCase],
        results: list[ConsensusResult],
        round_histories: list[list[dict]] | None = None,
        domain: str = "neuropsychology",
    ) -> PreferenceDataset:
        """Build a complete preference dataset from multiple consensus runs."""
        all_pairs: list[PreferencePair] = []
        histories = round_histories or [None] * len(cases)

        for case, result, history in zip(cases, results, histories):
            pairs = self.extract_from_result(case, result, history)
            all_pairs.extend(pairs)

        return PreferenceDataset(
            pairs=all_pairs,
            domain=domain,
            case_count=len(cases),
        )

    @staticmethod
    def _texts_similar(a: str, b: str, threshold: float = 0.5) -> bool:
        words_a = set(a.lower().split())
        words_b = set(b.lower().split())
        if not words_a or not words_b:
            return False
        intersection = words_a & words_b
        union = words_a | words_b
        return len(intersection) / len(union) >= threshold
