"""Regression tests for DPO preference pair extraction.

Every synthetic_dpo_*.jsonl the project had ever produced was 0 bytes, while the
same-timestamp synthetic_cot_*.jsonl was populated -- generation succeeded and the
DPO half still yielded nothing.
"""

from src.mh_research.config.types import AgentDraft, AgentVote, ConsensusResult, DomainCase
from src.mh_research.training.reward_modeling import PreferencePair, RewardExtractor


def _draft(agent_id: str, content: str, confidence: float = 0.6) -> AgentDraft:
    return AgentDraft(
        agent_id=agent_id, agent_role="analytical_reasoner", round_number=1,
        content=content, confidence=confidence,
    )


def _vote(agent_id: str, position: str, confidence: float) -> AgentVote:
    return AgentVote(agent_id=agent_id, vote_weight=1.0, position=position, confidence=confidence)


def _result(agreement: float = 0.2) -> ConsensusResult:
    """Mirrors the real failing shape: low cohort agreement, higher individual confidence."""
    return ConsensusResult(
        reached=True,
        agreement_score=agreement,
        rounds_taken=2,
        final_draft=_draft("gpt4", "Consensus: mild NCD due to TBI, DSM-5 331.83.", confidence=0.6),
        all_votes=[
            _vote("claude", "Dissent: symptoms better explained by depression.", 0.5),
            _vote("gemini", "Dissent: insufficient evidence for any NCD diagnosis.", 0.5),
        ],
    )


def test_consensus_pairs_survive_when_agreement_below_individual_confidence():
    """The exact condition that emptied every DPO file.

    chosen_score was result.agreement_score (cohort-level) and rejected_score was
    vote.confidence (individual). A blanket chosen_score > rejected_score filter then
    discarded every pair whenever agreement < confidence, which is common.
    """
    case = DomainCase(case_id="c1", domain="neuropsychology", raw_input="Case text")
    pairs = RewardExtractor().extract_from_result(case, _result(agreement=0.2))

    consensus_pairs = [p for p in pairs if p.source == "consensus_vs_minority"]
    assert consensus_pairs, "consensus_vs_minority produced no pairs at all"
    assert [p for p in consensus_pairs if p.is_usable()], (
        "consensus pairs were extracted but all filtered out -- the empty-DPO bug"
    )


def test_consensus_scores_are_on_the_same_scale():
    """chosen_score must be a confidence, comparable with the rejected vote's."""
    case = DomainCase(case_id="c1", domain="neuropsychology", raw_input="Case text")
    result = _result(agreement=0.2)
    pairs = RewardExtractor().extract_from_result(case, result)
    consensus_pairs = [p for p in pairs if p.source == "consensus_vs_minority"]

    assert all(p.chosen_score == result.final_draft.confidence for p in consensus_pairs)
    assert all(p.chosen_score != result.agreement_score for p in consensus_pairs)


def test_round_evolution_fires_when_history_is_supplied():
    """_round_evolution was permanently disabled: the engine built round_history,
    discarded it, and the extractor gated the source behind `if round_history`."""
    case = DomainCase(case_id="c1", domain="neuropsychology", raw_input="Case text")
    history = [
        {"round": 1, "drafts": [_draft("gpt4", "Early draft, largely unsupported claims.").model_dump()]},
        {"round": 2, "drafts": [_draft("gpt4", "Revised draft citing WMI=92 and PSI=88.").model_dump()]},
    ]
    pairs = RewardExtractor().extract_from_result(case, _result(), round_history=history)
    assert any(p.source == "round_evolution" for p in pairs)


def test_degenerate_pairs_are_still_rejected():
    """Dropping the score filter must not let junk through."""
    identical = PreferencePair(
        case_id="c", prompt="p", chosen="Same text here for both sides.",
        rejected="Same text here for both sides.", chosen_score=0.9, rejected_score=0.1,
        source="consensus_vs_minority",
    )
    empty = PreferencePair(
        case_id="c", prompt="p", chosen="A sufficiently long chosen text.", rejected="   ",
        chosen_score=0.9, rejected_score=0.1, source="consensus_vs_minority",
    )
    too_short = PreferencePair(
        case_id="c", prompt="p", chosen="short", rejected="also short",
        chosen_score=0.9, rejected_score=0.1, source="consensus_vs_minority",
    )
    assert not identical.is_usable()
    assert not empty.is_usable()
    assert not too_short.is_usable()


def test_score_based_source_still_requires_a_margin():
    """high_conf_vs_low_conf is not preference-by-construction, so scores still rule."""
    inverted = PreferencePair(
        case_id="c", prompt="p", chosen="The lower confidence position text.",
        rejected="The higher confidence position text.",
        chosen_score=0.4, rejected_score=0.8, source="high_conf_vs_low_conf",
    )
    assert not inverted.is_usable()
