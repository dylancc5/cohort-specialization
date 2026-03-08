"""Tests for preference pair extraction from consensus results."""
import pytest
from src.mh_research.config.types import AgentDraft, AgentVote, ConsensusResult, DomainCase
from src.mh_research.training.reward_modeling import RewardExtractor, PreferenceDataset, PreferencePair


@pytest.fixture
def sample_case():
    return DomainCase(case_id="T1", domain="neuropsychology", raw_input="Test " * 50)


@pytest.fixture
def sample_result():
    return ConsensusResult(
        reached=True,
        agreement_score=0.85,
        rounds_taken=3,
        final_draft=AgentDraft(
            agent_id="a1", agent_role="test", round_number=3,
            content="Mild NCD secondary to TBI with WMI and PSI deficits"
        ),
        all_votes=[
            AgentVote(agent_id="a1", vote_weight=0.3,
                      position="Mild NCD secondary to TBI", confidence=0.9),
            AgentVote(agent_id="a2", vote_weight=0.2,
                      position="Major NCD unlikely given preserved FSIQ", confidence=0.4),
        ],
    )


def test_consensus_vs_minority(sample_case, sample_result):
    extractor = RewardExtractor()
    pairs = extractor.extract_from_result(sample_case, sample_result)
    assert len(pairs) >= 1
    assert any(p.source == "consensus_vs_minority" for p in pairs)


def test_high_vs_low_confidence(sample_case, sample_result):
    extractor = RewardExtractor()
    pairs = extractor._high_vs_low_confidence(
        "test prompt", sample_case.case_id, sample_result
    )
    assert len(pairs) == 1
    assert pairs[0].source == "high_conf_vs_low_conf"
    assert pairs[0].chosen_score > pairs[0].rejected_score


def test_preference_dataset_dpo_format():
    dataset = PreferenceDataset(pairs=[
        PreferencePair(case_id="T1", prompt="p", chosen="c", rejected="r",
                       chosen_score=0.9, rejected_score=0.3, source="test"),
    ])
    dpo_format = dataset.to_dpo_format()
    assert len(dpo_format) == 1
    assert "prompt" in dpo_format[0] and "chosen" in dpo_format[0] and "rejected" in dpo_format[0]


def test_preference_dataset_api_format():
    dataset = PreferenceDataset(pairs=[
        PreferencePair(case_id="T1", prompt="p", chosen="c", rejected="r",
                       chosen_score=0.9, rejected_score=0.3, source="test"),
    ])
    api_format = dataset.to_api_format()
    assert len(api_format) == 1
    assert "input" in api_format[0] and "preferred_output" in api_format[0]


def test_filter_by_agent():
    dataset = PreferenceDataset(pairs=[
        PreferencePair(case_id="T1", prompt="p", chosen="c", rejected="r",
                       chosen_score=0.9, rejected_score=0.3, agent_id="a1"),
        PreferencePair(case_id="T1", prompt="p", chosen="c", rejected="r",
                       chosen_score=0.9, rejected_score=0.3, agent_id="a2"),
    ])
    filtered = dataset.filter_by_agent("a1")
    assert len(filtered.pairs) == 1


def test_build_dataset(sample_case, sample_result):
    extractor = RewardExtractor()
    dataset = extractor.build_dataset([sample_case], [sample_result])
    assert isinstance(dataset, PreferenceDataset)
    assert dataset.case_count == 1
