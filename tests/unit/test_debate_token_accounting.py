"""Debate-phase tokens must reach the consensus token counter.

ConsensusEngine previously accumulated vote-call tokens only, with a comment saying
debate tokens "remain untracked". Debate is the larger share -- agents x turns calls
per round against one vote call per agent -- so max_total_tokens under-enforced by
most of a run's actual spend, and every cost figure derived from it undercounted.
"""

import asyncio
import json
from pathlib import Path

from src.mh_research.config.loader import load_config
from src.mh_research.config.types import DomainCase
from src.mh_research.consensus.token_accounting import response_tokens


class _Resp:
    def __init__(self, usage):
        self.usage = usage


def test_response_tokens_sums_prompt_and_completion():
    assert response_tokens(_Resp({"prompt_tokens": 10, "completion_tokens": 5})) == 15


def test_response_tokens_tolerates_missing_usage():
    assert response_tokens(_Resp(None)) == 0
    assert response_tokens(_Resp({})) == 0


def test_consensus_counts_far_more_than_vote_calls_alone():
    """The counter must reflect debate spend, not just one vote call per agent."""
    cfg = load_config("configs/default.yaml").model_copy(update={"mock_mode": True})
    case = DomainCase(**json.loads(Path("data/cases/sample_case.json").read_text()))

    from src.mh_research.orchestration.pipeline_runner import PipelineRunner

    output = asyncio.run(PipelineRunner.from_config(cfg).run(case))
    consensus = output.consensus

    assert consensus.tokens_used > 0
    # One vote call per agent per round is the old ceiling. Debate adds
    # collaborative + adversarial turns on top, so the real count is far higher than
    # a per-vote-call estimate could reach.
    vote_calls = len(consensus.all_votes) * consensus.rounds_taken
    assert consensus.tokens_used > vote_calls * 100


def test_consensus_counter_agrees_with_independent_cost_tracker():
    """Cross-check the engine's own arithmetic against per-call recording."""
    from src.mh_research.evaluation.cost_tracker import CostTracker
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner

    cfg = load_config("configs/default.yaml").model_copy(update={"mock_mode": True})
    case = DomainCase(**json.loads(Path("data/cases/sample_case.json").read_text()))

    runner = PipelineRunner.from_config(cfg)
    tracker = CostTracker.from_yaml("configs/pricing.yaml")
    runner.registry.attach_cost_tracker(tracker)
    output = asyncio.run(runner.run(case))

    report = tracker.report()
    tracked = report.total_prompt_tokens + report.total_completion_tokens

    # The tracker also sees the initial parallel-draft calls, which happen before
    # consensus starts, so it is the larger of the two -- but only modestly so.
    assert tracked >= output.consensus.tokens_used
    assert output.consensus.tokens_used > tracked * 0.5
