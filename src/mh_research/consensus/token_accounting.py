"""Token accounting shared by the debate phases.

ConsensusEngine accumulated only vote-call tokens, so the max_total_tokens budget
check -- and every figure derived from it -- undercounted by the majority of a run's
actual spend: the collaborative and adversarial phases issue agents x turns calls per
round, against one vote call per agent.
"""

from __future__ import annotations


def response_tokens(response) -> int:
    """Total tokens for one LLM response, tolerant of a missing usage payload."""
    usage = getattr(response, "usage", None) or {}
    return usage.get("prompt_tokens", 0) + usage.get("completion_tokens", 0)
