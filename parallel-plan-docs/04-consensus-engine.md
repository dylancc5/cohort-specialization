# Agent Task: Consensus Engine
**Wave 2 — Depends on: 01 (config + types). Run after Wave 1 completes.**
**This is the central research contribution. Build it fully and correctly.**

---

## Your Job

Implement the **hybrid debate-consensus engine** — the core research contribution of this pipeline. This module orchestrates structured multi-agent debate with alternating collaborative and adversarial phases, weighted voting, stability detection, and adaptive termination.

---

## Project Context

**What this project does:** 5 specialist LLM agents independently draft analyses of neuropsychological cases, then debate their positions over multiple rounds until they reach ≥80% weighted consensus. This is the architectural novelty that distinguishes the system from single-model baselines.

**The debate flow:**
```
Initial drafts (parallel)
  → Round 1: Collaborative phase → Adversarial phase → Controller nudge → Refined positions
  → Vote collection → Check: weighted agreement ≥ 80% AND stable?
    → Yes: output
    → No + rounds < 5: next round
    → No + rounds = 5: force terminate → human escalation
```

**Key concepts:**
- **Weighted voting:** Each agent has a `reliability_score` and `accuracy_score` that are updated after each evaluated case via EMA. Votes are weighted by these scores.
- **Stability detection:** If no agent changes their core position (measured by MD5 hash similarity) for `stability_window=2` consecutive rounds, the debate is considered stable even if consensus isn't reached.
- **Anti-groupthink:** The adversarial phase explicitly asks agents to challenge the emerging majority view, not just agree with it.

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

---

## Dependencies (these will exist when this runs)

```python
from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import (
    AgentDraft, AgentVote, ConsensusResult, DomainCase, HumanReviewPackage
)
```

---

## Files to Create

### 1. `src/mh_research/consensus/weight_tracker.py`

Per-agent reliability and accuracy tracking via EMA.

```python
class WeightTracker:
    """
    Tracks per-agent reliability and accuracy scores using exponential moving average.
    Used to weight agent votes in the consensus calculation.

    Initial scores: all agents start equal (1.0).
    Updates: after each evaluated case, call update() with delta values.
    Weight normalization: get_weights() always returns values summing to 1.0.
    """

    def __init__(self, agent_ids: list[str], decay: float = 0.95):
        """
        Args:
            agent_ids: list of agent name strings (e.g. ["gpt4", "claude", ...])
            decay: EMA decay factor (0–1). Higher = slower adaptation.
        """
        self._decay = decay
        self._reliability: dict[str, float] = {a: 1.0 for a in agent_ids}
        self._accuracy: dict[str, float] = {a: 1.0 for a in agent_ids}
        self._update_count: dict[str, int] = {a: 0 for a in agent_ids}

    def update(self, agent_id: str, accuracy_delta: float, reliability_delta: float = 0.0) -> None:
        """
        Update an agent's scores via EMA.
        accuracy_delta: -1 to +1 (positive = agent was correct)
        reliability_delta: -1 to +1 (positive = agent gave valid/coherent output)
        """
        if agent_id not in self._reliability:
            raise ValueError(f"Unknown agent: {agent_id}")
        self._accuracy[agent_id] = (
            self._decay * self._accuracy[agent_id] +
            (1 - self._decay) * max(0.1, self._accuracy[agent_id] + accuracy_delta)
        )
        self._reliability[agent_id] = (
            self._decay * self._reliability[agent_id] +
            (1 - self._decay) * max(0.1, self._reliability[agent_id] + reliability_delta)
        )
        self._update_count[agent_id] += 1

    def get_weights(self) -> dict[str, float]:
        """
        Return normalized weights for all agents (sum = 1.0).
        Combined weight = reliability * accuracy, then normalized.
        """
        raw = {
            a: self._reliability[a] * self._accuracy[a]
            for a in self._reliability
        }
        total = sum(raw.values())
        if total == 0:
            n = len(raw)
            return {a: 1.0 / n for a in raw}
        return {a: v / total for a, v in raw.items()}

    def get_agent_stats(self, agent_id: str) -> dict:
        """Return reliability, accuracy, update_count for an agent."""

    def reset(self) -> None:
        """Reset all scores to 1.0. Used between training runs."""

    def to_dict(self) -> dict:
        """Serialize state for checkpointing."""

    @classmethod
    def from_dict(cls, data: dict) -> "WeightTracker":
        """Restore from serialized state."""
```

### 2. `src/mh_research/consensus/vote_collector.py`

Collect and aggregate weighted votes from agents.

```python
class VoteCollector:
    """
    Prompt each agent to cast a structured vote on the current draft consensus.
    Aggregate votes using weights from WeightTracker.
    """

    def __init__(self, weight_tracker: WeightTracker):
        self._wt = weight_tracker

    async def collect_votes(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],  # {agent_id: BaseLLMClient}
    ) -> tuple[list[AgentVote], float]:
        """
        Ask each agent to vote on the current draft positions.
        Returns (votes, weighted_agreement_score).

        Voting prompt structure:
            - Show agent their own draft + all other agents' drafts
            - Ask: "What is your position on the consensus diagnosis?
                   Rate your confidence 0–1. Provide supporting and dissenting arguments."
        """

    def compute_agreement(self, votes: list[AgentVote]) -> float:
        """
        Compute weighted agreement score.
        Method: find the modal position (most common), sum weights of agents
        agreeing with it. Return that sum (0–1).
        """
        weights = self._wt.get_weights()
        # Group votes by position similarity (use 60% string overlap as "same position")
        # Sum weights for each position group
        # Return the largest group's total weight

    def _positions_agree(self, pos_a: str, pos_b: str, threshold: float = 0.60) -> bool:
        """Return True if two position strings share enough overlap to be considered agreement."""
        # Use simple word-overlap ratio (Jaccard similarity on word sets)
```

### 3. `src/mh_research/consensus/collaborative_phase.py`

Collaborative debate phase — agents build shared understanding.

```python
class CollaborativePhase:
    """
    Collaborative phase: each agent shares supporting evidence and
    acknowledges valid points from other agents' drafts.
    Goal: surface areas of agreement and shared evidence.
    Anti-groupthink safeguard: agents must cite specific evidence, not just agree.
    """

    COLLABORATIVE_PROMPT_TEMPLATE = """You are reviewing the diagnostic analyses from your colleagues.

Your current position: {own_draft}

Your colleagues' positions:
{other_drafts}

In this collaborative phase:
1. Identify 2-3 pieces of evidence from the case data that SUPPORT the emerging consensus
2. Acknowledge any valid points raised by colleagues that strengthen the diagnosis
3. Note any evidence you find particularly compelling
4. DO NOT simply agree — cite specific test scores and clinical findings

Provide a refined position incorporating this shared evidence. Be specific."""

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
    ) -> list[AgentDraft]:
        """
        Run collaborative phase. All agents respond in parallel.
        Returns updated AgentDraft list with new content and reasoning_trace.
        """
```

### 4. `src/mh_research/consensus/adversarial_phase.py`

Adversarial debate phase — agents challenge the emerging consensus.

```python
class AdversarialPhase:
    """
    Adversarial phase: each agent actively challenges the majority position.
    Goal: surface weaknesses, alternative diagnoses, and missed evidence.
    This is the anti-groupthink mechanism — prevents premature convergence.
    """

    ADVERSARIAL_PROMPT_TEMPLATE = """You are playing devil's advocate against the emerging consensus.

Emerging majority position: {majority_position}

Your task is to CHALLENGE this position:
1. What alternative diagnoses should be considered?
2. What evidence in the case data CONTRADICTS or complicates the majority view?
3. What confounding factors has the majority underweighted?
4. What additional information would be needed to confirm the majority diagnosis?

You are NOT required to change your position — just rigorously test the majority view.
Be specific: cite test scores, DSM-5 criteria, and clinical guidelines."""

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
    ) -> list[AgentDraft]:
        """
        Identify the majority position, then ask all agents to challenge it.
        Returns updated AgentDraft list.
        """

    def _identify_majority_position(self, drafts: list[AgentDraft]) -> str:
        """Return the modal position string from the current drafts."""
```

### 5. `src/mh_research/consensus/debate_round.py`

One complete debate round: collaborative → adversarial → controller nudge.

```python
class DebateRound:
    """
    One full debate round:
    1. Collaborative phase (agents share evidence)
    2. Adversarial phase (agents challenge majority)
    3. Controller nudge (if debate is stalled)
    4. Return refined draft positions
    """

    def __init__(
        self,
        collaborative: CollaborativePhase,
        adversarial: AdversarialPhase,
        controller_client: Any,  # BaseLLMClient used for nudge prompts
    ):
        ...

    async def run(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        round_number: int,
        previous_agreement: float = 0.0,
    ) -> tuple[list[AgentDraft], str]:
        """
        Run one complete debate round.
        Returns (updated_drafts, round_summary_text).

        Controller nudge: if agreement didn't improve from previous_agreement,
        the controller sends a targeted prompt identifying the key disagreement
        and asking agents to address it directly.
        """

    async def _controller_nudge(
        self,
        drafts: list[AgentDraft],
        case: DomainCase,
        previous_agreement: float,
    ) -> str:
        """
        Generate a nudge prompt identifying the core sticking point.
        Returns the nudge text (broadcasted to all agents as context).
        """
```

### 6. `src/mh_research/consensus/consensus_engine.py`

The main debate loop — the core of the entire system.

```python
class ConsensusEngine:
    """
    Orchestrates the full debate-consensus process.

    Loop:
    1. Receive initial drafts (from AgentCohort.parallel_draft)
    2. Run DebateRound (collaborative → adversarial → nudge)
    3. Collect votes and compute weighted agreement
    4. Check termination conditions:
       a. Agreement >= threshold AND stability check passes → output
       b. Round limit reached → force terminate → escalation
       c. Otherwise → next round
    5. Return ConsensusResult

    Stability detection:
    Track position_hash for each agent across rounds.
    If no agent changes hash for stability_window consecutive rounds,
    mark as stable regardless of agreement score.
    """

    def __init__(
        self,
        config: ConsensusConfig,
        weight_tracker: WeightTracker,
        debate_round: DebateRound,
        vote_collector: VoteCollector,
    ):
        self._config = config
        self._wt = weight_tracker
        self._debate_round = debate_round
        self._vote_collector = vote_collector

    async def run(
        self,
        initial_drafts: list[AgentDraft],
        case: DomainCase,
        agent_clients: dict[str, Any],
        audit_trail: Any | None = None,  # AuditTrail (optional, from quality module)
    ) -> ConsensusResult:
        """
        Full consensus loop. Returns ConsensusResult.
        Logs all events to audit_trail if provided.
        """
        drafts = initial_drafts
        round_history: list[dict] = []
        previous_agreement = 0.0
        stability_counter = 0

        for round_num in range(1, self._config.max_rounds + 1):
            # Log round start
            if audit_trail:
                audit_trail.log(AuditEvent(case_id=case.case_id, event_type="round_start",
                                            round_number=round_num, payload={}))

            # Run debate round
            drafts, round_summary = await self._debate_round.run(
                drafts, case, agent_clients, round_num, previous_agreement
            )

            # Collect votes
            votes, agreement_score = await self._vote_collector.collect_votes(
                drafts, case, agent_clients
            )

            # Check stability
            if self._check_stability(drafts, round_history):
                stability_counter += 1
            else:
                stability_counter = 0

            round_history.append({
                "round": round_num,
                "agreement": agreement_score,
                "drafts": [d.model_dump() for d in drafts],
                "votes": [v.model_dump() for v in votes],
                "summary": round_summary,
            })

            # Log round end
            if audit_trail:
                audit_trail.log(AuditEvent(
                    case_id=case.case_id, event_type="round_end",
                    round_number=round_num,
                    payload={"agreement": agreement_score, "stability_counter": stability_counter}
                ))

            # Termination check
            consensus_reached = (
                agreement_score >= self._config.threshold and
                stability_counter >= self._config.stability_window
            )

            if consensus_reached:
                best_draft = self._select_best_draft(drafts, votes)
                return ConsensusResult(
                    reached=True,
                    agreement_score=agreement_score,
                    rounds_taken=round_num,
                    final_draft=best_draft,
                    all_votes=votes,
                    requires_escalation=False,
                    stability_score=min(1.0, stability_counter / self._config.stability_window),
                )

            previous_agreement = agreement_score

        # Max rounds reached without consensus
        best_draft = self._select_best_draft(drafts, votes)
        return ConsensusResult(
            reached=False,
            agreement_score=previous_agreement,
            rounds_taken=self._config.max_rounds,
            final_draft=best_draft,
            all_votes=votes,
            requires_escalation=True,
            stability_score=min(1.0, stability_counter / self._config.stability_window),
        )

    def _check_stability(
        self,
        current_drafts: list[AgentDraft],
        history: list[dict],
    ) -> bool:
        """
        Return True if no agent meaningfully changed position since last round.
        Uses position_hash comparison.
        """
        if not history:
            return False
        last_hashes = {d["agent_id"]: d["position_hash"]
                       for d in history[-1]["drafts"]}
        current_hashes = {d.agent_id: d.position_hash for d in current_drafts}
        changes = sum(1 for a in last_hashes
                      if last_hashes[a] != current_hashes.get(a, ""))
        return changes == 0

    def _select_best_draft(
        self,
        drafts: list[AgentDraft],
        votes: list[AgentVote],
    ) -> AgentDraft:
        """Select the draft with the highest weighted vote support."""
        weights = self._wt.get_weights()
        # Find the draft whose position has the most weighted support
        # Return that draft as the final output
```

### 7. `src/mh_research/consensus/escalation.py`

Package cases for human review.

```python
class EscalationHandler:
    """
    Format human review packages for cases that couldn't reach consensus.
    """

    def package(
        self,
        case: DomainCase,
        consensus_result: ConsensusResult,
        round_history: list[dict],
        domain_escalation_guidance: str = "",
    ) -> HumanReviewPackage:
        """
        Build a HumanReviewPackage from the failed consensus.
        Summarizes: key disagreement points, per-agent final positions,
        recommended next steps.
        """
        disagreement_summary = self._summarize_disagreement(consensus_result.all_votes)
        per_agent_positions = {
            v.agent_id: v.position for v in consensus_result.all_votes
        }
        recommended_actions = self._generate_recommendations(case, consensus_result)
        return HumanReviewPackage(
            case_id=case.case_id,
            domain=case.domain,
            original_case=case,
            all_rounds=round_history,
            final_votes=consensus_result.all_votes,
            disagreement_summary=disagreement_summary,
            per_agent_final_positions=per_agent_positions,
            recommended_actions=recommended_actions,
            escalation_reason=f"No consensus after {consensus_result.rounds_taken} rounds "
                               f"(final agreement: {consensus_result.agreement_score:.1%})",
        )

    def _summarize_disagreement(self, votes: list[AgentVote]) -> str:
        """Identify and summarize the key point(s) of disagreement from vote data."""

    def _generate_recommendations(self, case: DomainCase, result: ConsensusResult) -> list[str]:
        """Generate 3-5 actionable recommendations for the human reviewer."""
```

---

## `src/mh_research/consensus/__init__.py`

Export: `ConsensusEngine`, `WeightTracker`, `VoteCollector`, `DebateRound`, `EscalationHandler`

---

## Implementation Rules

1. **All debate methods must be async** — they will be called with `await`.
2. **MockLLMClient compatibility:** All LLM calls in debate phases must work transparently with `MockLLMClient`. Don't assume streaming or any special API behavior.
3. **No hardcoded agent IDs** — use lists/dicts passed in, never reference "gpt4" directly.
4. **Audit trail is optional** — all `if audit_trail:` guards must work when `None` is passed.
5. **Stability uses position_hash, not semantic similarity** — exact MD5 comparison is correct; no NLP needed.
6. **Anti-groupthink is structural** — the adversarial prompt explicitly asks for challenge regardless of agent's actual view.

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.config.models import ConsensusConfig
from src.mh_research.config.types import AgentDraft, DomainCase
from src.mh_research.consensus import WeightTracker, VoteCollector, ConsensusEngine

# WeightTracker
wt = WeightTracker(['gpt4', 'claude', 'gemini', 'llama', 'mixtral'])
weights = wt.get_weights()
assert abs(sum(weights.values()) - 1.0) < 1e-6
assert all(v > 0 for v in weights.values())

# Update shifts weights
wt.update('gpt4', accuracy_delta=0.5)
new_weights = wt.get_weights()
assert abs(sum(new_weights.values()) - 1.0) < 1e-6

# ConsensusEngine with mock (need agent clients)
# Use inline mock client
class FakeLLM:
    def __init__(self, agent_id, round_responses):
        self.agent_id = agent_id
        self._responses = round_responses
        self._count = 0
    async def complete(self, messages, **kwargs):
        from src.mh_research.config.types import LLMResponse
        resp = self._responses[self._count % len(self._responses)]
        self._count += 1
        return LLMResponse(content=resp, model='mock', usage={}, latency_ms=0)

# Build initial drafts — all agree from the start (should reach consensus in round 1)
DIAGNOSIS = 'Mild Neurocognitive Disorder (DSM-5 331.83) following mild TBI. WMI=92 and PSI=88 indicate working memory and processing speed deficits. VCI=118 preserved. Depression confound noted.'

drafts = [
    AgentDraft(agent_id=name, agent_role='analytical_reasoner', round_number=0,
               content=DIAGNOSIS + f' [Agent: {name}]', confidence=0.85)
    for name in ['gpt4', 'claude', 'gemini', 'llama', 'mixtral']
]
case = DomainCase(case_id='TEST-001', domain='neuropsychology', raw_input='TBI case.')

# Build fake agent clients that return agreeing votes
vote_response = '{\"position\": \"Mild NCD following TBI\", \"confidence\": 0.88, \"supporting_arguments\": [\"WMI deficit\", \"PSI deficit\"], \"dissenting_arguments\": []}'
agent_clients = {name: FakeLLM(name, [DIAGNOSIS, vote_response]) for name in ['gpt4', 'claude', 'gemini', 'llama', 'mixtral']}

# Note: full ConsensusEngine test requires all subcomponents built.
# At minimum, verify WeightTracker and imports work.
print('WeightTracker:', weights)
print('Updated weights (gpt4 boosted):', new_weights)
print('ALL CHECKS PASSED')
"
```
