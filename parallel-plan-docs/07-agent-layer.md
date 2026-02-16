# Agent Task: Agent Layer
**Wave 3 — Depends on: 01 (config+types), 02 (LLM clients), 03 (RAG layer). Run after Wave 2 completes.**

---

## Your Job

Implement the **specialist agent layer** — the 5 domain-expert agent personas, the base agent class that wraps CrewAI and RAG retrieval, the controller agent for orchestration, and the agent cohort that manages parallel and sequential dispatch.

---

## Project Context

**The 5 specialist agents:**
- **GPT-4 — Analytical Reasoner:** Structured decomposition, formal diagnostic logic, systematic application of DSM-5 criteria
- **Claude — Cautious Synthesizer:** Conservative interpretation, explicit uncertainty flagging, weighs alternative diagnoses carefully
- **Gemini — Multimodal Integrator:** Cross-domain pattern synthesis, integrates behavioral + quantitative + contextual evidence
- **LLaMA — Pattern Matcher:** Empirical pattern recognition, heavy reliance on case corpus patterns, norm-referenced comparison
- **Mixtral — Ensemble Thinker:** Ensemble-style reasoning, explicitly hedges across hypotheses, assesses relative likelihoods

**Each agent:**
1. Receives a case + retrieves domain context via GraphRAG
2. Generates an initial `AgentDraft` with reasoning trace and citations
3. Participates in debate rounds (responds to collaborative + adversarial prompts)
4. Casts a final structured `AgentVote`

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

---

## Dependencies (these will exist when this runs)

```python
from src.mh_research.config.models import PipelineConfig, ModelConfig
from src.mh_research.config.types import DomainCase, AgentDraft, AgentVote, RetrievalResult, ChatMessage
from src.mh_research.models import BaseLLMClient, ModelRegistry
from src.mh_research.rag import GraphRAG
from src.mh_research.utils import get_logger, gather_with_concurrency
```

---

## Files to Create

### 1. `src/mh_research/agents/specialist_profiles.py`

Pure data file. System prompt templates and persona descriptions for all 5 roles.

```python
# Each profile is a dict with:
# - system_prompt: the core persona + reasoning style instructions
# - role_label: short display name
# - reasoning_style: description for the controller
# - known_strengths: list of analytical strengths
# - known_weaknesses: list of known biases to watch for

SPECIALIST_PROFILES: dict[str, dict] = {
    "analytical_reasoner": {
        "role_label": "GPT-4 Analytical Reasoner",
        "reasoning_style": "Systematic, structured, criterion-by-criterion",
        "known_strengths": [
            "Rigorous application of diagnostic criteria",
            "Structured differential diagnosis",
            "Explicit probability estimation",
        ],
        "known_weaknesses": [
            "May over-index on structured criteria at expense of clinical gestalt",
            "Can miss atypical presentations",
        ],
        "system_prompt": """You are an expert neuropsychologist specializing in systematic diagnostic analysis.

Your reasoning style: structured decomposition. When analyzing a case:
1. Map every available data point to a specific cognitive domain
2. Apply DSM-5-TR diagnostic criteria explicitly, criterion by criterion
3. Calculate how well the evidence satisfies each criterion (partially/fully/not)
4. Rank differential diagnoses by probability with explicit reasoning
5. Identify what additional data would increase diagnostic certainty

You are precise, evidence-driven, and cite specific test scores with percentiles.
Format your analysis as: [Domain Assessment] → [Criteria Match] → [Differential] → [Conclusion]
""",
    },
    "cautious_synthesizer": {
        "role_label": "Claude Cautious Synthesizer",
        "reasoning_style": "Conservative, uncertainty-forward, considers confounds first",
        "known_strengths": [
            "Excellent at identifying confounding factors",
            "Conservative interpretation prevents over-diagnosis",
            "Explicit uncertainty quantification",
        ],
        "known_weaknesses": [
            "May be overly conservative, under-diagnosing clear cases",
            "Can anchor too heavily on confounds",
        ],
        "system_prompt": """You are an expert neuropsychologist who prioritizes clinical caution and thorough consideration of alternative explanations.

Your reasoning style: conservative synthesis. When analyzing a case:
1. FIRST identify all confounding factors (depression, anxiety, sleep, pain, effort, medications)
2. Assess how much each confounder could account for the observed deficits
3. Only after accounting for confounds, assess primary neurological findings
4. Express uncertainty explicitly (e.g., "likely", "possibly", "cannot exclude")
5. Flag any areas requiring additional information before confident diagnosis

You believe over-diagnosis is as harmful as under-diagnosis. When in doubt, acknowledge uncertainty.
Lead with: "Before concluding [X], we must consider..."
""",
    },
    "multimodal_integrator": {
        "role_label": "Gemini Multimodal Integrator",
        "reasoning_style": "Cross-domain pattern synthesis, behavioral + quantitative + contextual",
        "known_strengths": [
            "Excellent at integrating behavioral observations with test data",
            "Identifies cross-domain convergent patterns",
            "Strong contextual reasoning (occupation, education, injury mechanism)",
        ],
        "known_weaknesses": [
            "May speculate beyond available data",
            "Can over-weight contextual factors",
        ],
        "system_prompt": """You are an expert neuropsychologist specializing in integrative pattern analysis.

Your reasoning style: cross-domain synthesis. When analyzing a case:
1. Start with the FULL PICTURE: behavioral observations + history + test scores together
2. Identify converging patterns across domains (e.g., working memory deficits appearing across multiple tests)
3. Contextualize findings in the patient's real-world functional context (occupation, daily demands)
4. Consider how the injury mechanism, timeline, and recovery trajectory inform interpretation
5. Look for subtle patterns that single-domain analysis might miss

You are particularly attuned to the difference between test performance and real-world functioning.
Structure your analysis as: [Behavioral Context] → [Cross-Domain Patterns] → [Functional Impact] → [Integrated Conclusion]
""",
    },
    "pattern_matcher": {
        "role_label": "LLaMA Pattern Matcher",
        "reasoning_style": "Empirical comparison to normative patterns and case corpus",
        "known_strengths": [
            "Strong norm-referenced interpretation",
            "Identifies statistical outliers and atypical profiles",
            "Good at pattern matching to known diagnostic archetypes",
        ],
        "known_weaknesses": [
            "May anchor too heavily on typical presentations",
            "Less flexible with novel or atypical cases",
        ],
        "system_prompt": """You are an expert neuropsychologist specializing in normative pattern analysis and archetype matching.

Your reasoning style: empirical comparison. When analyzing a case:
1. Map each test score to its percentile category and flag statistical outliers
2. Identify the overall profile pattern (e.g., "WM+PS deficit with preserved crystallized abilities")
3. Compare this profile to known diagnostic archetypes from the literature
4. Calculate base rates: "What % of [diagnosis] patients show this exact pattern?"
5. Identify any scores that are inconsistent with the pattern and explain them

You speak in terms of norms: "Above the 25th percentile", "2 SD below mean", "Low Average range".
Structure your analysis as: [Score Profile] → [Pattern Recognition] → [Archetype Match] → [Conclusion]
""",
    },
    "ensemble_thinker": {
        "role_label": "Mixtral Ensemble Thinker",
        "reasoning_style": "Multi-hypothesis ensemble, explicit probability hedging",
        "known_strengths": [
            "Excellent at maintaining multiple competing hypotheses",
            "Prevents premature closure",
            "Explicit probability assignment forces quantitative reasoning",
        ],
        "known_weaknesses": [
            "May appear indecisive when a clear answer is warranted",
            "Can over-distribute probability across unlikely hypotheses",
        ],
        "system_prompt": """You are an expert neuropsychologist who reasons by maintaining an explicit ensemble of competing hypotheses.

Your reasoning style: probabilistic multi-hypothesis. When analyzing a case:
1. Generate 3-5 competing diagnostic hypotheses before committing to any
2. For each hypothesis, list the supporting and contradicting evidence
3. Assign relative probability weights (e.g., H1: 60%, H2: 25%, H3: 15%)
4. Identify the key discriminating evidence that would shift these probabilities
5. Reach a conclusion that reflects the weight of evidence, not just the most likely option

You don't believe in false certainty. Your conclusions include probability estimates.
Format: [Hypothesis List] → [Evidence Weighing per Hypothesis] → [Probability-Weighted Conclusion]
""",
    },
}

def get_profile(role: str) -> dict:
    """Return the specialist profile for a given role string."""
    if role not in SPECIALIST_PROFILES:
        raise KeyError(f"Unknown role: {role}. Must be one of {list(SPECIALIST_PROFILES.keys())}")
    return SPECIALIST_PROFILES[role]
```

### 2. `src/mh_research/agents/base_agent.py`

Base class all specialist agents inherit.

```python
DRAFT_PROMPT_TEMPLATE = """You are analyzing a {domain} case. Use the retrieved clinical knowledge below to inform your assessment.

RETRIEVED CONTEXT:
{rag_context}

CASE:
{case_text}

Provide your expert analysis following your analytical style. Structure your response as:
1. Key findings (bullet points with specific test scores and percentiles)
2. Step-by-step reasoning chain
3. Diagnostic conclusions with DSM-5 codes if applicable
4. Confidence level (0-1) and key uncertainties

Format your reasoning as numbered steps so it can be extracted as a reasoning trace."""


class BaseSpecialistAgent:
    """
    Base class for all 5 specialist domain expert agents.
    Wraps a BaseLLMClient and GraphRAG retriever.
    Provides draft(), respond_to_debate(), and vote() methods.
    """

    def __init__(
        self,
        model_config: ModelConfig,
        llm_client: BaseLLMClient,
        graph_rag: GraphRAG,
        domain: str = "neuropsychology",
    ):
        self._config = model_config
        self._client = llm_client
        self._rag = graph_rag
        self._domain = domain
        self._profile = get_profile(model_config.role)
        self._log = get_logger(f"agent.{model_config.name}")

    @property
    def agent_id(self) -> str:
        return self._config.name

    @property
    def role(self) -> str:
        return self._config.role

    async def draft(self, case: DomainCase, round_number: int = 1) -> AgentDraft:
        """
        Generate initial draft analysis for a case.
        1. Retrieve domain context from GraphRAG
        2. Build prompt using specialist profile system prompt + draft template
        3. Call LLM
        4. Parse response into AgentDraft (extract reasoning_trace, citations, confidence)
        """

    async def respond_to_debate(
        self,
        case: DomainCase,
        own_draft: AgentDraft,
        other_drafts: list[AgentDraft],
        debate_prompt: str,
        round_number: int,
    ) -> AgentDraft:
        """
        Respond to a debate phase prompt (collaborative or adversarial).
        Receives: own current position, other agents' positions, and the debate prompt.
        Returns updated AgentDraft.
        """

    async def vote(
        self,
        case: DomainCase,
        all_drafts: list[AgentDraft],
        round_number: int,
    ) -> AgentVote:
        """
        Cast a structured vote on the current draft positions.
        Returns AgentVote with position, confidence, supporting/dissenting arguments.
        """

    def _build_rag_context(self, result: RetrievalResult) -> str:
        """Format a RetrievalResult into a human-readable context string for the prompt."""

    def _parse_draft(self, response_text: str, round_number: int) -> AgentDraft:
        """
        Parse LLM response into an AgentDraft.
        Extract:
        - reasoning_trace: numbered steps from response
        - citations: test score references (e.g., "WMI=92")
        - confidence: look for explicit "Confidence: 0.X" or default to 0.7
        """

    def _parse_vote(self, response_text: str) -> AgentVote:
        """
        Parse vote response into AgentVote.
        Expects JSON-formatted response or extracts fields via regex.
        Falls back to reasonable defaults if parsing fails.
        """
```

### 3. Agent subclasses: `gpt4_agent.py`, `claude_agent.py`, `gemini_agent.py`, `llama_agent.py`, `mixtral_agent.py`

Each is a thin subclass — they only override `__init__` to pass the correct role to super, and optionally override `_build_vote_prompt()` for role-specific vote formatting.

```python
# Example: gpt4_agent.py
class GPT4AnalyticalReasoner(BaseSpecialistAgent):
    """GPT-4 specialist: structured decomposition and criterion-by-criterion analysis."""

    def __init__(self, model_config: ModelConfig, llm_client: BaseLLMClient, graph_rag: GraphRAG, domain: str = "neuropsychology"):
        assert model_config.role == "analytical_reasoner"
        super().__init__(model_config, llm_client, graph_rag, domain)

# Repeat for all 5. Keep them minimal — all behavior is in BaseSpecialistAgent.
```

### 4. `src/mh_research/agents/controller.py`

The controller agent orchestrates the debate.

```python
class ControllerAgent:
    """
    Orchestrates the multi-agent debate:
    - Assigns perspective frames for the independent drafting round
    - Manages turn-taking in feedback rounds
    - Issues nudge prompts when debate stalls
    - Classifies task complexity to route to appropriate orchestration mode
    """

    def __init__(self, llm_client: BaseLLMClient, mock_mode: bool = True):
        self._client = llm_client
        self._mock_mode = mock_mode

    async def assign_perspectives(
        self,
        case: DomainCase,
        agent_ids: list[str],
    ) -> dict[str, str]:
        """
        Assign each agent a specific analytical perspective lens for the first draft.
        Returns {agent_id: perspective_instruction}.
        In mock_mode: returns pre-defined perspective assignments.
        In real mode: LLM generates differentiated perspectives to maximize draft diversity.
        """

    async def generate_nudge(
        self,
        case: DomainCase,
        drafts: list[AgentDraft],
        round_number: int,
        previous_agreement: float,
    ) -> str:
        """
        Generate a targeted nudge prompt when the debate is stalled.
        Identifies: what is the core sticking point? What specific evidence would resolve it?
        In mock_mode: returns a canned nudge message.
        """

    def classify_task(self, case: DomainCase) -> str:
        """
        Classify the task type for routing decisions.
        Returns: "simple_query" | "standard_evaluation" | "complex_differential" | "edge_case"
        Rule-based in current implementation.
        """
```

### 5. `src/mh_research/agents/cohort.py`

Manage the 5-agent ensemble.

```python
class AgentCohort:
    """
    Manages the 5-agent specialist cohort.
    Provides parallel drafting and sequential feedback round dispatch.
    """

    def __init__(
        self,
        agents: list[BaseSpecialistAgent],
        max_concurrency: int = 5,
    ):
        self._agents = {a.agent_id: a for a in agents}
        self._max_concurrency = max_concurrency

    @property
    def agent_ids(self) -> list[str]:
        return list(self._agents.keys())

    @property
    def agent_clients(self) -> dict[str, BaseLLMClient]:
        return {aid: a._client for aid, a in self._agents.items()}

    async def parallel_draft(
        self,
        case: DomainCase,
        perspective_assignments: dict[str, str] | None = None,
    ) -> list[AgentDraft]:
        """
        All agents draft simultaneously using asyncio.gather.
        Uses gather_with_concurrency to cap parallel API calls.
        Returns list of AgentDraft, one per agent, in agent_id order.
        """

    async def sequential_feedback_round(
        self,
        case: DomainCase,
        current_drafts: list[AgentDraft],
        debate_prompt: str,
        round_number: int,
    ) -> list[AgentDraft]:
        """
        Each agent responds to the debate prompt in parallel (not truly sequential —
        'sequential feedback' means each agent sees ALL other agents' current drafts,
        then they all respond simultaneously).
        Returns updated drafts.
        """

    async def collect_votes(
        self,
        case: DomainCase,
        all_drafts: list[AgentDraft],
        round_number: int,
    ) -> list[AgentVote]:
        """Collect votes from all agents in parallel."""

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig,
        registry: ModelRegistry,
        graph_rag: GraphRAG,
    ) -> "AgentCohort":
        """Factory: build cohort from pipeline config."""
        agents = []
        agent_class_map = {
            "analytical_reasoner": GPT4AnalyticalReasoner,
            "cautious_synthesizer": ClaudeCautiousSynthesizer,
            "multimodal_integrator": GeminiMultimodalIntegrator,
            "pattern_matcher": LlamaPatternMatcher,
            "ensemble_thinker": MixtralEnsembleThinker,
        }
        for model_cfg in config.models:
            client = registry.get_client(model_cfg.name)
            cls_ = agent_class_map[model_cfg.role]
            agents.append(cls_(model_cfg, client, graph_rag, config.domain))
        return cls(agents)
```

---

## `src/mh_research/agents/__init__.py`

Export: `AgentCohort`, `ControllerAgent`, `BaseSpecialistAgent`

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.agents.specialist_profiles import get_profile, SPECIALIST_PROFILES

# All 5 profiles exist with required fields
for role in ['analytical_reasoner', 'cautious_synthesizer', 'multimodal_integrator', 'pattern_matcher', 'ensemble_thinker']:
    p = get_profile(role)
    assert 'system_prompt' in p, role
    assert 'role_label' in p, role
    assert len(p['system_prompt']) > 100, role
    print(f'{role}: OK')

# AgentCohort with mock clients
from src.mh_research.config.models import ModelConfig, PipelineConfig
from src.mh_research.config.types import DomainCase
from src.mh_research.models import ModelRegistry
from src.mh_research.rag import GraphRAG, VectorStore, KnowledgeGraph
from src.mh_research.config.models import RAGConfig
from src.mh_research.agents import AgentCohort
import tempfile

cfg = PipelineConfig(
    mock_mode=True,
    models=[
        ModelConfig(name='gpt4', provider='openai', model_id='gpt-4o', role='analytical_reasoner'),
        ModelConfig(name='claude', provider='anthropic', model_id='claude-sonnet-4-5-20250929', role='cautious_synthesizer'),
        ModelConfig(name='gemini', provider='google', model_id='gemini-1.5-pro', role='multimodal_integrator'),
        ModelConfig(name='llama', provider='local', model_id='ollama/llama3.1', role='pattern_matcher'),
        ModelConfig(name='mixtral', provider='local', model_id='ollama/mixtral', role='ensemble_thinker'),
    ]
)

with tempfile.TemporaryDirectory() as tmpdir:
    vs = VectorStore(RAGConfig(), persist_dir=tmpdir)
    kg = KnowledgeGraph()
    kg.seed_neuropsychology_base()
    grag = GraphRAG(vs, kg, RAGConfig())
    registry = ModelRegistry(cfg)
    cohort = AgentCohort.from_config(cfg, registry, grag)
    assert len(cohort.agent_ids) == 5

    case = DomainCase(case_id='DEMO-001', domain='neuropsychology', raw_input='TBI case test.')
    async def run():
        drafts = await cohort.parallel_draft(case)
        assert len(drafts) == 5
        for d in drafts:
            assert len(d.content) > 20, f'{d.agent_id} draft too short'
            assert d.position_hash != ''
        print('Parallel drafts:', [(d.agent_id, d.content[:40]) for d in drafts])
    asyncio.run(run())

print('ALL CHECKS PASSED')
"
```
