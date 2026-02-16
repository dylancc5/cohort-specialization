# Agent Task: Orchestration & Pipeline Runner
**Wave 4 — Depends on: 01, 02, 03, 04 (consensus), 05 (quality), 07 (agents). Run after Wave 3 completes.**

---

## Your Job

Implement the **top-level inference orchestration** — CrewAI integration, CAMEL-AI bridge, task routing, and the `PipelineRunner` that ties everything together into a single `runner.run(case) -> PipelineOutput` call.

---

## Project Context

**The inference flow:**
```
PipelineRunner.run(case)
  → AuditTrail.start_case()
  → RAG seeding check (seed_synthetic_demo if store empty)
  → ControllerAgent.assign_perspectives()
  → AgentCohort.parallel_draft() → 5 AgentDrafts
  → ConsensusEngine.run(drafts) → ConsensusResult
    [internal: up to 5 rounds of DebateRound → VoteCollector → stability/threshold check]
  → ReportFormatter.validate_and_format()
  → ExplainabilityModule.build_explanation_report()
  → ConfidenceScorer.score()
  → PipelineOutput
```

**CrewAI + CAMEL-AI roles:**
- **CrewAI** provides the structured task scaffold (defined roles, sequential process, auditable outputs)
- **CAMEL-AI** is used for extended chain-of-thought reasoning when TaskRouter classifies a case as "complex_differential" or "edge_case"
- For standard cases, CrewAI orchestration alone is used

**Working directory:** `/Users/kittenoverlord/projects/mh-agentic-research`

**Package root:** `src/mh_research/`

---

## Dependencies (these will exist when this runs)

```python
from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import DomainCase, PipelineOutput, AuditEvent, ConsensusResult
from src.mh_research.agents import AgentCohort, ControllerAgent
from src.mh_research.consensus import ConsensusEngine, WeightTracker, DebateRound, VoteCollector
from src.mh_research.consensus.debate_round import DebateRound
from src.mh_research.consensus.collaborative_phase import CollaborativePhase
from src.mh_research.consensus.adversarial_phase import AdversarialPhase
from src.mh_research.quality import AuditTrail, ExplainabilityModule, ConfidenceScorer, ReportFormatter
from src.mh_research.rag import GraphRAG
from src.mh_research.models import ModelRegistry
```

---

## Files to Create

### 1. `src/mh_research/orchestration/crew_builder.py`

Build a CrewAI `Crew` from the agent cohort.

```python
class CrewAIBuilder:
    """
    Builds a crewai.Crew from the pipeline config.
    Used for structured sequential task execution when CAMEL-AI cognitive scaffolding
    is not needed (standard evaluation cases).

    CrewAI Process:
    - For "standard_evaluation": Process.sequential (controller → 5 agents → QA)
    - For "complex_differential": Process.hierarchical (controller as manager)
    """

    def __init__(self, config: PipelineConfig):
        self._config = config

    def build_evaluation_crew(
        self,
        cohort: AgentCohort,
        controller: ControllerAgent,
        task_description: str,
    ):
        """
        Build a crewai.Crew for domain evaluation.
        Returns a crewai.Crew ready to kickoff().

        Note: CrewAI agents are constructed here from the AgentCohort's LLM clients.
        CrewAI requires LLM objects — use litellm-backed LLM wrappers.
        """
        try:
            from crewai import Agent, Task, Crew, Process
        except ImportError:
            raise ImportError("crewai not installed. Run: pip install crewai")

        # Build CrewAI Agent objects from our specialist profiles
        # Map each specialist to a crewai.Agent with the same role/goal/backstory
        ...

    def _specialist_to_crewai_agent(self, agent_id: str, model_config) -> "crewai.Agent":
        """Convert a specialist profile to a crewai.Agent."""
        from crewai import Agent
        from src.mh_research.agents.specialist_profiles import get_profile
        profile = get_profile(model_config.role)
        return Agent(
            role=profile["role_label"],
            goal=f"Provide expert {self._config.domain} analysis based on your analytical style",
            backstory=profile["system_prompt"][:500],  # CrewAI uses backstory as context
            llm=f"openai/{model_config.model_id}",    # LiteLLM format
            verbose=False,
        )
```

### 2. `src/mh_research/orchestration/camel_bridge.py`

Bridge to CAMEL-AI for extended CoT reasoning.

```python
class CAMELBridge:
    """
    Bridge to CAMEL-AI's RolePlaying framework for tasks requiring
    extended chain-of-thought reasoning and multi-turn agent dialogue.

    Used when TaskRouter classifies a case as "complex_differential" or "edge_case".
    Falls back to direct LLM call if CAMEL-AI is unavailable.
    """

    def __init__(self, config: PipelineConfig, mock_mode: bool = True):
        self._config = config
        self._mock_mode = mock_mode

    async def run_cot_analysis(
        self,
        case: DomainCase,
        analyst_role: str,
        max_turns: int = 5,
    ) -> str:
        """
        Run a CAMEL-AI RolePlaying session for deep CoT analysis.
        Returns the final analysis text.

        In mock_mode: return a canned extended CoT analysis string.
        In real mode: use camel.agents.role_playing.RolePlaying.
        """
        if self._mock_mode:
            return self._mock_cot_analysis(case, analyst_role)

        try:
            from camel.agents import RolePlaying
            # Set up domain expert + assistant role pair
            # Run for max_turns
            # Extract final conclusion
            ...
        except ImportError:
            import structlog
            structlog.get_logger().warning(
                "camel_ai_not_available",
                fallback="direct_llm_call",
            )
            return f"[CAMEL-AI unavailable] Extended analysis for case {case.case_id}"

    def _mock_cot_analysis(self, case: DomainCase, analyst_role: str) -> str:
        """Return a mock extended CoT analysis for demo mode."""
        return f"""Extended Chain-of-Thought Analysis (Mock)

Case: {case.case_id}
Analyst Role: {analyst_role}

Step 1: Initial presentation review
- The patient presents with post-TBI cognitive complaints 8 months post-injury
- Occupation (attorney) suggests high premorbid cognitive demands

Step 2: Score interpretation
- WMI=92 (30th pct): Low Average — below expected for professional with high education
- PSI=88 (21st pct): Low Average — consistent with post-concussive slowing
- VCI=118 (88th pct): High Average — preserved crystallized abilities confirm premorbid strength

Step 3: Confound assessment
- PHQ-9=11 (moderate depression): Depression can depress WM and PS by 0.5–1 SD
- Sleep disruption (5-6 hrs): Can account for 0.3–0.7 SD processing speed reduction
- Combined effect: could explain some but not all observed deficits

Step 4: DSM-5 application
- Criterion A: Modest cognitive decline from prior level — YES (WMI/PSI below premorbid)
- Criterion B: Deficits don't prevent independence — YES (still working)
- TBI specifier: Present (mechanism matches, timeline matches)
- Depression not better explained by NCD: NO — depression is a comorbidity

Step 5: Conclusion
Mild Neurocognitive Disorder (DSM-5 331.83) following mild TBI, with comorbid depression and sleep disruption as contributing factors. Confidence: 0.82."""
```

### 3. `src/mh_research/orchestration/task_router.py`

Classify cases and route to appropriate orchestration.

```python
class TaskRouter:
    """
    Classifies incoming cases and routes to the appropriate execution mode:
    - "simple_query": Quick factual lookup → direct LLM, no consensus needed
    - "standard_evaluation": Full 5-agent pipeline with consensus
    - "complex_differential": 5-agent pipeline + CAMEL-AI extended CoT
    - "edge_case": 5-agent pipeline + extended debate + forced human review

    Classification is rule-based in v1.
    Future: replace with a small trained classifier.
    """

    def classify(self, case: DomainCase) -> str:
        """
        Rule-based classification based on case complexity signals:
        - Number of comorbidities > 3 → complex_differential
        - atypical_presentation=True in structured_data → edge_case
        - Minimal data (raw_input < 200 chars) → simple_query
        - Default → standard_evaluation
        """
        structured = case.structured_data
        comorbidities = structured.get("comorbidities", [])
        atypical = structured.get("atypical_presentation", False)
        data_richness = len(case.raw_input)

        if atypical:
            return "edge_case"
        if len(comorbidities) > 3:
            return "complex_differential"
        if data_richness < 200:
            return "simple_query"
        return "standard_evaluation"

    def should_use_camel(self, task_type: str) -> bool:
        return task_type in ("complex_differential", "edge_case")

    def should_force_escalation(self, task_type: str) -> bool:
        return task_type == "edge_case"
```

### 4. `src/mh_research/orchestration/pipeline_runner.py`

**The top-level entry point for inference.** Ties everything together.

```python
class PipelineRunner:
    """
    Top-level inference orchestrator.
    Accepts a DomainCase, runs the full pipeline, returns PipelineOutput.

    Complete flow:
    1. Start audit trail
    2. Classify task (TaskRouter)
    3. Ensure RAG is seeded (seed_synthetic_demo if empty and mock_mode)
    4. Assign perspectives (ControllerAgent)
    5. Parallel drafting (AgentCohort)
    6. Consensus loop (ConsensusEngine)
    7. Format and validate report (ReportFormatter)
    8. Score confidence (ConfidenceScorer)
    9. Build explainability (ExplainabilityModule)
    10. Return PipelineOutput
    """

    def __init__(
        self,
        config: PipelineConfig,
        cohort: AgentCohort,
        consensus_engine: ConsensusEngine,
        controller: ControllerAgent,
        graph_rag: GraphRAG,
        audit_trail: AuditTrail,
        report_formatter: ReportFormatter,
        confidence_scorer: ConfidenceScorer,
        explainability: ExplainabilityModule,
        task_router: TaskRouter,
        camel_bridge: CAMELBridge | None = None,
    ):
        self._config = config
        self._cohort = cohort
        self._consensus = consensus_engine
        self._controller = controller
        self._rag = graph_rag
        self._audit = audit_trail
        self._formatter = report_formatter
        self._scorer = confidence_scorer
        self._explainability = explainability
        self._router = task_router
        self._camel = camel_bridge
        self._log = get_logger("pipeline_runner")

    async def run(self, case: DomainCase) -> PipelineOutput:
        """
        Full pipeline execution. Returns PipelineOutput.
        """
        import time
        start = time.time()

        # Start audit trail
        trail_path = self._audit.start_case(case.case_id)
        self._audit.log(AuditEvent(
            case_id=case.case_id, event_type="case_start",
            payload={"domain": case.domain, "config": self._config.experiment_name}
        ))

        # Classify task
        task_type = self._router.classify(case)
        self._log.info("task_classified", case_id=case.case_id, task_type=task_type)

        # Assign perspectives
        perspectives = await self._controller.assign_perspectives(case, self._cohort.agent_ids)

        # CAMEL extended CoT for complex cases
        extended_context = ""
        if self._camel and self._router.should_use_camel(task_type):
            extended_context = await self._camel.run_cot_analysis(case, "neuropsychologist")
            self._log.info("camel_cot_complete", case_id=case.case_id, context_len=len(extended_context))

        # If extended_context, inject into case raw_input
        enriched_case = case
        if extended_context:
            enriched_case = case.model_copy(update={
                "raw_input": case.raw_input + "\n\n[Extended Analysis]\n" + extended_context
            })

        # Parallel drafting
        self._audit.log(AuditEvent(case_id=case.case_id, event_type="drafting_start", payload={}))
        initial_drafts = await self._cohort.parallel_draft(enriched_case, perspectives)
        for draft in initial_drafts:
            self._audit.log(AuditEvent(
                case_id=case.case_id, event_type="agent_draft",
                agent_id=draft.agent_id, round_number=0,
                payload={"content_preview": draft.content[:100], "confidence": draft.confidence}
            ))

        # Consensus loop
        consensus_result = await self._consensus.run(
            initial_drafts, enriched_case, self._cohort.agent_clients, self._audit
        )

        # Force escalation for edge cases regardless of consensus
        if self._router.should_force_escalation(task_type):
            consensus_result = consensus_result.model_copy(update={"requires_escalation": True})

        # Format report
        try:
            report_dict = self._formatter.validate_and_format(
                consensus_result.final_draft.content,
                case_id=case.case_id,
                confidence=consensus_result.agreement_score,
            )
            self._audit.log(AuditEvent(
                case_id=case.case_id, event_type="validation_result",
                payload={"valid": True}
            ))
        except Exception as e:
            self._log.warning("report_validation_failed", error=str(e))
            # Fall back to raw content wrapped in minimal report structure
            report_dict = {"raw_output": consensus_result.final_draft.content, "error": str(e)}

        # Score confidence
        confidence = self._scorer.score(consensus_result, self._config.consensus.max_rounds)

        self._audit.log(AuditEvent(
            case_id=case.case_id, event_type="report_generated",
            payload={"confidence": confidence, "escalated": consensus_result.requires_escalation}
        ))
        self._audit.close()

        return PipelineOutput(
            case_id=case.case_id,
            domain=case.domain,
            report=report_dict,
            consensus=consensus_result,
            confidence=confidence,
            audit_trail_path=str(trail_path) if trail_path else "",
            escalated=consensus_result.requires_escalation,
            processing_time_ms=(time.time() - start) * 1000,
        )

    @classmethod
    def from_config(cls, config: PipelineConfig) -> "PipelineRunner":
        """
        Factory: build a fully wired PipelineRunner from a PipelineConfig.
        This is the main entry point for scripts — one call builds the whole thing.
        """
        import tempfile
        from src.mh_research.models import ModelRegistry
        from src.mh_research.agents import AgentCohort, ControllerAgent
        from src.mh_research.agents.gpt4_agent import GPT4AnalyticalReasoner
        from src.mh_research.consensus import (
            ConsensusEngine, WeightTracker, VoteCollector
        )
        from src.mh_research.consensus.debate_round import DebateRound
        from src.mh_research.consensus.collaborative_phase import CollaborativePhase
        from src.mh_research.consensus.adversarial_phase import AdversarialPhase
        from src.mh_research.consensus.escalation import EscalationHandler
        from src.mh_research.rag import VectorStore, KnowledgeGraph, GraphRAG
        from src.mh_research.quality import AuditTrail, ExplainabilityModule, ConfidenceScorer, ReportFormatter
        from src.mh_research.domains.neuropsychology import NeuropsychologyDomain

        registry = ModelRegistry(config)
        rag_cfg = config.rag

        # Use persistent chroma dir, or /tmp in mock mode
        chroma_dir = "data/processed/chroma" if not config.mock_mode else "/tmp/mh_chroma_mock"
        vs = VectorStore(rag_cfg, persist_dir=chroma_dir)
        kg = KnowledgeGraph()
        graph_rag = GraphRAG(vs, kg, rag_cfg)

        if config.mock_mode:
            from src.mh_research.training.rag_seeder import RAGSeeder
            seeder = RAGSeeder(vs, kg, mock_mode=True)
            if vs.count(config.domain) == 0:
                seeder.seed_synthetic_demo(config.domain)

        cohort = AgentCohort.from_config(config, registry, graph_rag)
        controller_client = registry.get_client("gpt4")
        controller = ControllerAgent(controller_client, mock_mode=config.mock_mode)

        weight_tracker = WeightTracker(cohort.agent_ids, config.consensus.weight_decay)
        vote_collector = VoteCollector(weight_tracker)
        collab = CollaborativePhase()
        adversarial = AdversarialPhase()
        debate_round = DebateRound(collab, adversarial, controller_client)
        consensus_engine = ConsensusEngine(config.consensus, weight_tracker, debate_round, vote_collector)

        domain = NeuropsychologyDomain()
        formatter = ReportFormatter(domain)
        scorer = ConfidenceScorer()
        explainability = ExplainabilityModule()
        audit = AuditTrail()
        router = TaskRouter()
        camel = CAMELBridge(config, mock_mode=config.mock_mode) if config.mock_mode else None

        return cls(
            config=config,
            cohort=cohort,
            consensus_engine=consensus_engine,
            controller=controller,
            graph_rag=graph_rag,
            audit_trail=audit,
            report_formatter=formatter,
            confidence_scorer=scorer,
            explainability=explainability,
            task_router=router,
            camel_bridge=camel,
        )
```

---

## `src/mh_research/orchestration/__init__.py`

Export: `PipelineRunner`, `TaskRouter`, `CAMELBridge`, `CrewAIBuilder`

---

## Verification

```bash
cd /Users/kittenoverlord/projects/mh-agentic-research
python -c "
import asyncio
from src.mh_research.config.loader import get_mock_config
from src.mh_research.orchestration import PipelineRunner, TaskRouter
from src.mh_research.domains.neuropsychology import CaseLoader

# TaskRouter classification
router = TaskRouter()
from src.mh_research.config.types import DomainCase
simple = DomainCase(case_id='S1', domain='neuropsychology', raw_input='Short case.')
assert router.classify(simple) == 'simple_query'

standard = DomainCase(case_id='S2', domain='neuropsychology',
                      raw_input='A' * 500,
                      structured_data={'comorbidities': ['hypertension']})
assert router.classify(standard) == 'standard_evaluation'

complex_case = DomainCase(case_id='S3', domain='neuropsychology',
                          raw_input='A' * 500,
                          structured_data={'comorbidities': ['dep', 'ptsd', 'tbi', 'sleep', 'pain']})
assert router.classify(complex_case) == 'complex_differential'

# Full end-to-end pipeline run (mock mode)
config = get_mock_config()
runner = PipelineRunner.from_config(config)

loader = CaseLoader()
case = loader.load_sample()

async def run():
    output = await runner.run(case)
    assert output.case_id == 'DEMO-001'
    assert output.confidence > 0
    assert output.domain == 'neuropsychology'
    assert 'report' in output.model_dump()
    print(f'Pipeline output: confidence={output.confidence:.2f}, escalated={output.escalated}')
    print(f'Consensus rounds: {output.consensus.rounds_taken}')
    print(f'Agreement: {output.consensus.agreement_score:.1%}')

asyncio.run(run())
print('ALL CHECKS PASSED')
"
```
