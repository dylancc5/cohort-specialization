"""PipelineRunner — top-level inference orchestrator."""

from __future__ import annotations

import time

from src.mh_research.agents import AgentCohort, ControllerAgent
from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import AgentDraft, AuditEvent, DomainCase, PipelineOutput
from src.mh_research.consensus import ConsensusEngine
from src.mh_research.consensus.adversarial_phase import AdversarialPhase
from src.mh_research.consensus.collaborative_phase import CollaborativePhase
from src.mh_research.consensus.debate_round import DebateRound
from src.mh_research.consensus.vote_collector import VoteCollector
from src.mh_research.consensus.weight_tracker import WeightTracker
from src.mh_research.domains.financial.domain import FinancialDomain
from src.mh_research.domains.legal.domain import LegalDomain
from src.mh_research.domains.neuropsychology import NeuropsychologyDomain
from src.mh_research.models import ModelRegistry
from src.mh_research.orchestration.camel_bridge import CAMELBridge
from src.mh_research.orchestration.task_router import TaskRouter
from src.mh_research.quality import (
    AuditTrail,
    ConfidenceScorer,
    ExplainabilityModule,
    ReportFormatter,
)
from src.mh_research.quality.report_synthesizer import ReportSynthesizer
from src.mh_research.rag import GraphRAG, KnowledgeGraph, VectorStore
from src.mh_research.training.rag_seeder import RAGSeeder
from src.mh_research.utils import get_logger
from src.mh_research.utils.experiment_tracker import ExperimentTracker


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
        tracker: ExperimentTracker | None = None,
        registry: "ModelRegistry | None" = None,
        report_synthesizer: "ReportSynthesizer | None" = None,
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
        self._tracker = tracker
        #: Renders the agreed position into the schema's sections. None disables the
        #: step and falls back to using the raw debate draft as the report.
        self._synthesizer = report_synthesizer
        #: Exposed so callers can attach a CostTracker to every client in this run
        #: (registry.attach_cost_tracker). from_config built a registry and dropped
        #: the reference, leaving no way to reach the clients that spend the tokens.
        self.registry = registry
        self._log = get_logger("pipeline_runner")

    async def run(self, case: DomainCase) -> PipelineOutput:
        """Full pipeline execution. Returns PipelineOutput."""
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

        # Render the agreed position as a report before formatting it. The consensus
        # draft is a debate artifact -- after the adversarial phase it is literally a
        # critique of the majority view -- and no prompt in the debate ever asked for
        # the schema's sections. Handing it straight to the formatter is why
        # report_completeness read 0.000 in every run this project has done.
        report_text = consensus_result.final_draft.content
        if self._synthesizer is not None:
            try:
                report_text = await self._synthesizer.synthesize(case, consensus_result)
            except Exception as e:
                # Fall back to the debate draft rather than failing the case; the
                # formatter below will report what it could and could not parse.
                self._log.warning("report_synthesis_failed", error=str(e))

        try:
            report_dict = self._formatter.validate_and_format(
                report_text,
                case_id=case.case_id,
                confidence=consensus_result.agreement_score,
            )
            self._audit.log(AuditEvent(
                case_id=case.case_id, event_type="validation_result",
                payload={"valid": True}
            ))
        except Exception as e:
            self._log.warning("report_validation_failed", error=str(e))
            # Keep whatever did parse. Discarding it left the caller with only
            # {"raw_output", "error"}, so a report where 6 of 11 sections were fine
            # was indistinguishable from one that parsed to nothing at all.
            from src.mh_research.evaluation.report_parsing import parse_report_sections

            try:
                report_dict = parse_report_sections(report_text)
            except Exception:
                report_dict = {}
            report_dict["raw_output"] = report_text
            report_dict["error"] = str(e)

        # Score confidence
        confidence = self._scorer.score(consensus_result, self._config.consensus.max_rounds)

        self._audit.log(AuditEvent(
            case_id=case.case_id, event_type="report_generated",
            payload={"confidence": confidence, "escalated": consensus_result.requires_escalation}
        ))
        self._audit.close()

        if self._tracker:
            self._tracker.log({
                "pipeline_confidence": confidence,
                "escalated": int(consensus_result.requires_escalation),
            })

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
        registry = ModelRegistry(config)
        rag_cfg = config.rag

        # Use persistent chroma dir, or /tmp in mock mode
        chroma_dir = "data/processed/chroma" if not config.mock_mode else "/tmp/mh_chroma_mock"
        vs = VectorStore(rag_cfg, persist_dir=chroma_dir)
        kg = KnowledgeGraph()
        graph_rag = GraphRAG(vs, kg, rag_cfg)

        if config.mock_mode:
            seeder = RAGSeeder(vs, kg, mock_mode=True)
            if vs.count(config.domain) == 0:
                seeder.seed_synthetic_demo(config.domain)

        _domain_map = {
            "neuropsychology": NeuropsychologyDomain,
            "financial": FinancialDomain,
            "legal": LegalDomain,
        }
        if config.domain not in _domain_map:
            raise ValueError(
                f"Unknown domain {config.domain!r}. Valid options: {list(_domain_map)}"
            )
        domain = _domain_map[config.domain]()

        weight_tracker = WeightTracker(
            [m.name for m in config.models], config.consensus.weight_decay
        )
        cohort = AgentCohort.from_config(
            config,
            registry,
            graph_rag,
            domain_prompt=domain.get_system_prompt(),
            weight_tracker=weight_tracker,
        )
        controller_client = registry.get_controller_client()
        controller = ControllerAgent(controller_client, mock_mode=config.mock_mode)

        vote_collector = VoteCollector(weight_tracker)
        collab = CollaborativePhase()
        adversarial = AdversarialPhase()
        debate_round = DebateRound(collab, adversarial, controller_client, config.consensus)
        consensus_engine = ConsensusEngine(config.consensus, weight_tracker, debate_round, vote_collector)

        formatter = ReportFormatter(domain)
        # Uses the controller client: one call per case, and it must be a model that
        # follows formatting instructions reliably.
        synthesizer = ReportSynthesizer(controller_client)
        scorer = ConfidenceScorer()
        explainability = ExplainabilityModule()
        audit = AuditTrail()
        router = TaskRouter()
        camel = CAMELBridge(config, mock_mode=config.mock_mode)
        tracker = ExperimentTracker(config)

        return cls(
            config=config,
            cohort=cohort,
            consensus_engine=consensus_engine,
            controller=controller,
            graph_rag=graph_rag,
            audit_trail=audit,
            report_formatter=formatter,
            report_synthesizer=synthesizer,
            confidence_scorer=scorer,
            explainability=explainability,
            task_router=router,
            camel_bridge=camel,
            tracker=tracker,
            registry=registry,
        )
