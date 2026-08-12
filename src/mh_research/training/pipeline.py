"""Orchestrator for the 4-phase domain specialization training pipeline."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import structlog

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import ConsensusResult, DomainCase, FineTuneJob
from src.mh_research.training.api_finetuner import APIFineTuner
from src.mh_research.training.calibration_trainer import CalibrationTrainer
from src.mh_research.training.curriculum import CurriculumManager
from src.mh_research.training.peft_trainer import PEFTTrainer
from src.mh_research.training.rag_seeder import RAGSeeder, SeedingResult
from src.mh_research.training.failures import NOT_TRAINED_STATUSES, stub_or_raise
from src.mh_research.training.reasoning_trainer import ReasoningTrainer
from src.mh_research.utils.experiment_tracker import ExperimentTracker

logger = structlog.get_logger(__name__)


@dataclass
class TrainingResult:
    phases_completed: list[int]
    phase_results: dict[int, Any]
    total_time_seconds: float
    checkpoint_paths: dict[int, str]
    #: {job_key: status} for every step that finished without producing a trained
    #: model. Empty on a fully successful run. Non-empty means "phases completed" is
    #: not the same as "training happened" -- check this before reporting results.
    untrained_jobs: dict[str, str] = field(default_factory=dict)

    @property
    def trained_anything(self) -> bool:
        return any(
            getattr(job, "status", None) == "succeeded"
            for result in self.phase_results.values()
            if isinstance(result, dict)
            for job in result.values()
        )


class TrainingPipeline:
    """
    Orchestrate the 4-phase domain specialization training pipeline.
    Phases are run sequentially with checkpoint support (skip already-done phases).

    Phase 1: PEFT fine-tuning on domain corpus
    Phase 2: RAG seeding (self-learning knowledge base construction)
    Phase 3: Reasoning pattern training on CoT traces
    Phase 4: Collaborative calibration training

    Respects TrainingConfig flags:
    - cross_model_observation: if True, agents see each other's Phase 1 outputs
    - knowledge_strategy: "separate" (default), "shared" (teacher-student KD), "hybrid"
    """

    def __init__(
        self,
        config: PipelineConfig,
        curriculum: CurriculumManager,
        peft_trainer: PEFTTrainer,
        api_finetuner: APIFineTuner,
        rag_seeder: RAGSeeder,
        reasoning_trainer: ReasoningTrainer,
        calibration_trainer: CalibrationTrainer,
        checkpoint_dir: str = "data/checkpoints",
        tracker: ExperimentTracker | None = None,
        registry: Any | None = None,
        sft_dataset: Any | None = None,
        preference_dataset: Any | None = None,
    ):
        self._config = config
        self._curriculum = curriculum
        self._peft_trainer = peft_trainer
        self._api_finetuner = api_finetuner
        self._rag_seeder = rag_seeder
        self._reasoning_trainer = reasoning_trainer
        self._calibration_trainer = calibration_trainer
        self._checkpoint_dir = Path(checkpoint_dir)
        self._checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._tracker = tracker
        self._registry = registry
        # Mock mode is the legitimate opt-in to steps that train nothing; a real run
        # raises instead of reporting a job object that never trained.
        self._allow_stub = config.mock_mode
        # Datasets produced by scripts/generate_dataset.py. When absent, phase 3 falls
        # back to synthesising a placeholder trace per case ("Analyze the clinical
        # presentation in <domain>"), which trains on nothing of substance.
        self._sft_dataset = sft_dataset
        self._preference_dataset = preference_dataset
        # Set before run() to provide real preference pairs for Phase 4 DPO training.
        self.consensus_results: list[ConsensusResult] = []

    def run(
        self,
        cases: list[DomainCase],
        phases: list[int] | None = None,
    ) -> TrainingResult:
        """
        Run the training pipeline. Skips phases with existing checkpoints.
        Returns a TrainingResult with job IDs and status per phase/model.
        """
        phases_to_run = phases if phases is not None else [1, 2, 3, 4]
        phases_completed: list[int] = []
        phase_results: dict[int, Any] = {}
        checkpoint_paths: dict[int, str] = {}

        t_start = time.monotonic()

        phase_runners = {
            1: self._run_phase1,
            2: self._run_phase2,
            3: self._run_phase3,
            4: self._run_phase4,
        }

        for phase in phases_to_run:
            if self._has_checkpoint(phase):
                logger.info("pipeline_skip_phase", phase=phase, reason="checkpoint exists")
                ckpt_path = str(self._checkpoint_dir / f"phase_{phase}.json")
                checkpoint_paths[phase] = ckpt_path
                phases_completed.append(phase)
                continue

            logger.info("pipeline_run_phase", phase=phase, cases=len(cases))
            runner = phase_runners.get(phase)
            if runner is None:
                logger.warning("pipeline_unknown_phase", phase=phase)
                continue

            result = runner(cases)
            phase_results[phase] = result
            if phase in (1, 4) and isinstance(result, dict):
                self._load_adapters_into_registry(result, run_label=f"phase{phase}")
            self._save_checkpoint(phase, result)
            ckpt_path = str(self._checkpoint_dir / f"phase_{phase}.json")
            checkpoint_paths[phase] = ckpt_path
            phases_completed.append(phase)
            logger.info("pipeline_phase_done", phase=phase)
            if self._tracker:
                self._tracker.log({"phase": phase, "status": 1}, step=phase)

        total_time = time.monotonic() - t_start
        untrained = self._untrained_jobs(phase_results)
        logger.info(
            "pipeline_complete",
            phases=phases_completed,
            total_time_seconds=round(total_time, 2),
            untrained_jobs=len(untrained),
        )
        if untrained:
            # Surfaced explicitly: a run that completes every phase while training
            # nothing used to be indistinguishable from a successful one, because
            # downstream code filtered on status == "succeeded" and stubs just vanished.
            logger.warning(
                "pipeline_completed_with_untrained_steps",
                count=len(untrained),
                jobs={k: j.status for k, j in untrained.items()},
                note=(
                    "These steps produced no trained model. Treat any result derived "
                    "from them as untrained, not as a baseline."
                ),
            )
        return TrainingResult(
            phases_completed=phases_completed,
            phase_results=phase_results,
            total_time_seconds=total_time,
            checkpoint_paths=checkpoint_paths,
            untrained_jobs={k: j.status for k, j in untrained.items()},
        )

    @staticmethod
    def _untrained_jobs(phase_results: dict[int, Any]) -> dict[str, Any]:
        """Collect every job across phases that did not produce a trained model."""
        untrained: dict[str, Any] = {}
        for phase, result in phase_results.items():
            if not isinstance(result, dict):
                continue
            for key, job in result.items():
                status = getattr(job, "status", None)
                if status in NOT_TRAINED_STATUSES:
                    untrained[f"phase{phase}:{key}"] = job
        return untrained

    def _run_phase1(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Run PEFT for all models. Returns {model_name: FineTuneJob}."""
        results: dict[str, FineTuneJob] = {}
        training_cfg = self._config.training
        max_level = training_cfg.max_curriculum_level

        for level in self._curriculum.get_progression(max_level):
            batch = self._curriculum.get_training_batch(
                level=level,
                domain=self._config.domain,
                cases=cases,
            )
            if not batch:
                continue

            # Build dataset from batch
            from src.mh_research.config.types import FineTuneDataset
            examples = [{"prompt": c.raw_input, "completion": ""} for c in batch]
            dataset = FineTuneDataset(
                name=f"phase1_{self._config.domain}_{level}",
                examples=examples,
                domain=self._config.domain,
            )

            for model_cfg in self._config.models:
                if model_cfg.provider == "local":
                    job = self._peft_trainer.train(
                        model_id=model_cfg.model_id,
                        dataset=dataset,
                        run_name=f"{model_cfg.name}_{level}",
                    )
                elif model_cfg.provider == "openai":
                    try:
                        job = self._api_finetuner.fine_tune_openai(
                            dataset=dataset,
                            base_model=model_cfg.model_id,
                            suffix=f"mh-{model_cfg.name}-{level}",
                        )
                    except Exception as e:
                        logger.warning(
                            "phase1_openai_finetune_failed",
                            model=model_cfg.name,
                            error=str(e),
                            note="Falling back to stub.",
                        )
                        from src.mh_research.config.types import FineTuneJob
                        job = FineTuneJob(
                            job_id=f"api-failed-{model_cfg.name}-{level}",
                            model_name=model_cfg.model_id,
                            status="failed",
                            error=str(e),
                        )
                else:
                    # Anthropic/Gemini expose no fine-tuning API at this tier, so this
                    # model genuinely cannot be trained -- not a transient failure.
                    job = stub_or_raise(
                        allow_stub=self._allow_stub,
                        reason=(
                            f"No fine-tuning API available for provider "
                            f"{model_cfg.provider!r} (model {model_cfg.name}). "
                            "Remove it from the training cohort or run with mock_mode."
                        ),
                        job_id=f"api-stub-{model_cfg.name}-{level}",
                        model_name=model_cfg.model_id,
                    )
                results[f"{model_cfg.name}_{level}"] = job

            if training_cfg.cross_model_observation:
                adapter_paths = [j.adapter_path for j in results.values() if j.adapter_path]
                logger.info(
                    "phase1_cross_model_observation",
                    level=level,
                    adapter_paths=adapter_paths,
                )
                # Merge adapter paths into dataset metadata so downstream phases know about it
                dataset = dataset.model_copy(
                    update={"examples": [
                        {**ex, "_cross_adapters": adapter_paths} for ex in dataset.examples
                    ]}
                )

        # Apply knowledge_strategy sequencing (real training only)
        if not self._config.mock_mode:
            results = self._apply_knowledge_strategy(results, dataset)

        if self._tracker:
            self._tracker.log({"phase1_models_trained": len(results)})
        return results

    def _apply_knowledge_strategy(
        self, results: dict[str, Any], dataset: Any
    ) -> dict[str, Any]:
        """Apply knowledge_strategy sequencing after per-model PEFT runs.

        - separate (default): no-op — models already trained independently
        - shared: chain adapter initializations teacher→student style
          (each model initializes from the previous model's adapter)
        - hybrid: run one additional joint fine-tuning pass over merged adapter outputs
        """
        strategy = self._config.training.knowledge_strategy
        if strategy == "separate":
            return results

        if strategy == "shared":
            # Teacher-student: pass each adapter as init checkpoint to the next model
            model_keys = list(results.keys())
            for i in range(1, len(model_keys)):
                teacher_key = model_keys[i - 1]
                student_key = model_keys[i]
                teacher_job = results[teacher_key]
                student_job = results[student_key]
                if not getattr(teacher_job, "adapter_path", None):
                    continue
                student_model_id = student_job.model_name if hasattr(student_job, "model_name") else student_key.split("_")[0]
                logger.info(
                    "phase1_shared_kd",
                    teacher=teacher_key,
                    student=student_key,
                    adapter=teacher_job.adapter_path,
                )
                new_job = self._peft_trainer.train(
                    model_id=student_model_id,
                    dataset=dataset,
                    run_name=f"{student_key}_shared_init",
                    init_adapter_path=teacher_job.adapter_path,
                )
                results[student_key] = new_job
            return results

        if strategy == "hybrid":
            # Hybrid: separate already done; run one joint pass on all succeeded adapters
            succeeded_adapters = [
                j.adapter_path for j in results.values()
                if getattr(j, "adapter_path", None) and getattr(j, "status", "") == "succeeded"
            ]
            if succeeded_adapters:
                logger.info("phase1_hybrid_joint_pass", adapters=len(succeeded_adapters))
                joint_job = self._peft_trainer.train(
                    model_id="joint",
                    dataset=dataset,
                    run_name="phase1_hybrid_joint",
                    init_adapter_path=succeeded_adapters[0],
                )
                results["joint_hybrid"] = joint_job
            return results

        return results

    def _run_phase2(self, cases: list[DomainCase]) -> SeedingResult:
        """Run RAG seeding. Injects normative reference documents when include_normative_data=True."""
        source_docs = [c.raw_input for c in cases]
        doc_ids = [c.case_id for c in cases]

        normative_docs = self._build_normative_docs() if self._config.rag.include_normative_data else None

        if self._rag_seeder._mock_mode:
            # In mock mode, use the synthetic demo seeder then append normative docs
            self._rag_seeder.seed_synthetic_demo(self._config.domain)
            norm_count = len(normative_docs) if normative_docs else 0
            if normative_docs:
                norm_ids = [f"norm_{i}" for i in range(norm_count)]
                norm_meta = [{"domain": self._config.domain, "source": "normative_reference"}
                             for _ in normative_docs]
                self._rag_seeder._vs.add_documents(
                    self._config.domain, normative_docs, norm_ids, norm_meta
                )
                logger.info("phase2_normative_docs_added", count=norm_count)
            from src.mh_research.training.rag_seeder import SeedingResult
            return SeedingResult(
                domain=self._config.domain,
                documents_added=len(cases) + norm_count,
                entities_added=0,
                relations_added=0,
                iterations_run=1,
                final_eval_score=1.0,
            )

        return asyncio.run(
            self._rag_seeder.seed(
                domain=self._config.domain,
                source_documents=source_docs,
                doc_ids=doc_ids,
                normative_docs=normative_docs,
            )
        )

    def _build_normative_docs(self) -> list[str]:
        """Convert domain normative constants into RAG-ready document strings."""
        if self._config.domain != "neuropsychology":
            return []
        from src.mh_research.domains.neuropsychology.guidelines import (
            DSM5_NEUROCOGNITIVE,
            TMT_NORMS,
            STANDARD_SCORE_CLASSIFICATIONS,
            MILD_TBI_TYPICAL_PROFILE,
            WAIS_IV_INTERPRETATION,
        )
        docs = []

        # DSM-5 diagnostic criteria
        for disorder, data in DSM5_NEUROCOGNITIVE.items():
            code = data.get("code", "")
            criteria = " ".join(
                f"{k}: {v}" for k, v in data.items() if k != "code"
            )
            docs.append(
                f"DSM-5 {disorder.replace('_', ' ').title()} (Code: {code}): {criteria}"
            )

        # TMT norms
        docs.append(
            f"Trail Making Test (TMT) Normative Reference: "
            f"Part A average {TMT_NORMS['Part_A_avg_seconds']}s, "
            f"Part B average {TMT_NORMS['Part_B_avg_seconds']}s. "
            f"B/A ratio >{TMT_NORMS['B_over_A_ratio_normal_max']} suggests executive dysfunction."
        )

        # Standard score classifications
        score_text = "; ".join(
            f"{r.start}-{r.stop - 1}: {label}"
            for r, label in STANDARD_SCORE_CLASSIFICATIONS.items()
        )
        docs.append(f"Standard Score Classification Reference: {score_text}.")

        # Mild TBI profile
        profile = MILD_TBI_TYPICAL_PROFILE
        docs.append(
            f"Mild TBI Neuropsychological Profile: "
            f"Commonly impaired: {', '.join(profile['commonly_impaired'])}. "
            f"Typically preserved: {', '.join(profile['typically_preserved'])}. "
            f"Variable: {', '.join(profile['variable'])}. "
            f"Confounds: {', '.join(profile['confounds_to_consider'])}. "
            f"Recovery: {profile['expected_recovery']}."
        )

        # WAIS-IV index abbreviations
        abbrevs = ", ".join(
            f"{k}={v}" for k, v in WAIS_IV_INTERPRETATION["index_abbreviations"].items()
        )
        tbi_sensitive = ", ".join(WAIS_IV_INTERPRETATION["tbi_sensitive_indices"])
        docs.append(
            f"WAIS-IV Index Reference: {abbrevs}. "
            f"TBI-sensitive indices (most commonly impaired): {tbi_sensitive}."
        )

        return docs

    def _run_phase3(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Run reasoning pattern training for all models."""
        results: dict[str, FineTuneJob] = {}
        if self._sft_dataset is not None:
            dataset = self._sft_dataset
            logger.info("phase3_using_supplied_dataset", examples=len(dataset.examples))
        else:
            # Placeholder traces: this trains on the sentence below, not on reasoning.
            # Pass --dataset from generate_dataset.py to train on real expert traces.
            logger.warning(
                "phase3_placeholder_traces",
                note=(
                    "No SFT dataset supplied; synthesising one placeholder trace per "
                    "case. Phase 3 will train on filler text."
                ),
            )
            expert_traces = [[f"Analyze the clinical presentation in {c.domain}"] for c in cases]
            dataset = self._reasoning_trainer.build_cot_dataset(
                cases=cases,
                expert_traces=expert_traces,
                domain=self._config.domain,
            )
        if self._config.training.joint_training:
            logger.info("phase3_joint_training", models=[m.name for m in self._config.models])
            # Joint training has no single provider. Claim "local" only when every
            # model is local; otherwise leave it unset so ReasoningTrainer refuses
            # rather than guessing its way into a paid job.
            providers = {m.provider for m in self._config.models}
            joint_provider = "local" if providers == {"local"} else ""
            merged_job = self._reasoning_trainer.train(
                model_name="joint", dataset=dataset, provider=joint_provider
            )
            return {"joint": merged_job}

        for model_cfg in self._config.models:
            # Pass the provider through: the trainer routes local-vs-paid on it, and
            # the config has always known it.
            job = self._reasoning_trainer.train(
                model_name=model_cfg.name,
                dataset=dataset,
                provider=model_cfg.provider,
            )
            results[model_cfg.name] = job
        return results

    def _run_phase4(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Phase 4: Collaborative calibration via DPO/API alignment.

        Requires self.consensus_results to be populated (one ConsensusResult per case)
        before calling run(). In mock/stub mode with no consensus results, training is
        skipped and an empty dict is returned with a warning.
        """
        from src.mh_research.training.reward_modeling import RewardExtractor, PreferenceDataset

        if self._preference_dataset is not None and self._preference_dataset.pairs:
            logger.info(
                "phase4_using_supplied_pairs",
                pairs=len(self._preference_dataset.pairs),
            )
            return self._train_on_preferences(self._preference_dataset)

        if not self.consensus_results:
            logger.warning(
                "phase4_skipped_no_consensus_results",
                reason=(
                    "DPO training requires real preference pairs from consensus results. "
                    "Set pipeline.consensus_results = [ConsensusResult, ...] before calling "
                    "pipeline.run(cases) to enable Phase 4 DPO training. "
                    "Skipping Phase 4 and returning empty results."
                ),
            )
            return {}

        extractor = RewardExtractor()
        dataset = extractor.build_dataset(
            cases=cases,
            results=self.consensus_results,
            domain=self._config.domain,
        )

        if not dataset.pairs:
            logger.warning("phase4_no_preference_pairs", case_count=len(cases))
            return {}

        return self._train_on_preferences(dataset)

    def _train_on_preferences(self, dataset: Any) -> dict[str, FineTuneJob]:
        results: dict[str, FineTuneJob] = {}
        for model_cfg in self._config.models:
            job = self._calibration_trainer.train(model_cfg, dataset, run_name="phase4")
            results[model_cfg.name] = job
        return results

    def _load_adapters_into_registry(
        self, phase_results: dict[str, Any], run_label: str
    ) -> None:
        """Hot-load any successfully trained LoRA adapters into the inference registry.

        Safe to call when registry is None (training-only runs) or when the vLLM
        server is not running — failures are logged as warnings, not errors.
        """
        if self._registry is None:
            return
        for key, job in phase_results.items():
            if not hasattr(job, "status") or job.status != "succeeded":
                continue
            if not getattr(job, "adapter_path", None):
                continue
            # key is "{model_name}_{level}" for phase 1, or model_name for phase 4
            model_name = key.split("_")[0]
            try:
                client = self._registry.get_client(model_name)
                if client.supports_local_peft() and hasattr(client, "load_adapter"):
                    client.load_adapter(
                        adapter_path=job.adapter_path,
                        adapter_name=f"{run_label}_{key}",
                    )
            except Exception as e:
                logger.warning(
                    "adapter_load_skipped",
                    model=model_name,
                    adapter_path=job.adapter_path,
                    error=str(e),
                )

    def _has_checkpoint(self, phase: int) -> bool:
        """Check if a phase checkpoint file exists."""
        return (self._checkpoint_dir / f"phase_{phase}.json").exists()

    def _save_checkpoint(self, phase: int, result: Any) -> None:
        """Save phase completion checkpoint."""
        ckpt_path = self._checkpoint_dir / f"phase_{phase}.json"
        try:
            # Convert result to a serializable form
            if hasattr(result, "model_dump"):
                data = result.model_dump()
            elif hasattr(result, "__dataclass_fields__"):
                from dataclasses import asdict
                data = asdict(result)
            elif isinstance(result, dict):
                data = {
                    k: (v.model_dump() if hasattr(v, "model_dump") else str(v))
                    for k, v in result.items()
                }
            else:
                data = {"result": str(result)}

            with ckpt_path.open("w") as f:
                json.dump({"phase": phase, "result": data}, f, indent=2, default=str)
            logger.info("checkpoint_saved", phase=phase, path=str(ckpt_path))
        except Exception as e:
            logger.warning("checkpoint_save_failed", phase=phase, error=str(e))
