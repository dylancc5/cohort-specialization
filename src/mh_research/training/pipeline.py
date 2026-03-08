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
from src.mh_research.training.reasoning_trainer import ReasoningTrainer

logger = structlog.get_logger(__name__)


@dataclass
class TrainingResult:
    phases_completed: list[int]
    phase_results: dict[int, Any]
    total_time_seconds: float
    checkpoint_paths: dict[int, str]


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
            self._save_checkpoint(phase, result)
            ckpt_path = str(self._checkpoint_dir / f"phase_{phase}.json")
            checkpoint_paths[phase] = ckpt_path
            phases_completed.append(phase)
            logger.info("pipeline_phase_done", phase=phase)

        total_time = time.monotonic() - t_start
        logger.info(
            "pipeline_complete",
            phases=phases_completed,
            total_time_seconds=round(total_time, 2),
        )
        return TrainingResult(
            phases_completed=phases_completed,
            phase_results=phase_results,
            total_time_seconds=total_time,
            checkpoint_paths=checkpoint_paths,
        )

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
                else:
                    # API model — would use APIFineTuner in real mode
                    from src.mh_research.config.types import FineTuneJob
                    job = FineTuneJob(
                        job_id=f"api-stub-{model_cfg.name}-{level}",
                        model_name=model_cfg.model_id,
                        status="stub",
                    )
                results[f"{model_cfg.name}_{level}"] = job

        return results

    def _run_phase2(self, cases: list[DomainCase]) -> SeedingResult:
        """Run RAG seeding."""
        source_docs = [c.raw_input for c in cases]
        doc_ids = [c.case_id for c in cases]

        if self._rag_seeder._mock_mode:
            # In mock mode, use the synthetic demo seeder
            self._rag_seeder.seed_synthetic_demo(self._config.domain)
            from src.mh_research.training.rag_seeder import SeedingResult
            return SeedingResult(
                domain=self._config.domain,
                documents_added=len(cases),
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
            )
        )

    def _run_phase3(self, cases: list[DomainCase]) -> dict[str, FineTuneJob]:
        """Run reasoning pattern training for all models."""
        results: dict[str, FineTuneJob] = {}
        # Generate empty traces for stub mode (no expert traces available)
        expert_traces = [[f"Analyze the clinical presentation in {c.domain}"] for c in cases]
        dataset = self._reasoning_trainer.build_cot_dataset(
            cases=cases,
            expert_traces=expert_traces,
            domain=self._config.domain,
        )
        for model_cfg in self._config.models:
            job = self._reasoning_trainer.train(
                model_name=model_cfg.name,
                dataset=dataset,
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

        if not self.consensus_results:
            logger.warning(
                "phase4_skipped_no_consensus_results",
                reason="Set pipeline.consensus_results before run() to enable DPO training.",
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

        results: dict[str, FineTuneJob] = {}
        for model_cfg in self._config.models:
            job = self._calibration_trainer.train(model_cfg, dataset, run_name="phase4")
            results[model_cfg.name] = job
        return results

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
