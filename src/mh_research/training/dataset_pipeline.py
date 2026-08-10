"""Orchestrates synthetic dataset generation: case gen → pipeline debate → SFT + DPO output.

Flow per case:
  1. SyntheticCaseGenerator.generate_case() → (DomainCase, expert_trace)
  2. PipelineRunner.run(case) → PipelineOutput (full 5-agent debate + consensus)
  3. Extract winning reasoning_trace from consensus.final_draft (fallback: expert_trace)
  4. RewardExtractor.extract_from_result() → PreferencePair list (DPO)
  5. ReasoningTrainer.build_cot_dataset() → FineTuneDataset (SFT)
  6. Write synthetic_cot_<timestamp>.jsonl + synthetic_dpo_<timestamp>.jsonl
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import structlog

from src.mh_research.config.types import ConsensusResult, DomainCase, PipelineOutput
from src.mh_research.orchestration.pipeline_runner import PipelineRunner
from src.mh_research.training.reasoning_trainer import ReasoningTrainer
from src.mh_research.training.reward_modeling import PreferencePair, RewardExtractor
from src.mh_research.training.synthetic_case_generator import SyntheticCaseGenerator

logger = structlog.get_logger(__name__)


@dataclass
class DatasetStats:
    """Summary statistics for a completed dataset generation run."""
    cases_requested: int = 0
    cases_succeeded: int = 0
    cases_skipped: int = 0  # pipeline errors / empty reports
    sft_examples: int = 0
    dpo_pairs: int = 0
    sft_path: str = ""
    dpo_path: str = ""
    total_tokens: int = 0
    elapsed_ms: float = 0.0
    trace_fallback_count: int = 0  # cases where we fell back to DeepSeek trace


class DatasetPipeline:
    """
    Wires SyntheticCaseGenerator → PipelineRunner → RewardExtractor → ReasoningTrainer
    to produce SFT and DPO datasets for Phase 3 reasoning training.
    """

    def __init__(
        self,
        pipeline_runner: PipelineRunner,
        generator: SyntheticCaseGenerator,
        reward_extractor: RewardExtractor,
        trainer: ReasoningTrainer,
        domain: str = "neuropsychology",
        concurrency: int = 3,
    ) -> None:
        self._runner = pipeline_runner
        self._generator = generator
        self._reward = reward_extractor
        self._trainer = trainer
        self._domain = domain
        self._concurrency = concurrency  # max parallel pipeline runs

    async def run(
        self,
        n_cases: int,
        output_dir: Path,
        difficulty_mix: dict[str, float] | None = None,
    ) -> DatasetStats:
        """Generate n_cases synthetic cases and write SFT + DPO datasets to output_dir."""
        import time
        start = time.monotonic()

        output_dir.mkdir(parents=True, exist_ok=True)
        stats = DatasetStats(cases_requested=n_cases)

        logger.info("dataset_pipeline_start", n_cases=n_cases, domain=self._domain)

        # Step 1: Generate all cases from DeepSeek
        generated = await self._generator.generate_batch(n_cases, difficulty_mix)
        logger.info("cases_generated", count=len(generated))

        # Step 2: Run each case through the full pipeline (bounded concurrency)
        sem = asyncio.Semaphore(self._concurrency)
        pipeline_results = await asyncio.gather(
            *[self._run_case_with_sem(sem, case, trace) for case, trace in generated],
            return_exceptions=True,
        )

        # Step 3: Collect valid results
        valid_cases: list[DomainCase] = []
        valid_traces: list[list[str]] = []
        all_consensus: list[ConsensusResult] = []
        all_pairs: list[PreferencePair] = []

        for i, result in enumerate(pipeline_results):
            if isinstance(result, Exception):
                logger.warning("pipeline_run_failed", index=i, error=str(result))
                stats.cases_skipped += 1
                continue

            case, expert_trace, output = result

            # Skip only if consensus produced no usable content
            if not output.consensus.final_draft.content:
                logger.warning("empty_final_draft", case_id=case.case_id)
                stats.cases_skipped += 1
                continue

            # Prefer debate winner's trace; fall back to DeepSeek's own CoT
            winning_trace = output.consensus.final_draft.reasoning_trace
            if not winning_trace:
                winning_trace = expert_trace
                stats.trace_fallback_count += 1

            valid_cases.append(case)
            valid_traces.append(winning_trace)
            all_consensus.append(output.consensus)
            stats.total_tokens += output.total_tokens
            stats.cases_succeeded += 1

            # round_history now rides on ConsensusResult, so _round_evolution -- one of
            # the three pair sources -- can actually fire. It was permanently disabled.
            pairs = self._reward.extract_from_result(
                case, output.consensus, round_history=output.consensus.round_history
            )
            all_pairs.extend(pairs)

        logger.info(
            "pipeline_runs_complete",
            succeeded=stats.cases_succeeded,
            skipped=stats.cases_skipped,
            dpo_pairs=len(all_pairs),
        )

        # Step 4: Build SFT dataset
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        sft_dataset = self._trainer.build_cot_dataset(valid_cases, valid_traces, self._domain)
        stats.sft_examples = len(sft_dataset.examples)

        sft_path = output_dir / f"synthetic_cot_{timestamp}.jsonl"
        self._write_jsonl(sft_path, sft_dataset.examples)
        stats.sft_path = str(sft_path)

        # Step 5: Write DPO pairs
        dpo_records = [
            {
                "prompt": p.prompt,
                "chosen": p.chosen,
                "rejected": p.rejected,
                "chosen_score": p.chosen_score,
                "rejected_score": p.rejected_score,
                "source": p.source,
                "case_id": p.case_id,
            }
            for p in all_pairs
            # Per-source validity. A blanket chosen_score > rejected_score compared
            # cohort agreement against individual confidence for consensus_vs_minority
            # and discarded every pair, which is why the DPO files were always empty.
            if p.is_usable()
        ]
        dpo_path = output_dir / f"synthetic_dpo_{timestamp}.jsonl"
        self._write_jsonl(dpo_path, dpo_records)
        stats.dpo_pairs = len(dpo_records)
        stats.dpo_path = str(dpo_path)

        stats.elapsed_ms = (time.monotonic() - start) * 1000
        logger.info(
            "dataset_pipeline_complete",
            sft_examples=stats.sft_examples,
            dpo_pairs=stats.dpo_pairs,
            trace_fallbacks=stats.trace_fallback_count,
            elapsed_ms=round(stats.elapsed_ms),
        )
        return stats

    async def _run_case_with_sem(
        self,
        sem: asyncio.Semaphore,
        case: DomainCase,
        expert_trace: list[str],
    ) -> tuple[DomainCase, list[str], PipelineOutput]:
        async with sem:
            output = await self._runner.run(case)
            return case, expert_trace, output

    @staticmethod
    def _write_jsonl(path: Path, records: list[dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for record in records:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info("jsonl_written", path=str(path), records=len(records))
