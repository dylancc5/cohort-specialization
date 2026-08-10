"""Phase 3: Reasoning pattern training on expert CoT traces."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from src.mh_research.training.failures import stub_or_raise
from src.mh_research.config.types import DomainCase, FineTuneDataset, FineTuneJob
from src.mh_research.training.api_finetuner import APIFineTuner
from src.mh_research.training.peft_trainer import PEFTTrainer

logger = structlog.get_logger(__name__)


class ReasoningTrainer:
    """
    Phase 3: Train agents on expert reasoning traces using CoT prompting.

    Full flow (partially stubbed):
    1. Construct CoT dataset from expert reasoning traces
    2. Format as fine-tuning examples (prompt: case, completion: step-by-step reasoning)
    3. Pass to PEFTTrainer (local) or APIFineTuner (API models)
    4. STUB: actual training deferred

    The dataset construction is implemented; the training call is stubbed.
    """

    def __init__(
        self,
        peft_trainer: PEFTTrainer,
        api_finetuner: APIFineTuner,
        allow_stub: bool = False,
        mock_mode: bool = False,
    ):
        self._peft_trainer = peft_trainer
        self._api_finetuner = api_finetuner
        self._allow_stub = allow_stub
        # Skips the attempt entirely; otherwise a mock run submits a real OpenAI
        # fine-tuning job or downloads weights for local PEFT.
        self._mock_mode = mock_mode

    def build_cot_dataset(
        self,
        cases: list[DomainCase],
        expert_traces: list[list[str]],
        domain: str,
    ) -> FineTuneDataset:
        """
        Build a fine-tuning dataset from expert reasoning traces.
        Format: {"prompt": case_text, "completion": step_by_step_reasoning}
        """
        if len(cases) != len(expert_traces):
            raise ValueError(
                f"cases ({len(cases)}) and expert_traces ({len(expert_traces)}) must have equal length"
            )

        examples = []
        for case, trace in zip(cases, expert_traces):
            if not trace:
                continue
            prompt = (
                f"Domain: {case.domain}\n"
                f"Case ID: {case.case_id}\n\n"
                f"{case.raw_input}"
            )
            # Format trace as numbered steps
            steps = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trace))
            completion = f"Let me reason through this step by step:\n\n{steps}"
            examples.append({"prompt": prompt, "completion": completion})

        dataset = FineTuneDataset(
            name=f"cot_{domain}_{len(examples)}ex",
            examples=examples,
            domain=domain,
        )
        logger.info("cot_dataset_built", domain=domain, examples=len(examples))
        return dataset

    def train(self, model_name: str, dataset: FineTuneDataset) -> FineTuneJob:
        """
        Train on CoT reasoning traces.

        Routes to PEFTTrainer for local models (llama/mixtral),
        APIFineTuner for API models. Falls back to stub on ImportError.
        """
        if self._mock_mode:
            # The dataset is still written -- that is the artefact worth keeping.
            self._save_dataset(dataset)
            return stub_or_raise(
                allow_stub=True,
                reason="mock_mode: CoT training skipped; dataset saved, no job submitted.",
                job_id=f"cot-{model_name}",
                model_name=model_name,
            )
        try:
            if any(x in model_name.lower() for x in ("llama", "mixtral")):
                logger.info("reasoning_train_local", model=model_name, examples=len(dataset.examples))
                return self._peft_trainer.train(
                    model_name, dataset, run_name=f"cot_{model_name}"
                )
            else:
                logger.info("reasoning_train_api", model=model_name, examples=len(dataset.examples))
                return self._api_finetuner.fine_tune_openai(dataset, base_model=model_name)
        except ImportError as e:
            # Dataset is still written -- it is the expensive artefact and is valid
            # regardless of whether the training call could run.
            self._save_dataset(dataset)
            return stub_or_raise(
                allow_stub=self._allow_stub,
                reason=(
                    f"CoT training requires the training extra or openai: {e}. "
                    "The dataset was saved; install the dependency and re-run, or pass "
                    "allow_stub=True to accept a run that trains nothing."
                ),
                job_id=f"cot-{model_name}",
                model_name=model_name,
                cause=e,
            )
        except Exception as e:
            logger.warning("reasoning_train_error", error=str(e), note="Training failed.")
            self._save_dataset(dataset)
            return FineTuneJob(
                job_id=f"cot-{model_name}",
                model_name=model_name,
                status="failed",
                error=str(e),
            )

    def _save_dataset(self, dataset: FineTuneDataset, output_dir: str = "data/training") -> None:
        """Save the CoT dataset as JSONL for future use."""
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        file_path = out_path / f"{dataset.name}.jsonl"
        with file_path.open("w") as f:
            for ex in dataset.examples:
                f.write(json.dumps(ex) + "\n")
        logger.info("cot_dataset_saved", path=str(file_path), examples=len(dataset.examples))
