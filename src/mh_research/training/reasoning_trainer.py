"""Phase 3: Reasoning pattern training on expert CoT traces."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from src.mh_research.training.failures import TrainingUnavailableError, stub_or_raise
from src.mh_research.config.types import DomainCase, FineTuneDataset, FineTuneJob
from src.mh_research.training.api_finetuner import APIFineTuner
from src.mh_research.training.peft_trainer import PEFTTrainer

#: Providers whose training runs on this machine and bills nobody.
_LOCAL_PROVIDERS = frozenset({"local", "mlx", "vllm", "huggingface", "hf"})

#: Last-resort hints for callers that pass no provider. Deliberately narrow: guessing
#: wrong in the permissive direction costs money, so anything unrecognised raises.
_LOCAL_NAME_HINTS = ("llama", "mixtral", "mlx-community/", "mistral", "qwen/", "phi-")


def _is_local(provider: str, model_name: str) -> bool:
    """Whether training this model runs on-device.

    Provider is authoritative. The name is consulted only when no provider was given,
    and only to recognise local models -- never to conclude that something is a paid
    API model, because that conclusion is the one that spends money.
    """
    if provider:
        return provider.lower() in _LOCAL_PROVIDERS
    lowered = model_name.lower()
    return any(hint in lowered for hint in _LOCAL_NAME_HINTS)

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

    def train(
        self,
        model_name: str,
        dataset: FineTuneDataset,
        provider: str = "",
        allow_api_spend: bool = False,
    ) -> FineTuneJob:
        """
        Train on CoT reasoning traces.

        Routing used to be a substring test on the model *name*: anything not containing
        "llama" or "mixtral" fell through to ``fine_tune_openai`` -- so a local MLX model
        named, say, ``mlx-community/Mistral-7B`` silently submitted a **paid OpenAI
        fine-tuning job**. Fine-tuning jobs are neither cheap nor interruptible, and the
        name of a model is not evidence about who bills for it.

        Routing is now keyed on ``provider``, and the paid branch additionally requires
        ``allow_api_spend=True``. A caller that has not said it is willing to spend money
        gets an exception rather than an invoice.

        ``provider`` defaults to "" for backwards compatibility; an unrecognised provider
        is treated as local-capable only if the name looks local, and otherwise raises.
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
        local = _is_local(provider, model_name)

        # Checked OUTSIDE the try: the generic `except Exception` below would otherwise
        # catch this and return status="failed", turning a deliberate refusal to spend
        # money into just another silent failure the caller has to notice.
        if not local and not allow_api_spend:
            self._save_dataset(dataset)
            raise TrainingUnavailableError(
                f"Refusing to submit a paid fine-tuning job for {model_name!r} "
                f"(provider={provider or 'unknown'!r}) without allow_api_spend=True. "
                f"The dataset was saved. Pass allow_api_spend=True if you intend to "
                f"spend money, or set provider='local' to train on-device."
            )

        try:
            if local:
                logger.info("reasoning_train_local", model=model_name, examples=len(dataset.examples))
                return self._peft_trainer.train(
                    model_name, dataset, run_name=f"cot_{model_name}"
                )

            logger.warning(
                "reasoning_train_api_billable",
                model=model_name,
                provider=provider,
                examples=len(dataset.examples),
                note="Submitting a PAID fine-tuning job.",
            )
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
