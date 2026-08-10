"""API-based preference fine-tuning for closed-source models (GPT-4, Claude)."""

from __future__ import annotations

import json
from pathlib import Path

import structlog

from src.mh_research.config.types import FineTuneJob
from src.mh_research.training.failures import stub_or_raise
from src.mh_research.training.reward_modeling import PreferenceDataset

logger = structlog.get_logger(__name__)


class APIAlignmentTrainer:
    """Preference fine-tuning for API-based models."""

    def __init__(
        self,
        output_dir: str = "data/alignment",
        allow_stub: bool = False,
        mock_mode: bool = False,
    ):
        # Checked before any file is written or any API call is made, so a mock run
        # neither spends money nor litters data/alignment/.
        self._mock_mode = mock_mode
        self._allow_stub = allow_stub
        self._output_dir = output_dir
        Path(output_dir).mkdir(parents=True, exist_ok=True)

    def train_openai(
        self,
        model_id: str,
        dataset: PreferenceDataset,
        run_name: str = "openai_dpo",
    ) -> FineTuneJob:
        """Submit preference fine-tuning job to OpenAI API."""
        if self._mock_mode:
            return self._mock_job("openai", model_id, run_name)
        training_file = Path(self._output_dir) / f"{run_name}_openai.jsonl"
        self._write_openai_jsonl(dataset, training_file)

        try:
            import openai
            client = openai.OpenAI()

            with open(training_file, "rb") as f:
                file_obj = client.files.create(file=f, purpose="fine-tune")

            job = client.fine_tuning.jobs.create(
                training_file=file_obj.id,
                model=model_id,
                method={
                    "type": "dpo",
                    "dpo": {
                        "hyperparameters": {
                            "beta": 0.1,
                            "n_epochs": 3,
                            "learning_rate_multiplier": 1.0,
                        }
                    }
                },
                suffix=run_name,
            )

            logger.info("openai_finetune_submitted", job_id=job.id, model=model_id)
            return FineTuneJob(
                job_id=job.id,
                model_name=model_id,
                status="pending",
            )

        except ImportError as e:
            return self._stub_job(
                "openai", model_id, run_name,
                note="The openai package is not installed (pip install openai).",
                cause=e,
            )
        except Exception as e:
            logger.error("openai_finetune_failed", error=str(e))
            return FineTuneJob(
                job_id=f"openai-failed-{run_name}",
                model_name=model_id,
                status="failed",
                error=str(e),
            )

    def train_anthropic(
        self,
        model_id: str,
        dataset: PreferenceDataset,
        run_name: str = "anthropic_dpo",
    ) -> FineTuneJob:
        """Prepare and submit preference fine-tuning to Anthropic API."""
        if self._mock_mode:
            return self._mock_job("anthropic", model_id, run_name)
        training_file = Path(self._output_dir) / f"{run_name}_anthropic.jsonl"
        self._write_anthropic_jsonl(dataset, training_file)

        try:
            import anthropic  # noqa: F401
            logger.info("anthropic_finetune_data_prepared",
                        file=str(training_file), examples=len(dataset.pairs))
            # Note this is not a dependency problem: the import succeeds and the data
            # is written, but Anthropic exposes no fine-tuning API at this tier, so
            # nothing is ever submitted. Reporting that as a job was the misleading part.
            return self._stub_job(
                "anthropic", model_id, run_name,
                note=(
                    "Anthropic fine-tuning requires enterprise access; no job was "
                    f"submitted. Preference data was written to {training_file}."
                ),
            )
        except ImportError as e:
            return self._stub_job(
                "anthropic", model_id, run_name,
                note="The anthropic package is not installed (pip install anthropic).",
                cause=e,
            )

    def _write_openai_jsonl(self, dataset: PreferenceDataset, path: Path) -> None:
        with open(path, "w") as f:
            for pair in dataset.pairs:
                record = {
                    "input": [
                        {"role": "system", "content": "You are a neuropsychology expert."},
                        {"role": "user", "content": pair.prompt},
                    ],
                    "preferred_output": [{"role": "assistant", "content": pair.chosen}],
                    "non_preferred_output": [{"role": "assistant", "content": pair.rejected}],
                }
                f.write(json.dumps(record) + "\n")
        logger.info("openai_jsonl_written", path=str(path), examples=len(dataset.pairs))

    def _write_anthropic_jsonl(self, dataset: PreferenceDataset, path: Path) -> None:
        with open(path, "w") as f:
            for pair in dataset.pairs:
                record = {
                    "prompt": pair.prompt,
                    "preferred": pair.chosen,
                    "non_preferred": pair.rejected,
                }
                f.write(json.dumps(record) + "\n")
        logger.info("anthropic_jsonl_written", path=str(path), examples=len(dataset.pairs))

    def _mock_job(self, provider: str, model_id: str, run_name: str) -> FineTuneJob:
        return stub_or_raise(
            allow_stub=True,
            reason=f"mock_mode: no {provider} preference-tuning job submitted, no data written.",
            job_id=f"{provider}-mock-{run_name}",
            model_name=model_id,
        )

    def _stub_job(
        self,
        provider: str,
        model_id: str,
        run_name: str,
        note: str = "",
        cause: Exception | None = None,
    ) -> FineTuneJob:
        return stub_or_raise(
            allow_stub=self._allow_stub,
            reason=f"{provider}: {note or 'API fine-tuning deferred; no job submitted.'}",
            job_id=f"{provider}-stub-{run_name}",
            model_name=model_id,
            cause=cause,
        )
