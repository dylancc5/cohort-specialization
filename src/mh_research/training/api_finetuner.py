"""Fine-tuning via provider APIs (OpenAI, Anthropic stub, Vertex stub)."""

from __future__ import annotations

import io
import json

import structlog

from src.mh_research.config.types import FineTuneDataset, FineTuneJob
from src.mh_research.training.failures import stub_or_raise

logger = structlog.get_logger(__name__)


class APIFineTuner:
    """Fine-tuning via provider APIs.

    These submit real, billable jobs. mock_mode short-circuits before the API call so
    a simulated run cannot spend money -- without it, `run_training.py --mock` submits
    one paid job per curriculum level in phase 1 plus one in phase 4 as soon as
    OPENAI_API_KEY is set.
    """

    def __init__(self, mock_mode: bool = False):
        self._mock_mode = mock_mode

    def fine_tune_openai(
        self,
        dataset: FineTuneDataset,
        base_model: str = "gpt-3.5-turbo",
        suffix: str = "mh-research",
    ) -> FineTuneJob:
        """
        Submit a fine-tuning job to OpenAI.
        1. Format dataset as JSONL ({"messages": [...]})
        2. Upload via openai.files.create
        3. Start job via openai.fine_tuning.jobs.create
        4. Return FineTuneJob with job_id and status="pending"
        """
        if self._mock_mode:
            return stub_or_raise(
                allow_stub=True,
                reason=(
                    "mock_mode: no OpenAI fine-tuning job submitted (this call is billable)."
                ),
                job_id=f"openai-mock-{dataset.name}",
                model_name=base_model,
            )

        import openai

        # Format as JSONL chat format
        jsonl_lines = []
        for ex in dataset.examples:
            messages = [
                {"role": "user", "content": ex["prompt"]},
                {"role": "assistant", "content": ex["completion"]},
            ]
            jsonl_lines.append(json.dumps({"messages": messages}))
        jsonl_bytes = "\n".join(jsonl_lines).encode("utf-8")

        # Upload file
        file_obj = io.BytesIO(jsonl_bytes)
        file_obj.name = f"{dataset.name}.jsonl"
        upload_response = openai.files.create(file=file_obj, purpose="fine-tune")
        file_id = upload_response.id
        logger.info("openai_file_uploaded", file_id=file_id, dataset=dataset.name)

        # Start fine-tuning job
        job = openai.fine_tuning.jobs.create(
            training_file=file_id,
            model=base_model,
            suffix=suffix,
        )
        logger.info("openai_finetune_started", job_id=job.id, model=base_model)
        return FineTuneJob(job_id=job.id, model_name=base_model, status="pending")

    def fine_tune_anthropic(self, dataset: FineTuneDataset) -> FineTuneJob:
        """STUB: Anthropic fine-tuning not yet generally available."""
        raise NotImplementedError(
            "Anthropic model customization is not yet generally available. "
            "Check https://docs.anthropic.com for current status."
        )

    def fine_tune_vertex(self, dataset: FineTuneDataset) -> FineTuneJob:
        """STUB: Vertex AI Gemini fine-tuning requires Vertex SDK setup."""
        raise NotImplementedError(
            "Vertex AI fine-tuning requires the google-cloud-aiplatform SDK. "
            "See configs/models/gemini.yaml for setup instructions."
        )

    def check_job_status(self, job_id: str) -> FineTuneJob:
        """Poll an OpenAI fine-tuning job for status update."""
        import openai

        job = openai.fine_tuning.jobs.retrieve(job_id)
        return FineTuneJob(
            job_id=job.id,
            model_name=job.fine_tuned_model or "pending",
            status=job.status,
        )
