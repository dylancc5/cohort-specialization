"""Google Gemini client via LiteLLM."""

from __future__ import annotations

import json
import os
import time
from typing import TYPE_CHECKING

import structlog

from src.mh_research.config.types import ChatMessage, FineTuneDataset, FineTuneJob, LLMResponse
from src.mh_research.models.base import BaseLLMClient

if TYPE_CHECKING:
    from src.mh_research.config.models import ModelConfig

log = structlog.get_logger()


class GeminiClient(BaseLLMClient):
    """Google Gemini client via LiteLLM."""

    def __init__(self, model_config: "ModelConfig"):
        super().__init__(model_config)
        import os
        if not os.environ.get("GOOGLE_API_KEY") and not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "GOOGLE_API_KEY or GEMINI_API_KEY environment variable is not set. "
                "Set it with: export GOOGLE_API_KEY=AIza... "
                "Or run with mock_mode=True to skip API calls."
            )

    async def complete(
        self,
        messages: list[ChatMessage],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        import litellm
        start = time.time()
        # LiteLLM requires "gemini/" prefix
        model_id = self.model_config.model_id
        if not model_id.startswith("gemini/"):
            model_id = f"gemini/{model_id}"
        resp = await litellm.acompletion(
            model=model_id,
            messages=[{"role": m.role, "content": m.content} for m in messages],
            temperature=temperature if temperature is not None else self.model_config.temperature,
            max_tokens=max_tokens or self.model_config.max_tokens,
        )
        latency = (time.time() - start) * 1000
        log.info("gemini_complete", model=model_id, latency_ms=round(latency, 1))
        return LLMResponse(
            content=resp.choices[0].message.content,
            model=self.model_config.model_id,
            usage={
                "prompt_tokens": resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens,
            },
            latency_ms=latency,
        )

    async def fine_tune(self, dataset: FineTuneDataset) -> FineTuneJob:
        try:
            import vertexai
            from vertexai.tuning import sft
            project = os.environ.get("GOOGLE_CLOUD_PROJECT")
            location = os.environ.get("GOOGLE_CLOUD_LOCATION", "us-central1")
            if not project:
                raise RuntimeError("GOOGLE_CLOUD_PROJECT not set")
            vertexai.init(project=project, location=location)
            await self._upload_dataset_to_gcs(dataset, project)
            tuning_job = sft.train(
                source_model=self.model_config.model_id,
                train_dataset=f"gs://{project}-mh-research/training/{dataset.name}.jsonl",
            )
            return FineTuneJob(
                job_id=tuning_job.resource_name,
                model_name=self.model_config.model_id,
                status="running",
            )
        except ImportError:
            log.warning("vertexai_not_installed", note="pip install google-cloud-aiplatform")
            return FineTuneJob(job_id="gemini-stub", model_name=self.model_config.model_id, status="stub")
        except Exception as e:
            log.warning("gemini_finetune_error", error=str(e))
            return FineTuneJob(
                job_id="gemini-failed",
                model_name=self.model_config.model_id,
                status="failed",
                error=str(e),
            )

    async def _upload_dataset_to_gcs(self, dataset: FineTuneDataset, project: str) -> str:
        """Convert dataset to JSONL and upload to GCS. Returns the GCS URI."""
        try:
            from google.cloud import storage
        except ImportError:
            log.warning("gcs_not_installed", note="pip install google-cloud-storage")
            return f"gs://{project}-mh-research/training/{dataset.name}.jsonl"

        jsonl = "\n".join(json.dumps(ex) for ex in dataset.examples)
        blob_path = f"training/{dataset.name}.jsonl"
        bucket_name = f"{project}-mh-research"
        try:
            client = storage.Client(project=project)
            bucket = client.bucket(bucket_name)
            blob = bucket.blob(blob_path)
            blob.upload_from_string(jsonl, content_type="application/jsonl")
            gcs_uri = f"gs://{bucket_name}/{blob_path}"
            log.info("gcs_dataset_uploaded", uri=gcs_uri, examples=len(dataset.examples))
            return gcs_uri
        except Exception as e:
            log.warning("gcs_upload_failed", error=str(e))
            return f"gs://{bucket_name}/{blob_path}"
