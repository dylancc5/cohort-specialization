"""Phase 4: Collaborative calibration training — routes to DPO or API alignment.

# Status: fully implemented
"""

from __future__ import annotations

from typing import Any

import structlog

from src.mh_research.config.models import LoRAConfig, ModelConfig
from src.mh_research.training.failures import stub_or_raise
from src.mh_research.config.types import DomainCase, FineTuneJob
from src.mh_research.training.reward_modeling import PreferenceDataset, PreferencePair, RewardExtractor
from src.mh_research.training.dpo_trainer import DPOTrainer
from src.mh_research.training.api_alignment import APIAlignmentTrainer

logger = structlog.get_logger(__name__)


class CalibrationTrainer:
    """Phase 4: Train agents on consensus calibration using debate transcripts."""

    def __init__(
        self,
        lora_config: LoRAConfig | None = None,
        dpo_beta: float = 0.1,
        output_dir: str = "data/adapters/dpo",
        allow_stub: bool = False,
        mock_mode: bool = False,
    ):
        self._allow_stub = allow_stub
        self._mock_mode = mock_mode
        self._reward_extractor = RewardExtractor()
        self._dpo_trainer = DPOTrainer(
            lora_config=lora_config or LoRAConfig(),
            output_dir=output_dir,
            beta=dpo_beta,
            allow_stub=allow_stub,
            mock_mode=mock_mode,
        )
        self._api_trainer = APIAlignmentTrainer(allow_stub=allow_stub, mock_mode=mock_mode)

    def generate_calibration_data(
        self,
        cases: list[DomainCase],
        consensus_engine: Any,
    ) -> list[dict]:
        """Run consensus engine on cases, extract preference pairs."""
        calibration_data = []
        for case in cases:
            try:
                result = consensus_engine.run(case)
                prompt = f"Domain: {case.domain}\nCase: {case.raw_input}"
                chosen = getattr(result, "final_draft", None)
                chosen_text = getattr(chosen, "content", str(chosen)) if chosen else ""
                rejected_text = ""
                votes = getattr(result, "all_votes", [])
                if votes:
                    sorted_votes = sorted(votes, key=lambda v: getattr(v, "confidence", 0))
                    rejected_text = getattr(sorted_votes[0], "position", "")
                calibration_data.append({
                    "case_id": case.case_id,
                    "prompt": prompt,
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                })
            except Exception as e:
                logger.warning("calibration_case_failed", case_id=case.case_id, error=str(e))
        logger.info("calibration_data_generated", cases=len(cases), examples=len(calibration_data))
        return calibration_data

    def generate_preference_dataset(
        self,
        cases: list[DomainCase],
        results: list[Any],
        round_histories: list[list[dict]] | None = None,
        domain: str = "neuropsychology",
    ) -> PreferenceDataset:
        """Generate rich preference dataset using RewardExtractor."""
        return self._reward_extractor.build_dataset(cases, results, round_histories, domain)

    def train(
        self,
        model_config: ModelConfig | str,
        dataset: PreferenceDataset | list[dict] | None = None,
        run_name: str = "calibration",
        # Legacy support for old (model_name, calibration_data) signature
        calibration_data: list[dict] | None = None,
        model_name: str | None = None,
    ) -> FineTuneJob:
        """Route to appropriate trainer based on model provider.

        Supports two call signatures:
        - New: train(model_config: ModelConfig, dataset: PreferenceDataset)
        - Legacy: train(model_name: str, calibration_data: list[dict])
        """
        # Handle legacy call signature from training pipeline
        if isinstance(model_config, str):
            model_name_str = model_config
            # This path returned a stub UNCONDITIONALLY -- not on a missing dependency,
            # simply because it was handed a model name instead of a ModelConfig. It is
            # also the path TrainingPipeline actually calls, so phase 3 calibration
            # never trained anything and always reported a job object anyway.
            return stub_or_raise(
                allow_stub=self._allow_stub,
                reason=(
                    f"Calibration was called with a model name ({model_name_str!r}) "
                    "rather than a ModelConfig, so there is no provider to route to. "
                    "Pass the ModelConfig for this model."
                ),
                job_id=f"calib-{model_name_str}",
                model_name=model_name_str,
            )

        # New path: ModelConfig + PreferenceDataset
        if dataset is None:
            dataset = PreferenceDataset()

        # Wrap raw list[dict] in PreferenceDataset if needed
        if isinstance(dataset, list):
            pairs = [
                PreferencePair(
                    case_id=d.get("case_id", ""),
                    prompt=d.get("prompt", ""),
                    chosen=d.get("chosen", ""),
                    rejected=d.get("rejected", ""),
                    chosen_score=1.0,
                    rejected_score=0.0,
                    source="calibration_data",
                )
                for d in dataset
                if d.get("chosen") and d.get("rejected")
            ]
            dataset = PreferenceDataset(pairs=pairs)

        provider = model_config.provider
        model_id = model_config.model_id

        if provider == "local":
            agent_dataset = dataset.filter_by_agent(model_config.name)
            if not agent_dataset.pairs:
                agent_dataset = dataset
            return self._dpo_trainer.train(
                model_id, agent_dataset, run_name=f"{run_name}_{model_config.name}"
            )
        elif provider == "openai":
            return self._api_trainer.train_openai(
                model_id, dataset, run_name=f"{run_name}_{model_config.name}"
            )
        elif provider == "anthropic":
            return self._api_trainer.train_anthropic(
                model_id, dataset, run_name=f"{run_name}_{model_config.name}"
            )
        else:
            return stub_or_raise(
                allow_stub=self._allow_stub,
                reason=(
                    f"No calibration trainer for provider {provider!r} "
                    f"(model {model_config.name}). Supported: openai, anthropic."
                ),
                job_id=f"unsupported-{model_config.name}",
                model_name=model_config.name,
            )
