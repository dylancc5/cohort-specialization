"""LoRA/QLoRA PEFT fine-tuning stub for local open-source models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

from src.mh_research.config.models import LoRAConfig
from src.mh_research.config.types import FineTuneDataset, FineTuneJob

logger = structlog.get_logger(__name__)


class PEFTTrainer:
    """
    LoRA/QLoRA fine-tuning for local open-source models.

    CURRENT STATUS: STUB
    Actual training requires GPU hardware. This module logs what would happen
    and returns a dummy adapter path. Replace with real implementation when
    running on GPU-equipped hardware.

    To actually train:
    1. Ensure `pip install mh-research[training]` is done
    2. Have CUDA-capable GPU with >=16GB VRAM
    3. Set mock_mode=False in config
    4. Run: python scripts/run_training.py --phase 1 --model llama
    """

    def __init__(self, lora_config: LoRAConfig, output_dir: str = "data/adapters"):
        self._lora_config = lora_config
        self._output_dir = Path(output_dir)

    def train(
        self,
        model_id: str,
        dataset: FineTuneDataset,
        run_name: str = "peft_run",
    ) -> FineTuneJob:
        """
        STUB: Log training parameters and return dummy job.
        Real implementation: load model with BitsAndBytes quantization,
        attach LoRA adapters via PEFT, run training loop with HuggingFace Trainer.
        """
        logger.info(
            "peft_train_stub",
            model_id=model_id,
            dataset=dataset.name,
            lora_rank=self._lora_config.rank,
            num_epochs=self._lora_config.num_epochs,
            note="STUB: actual LoRA training requires GPU. See docstring.",
        )
        adapter_path = str(self._output_dir / f"{run_name}_{dataset.name}_adapter")
        return FineTuneJob(
            job_id=f"local-peft-{run_name}",
            model_name=model_id,
            status="stub",
            adapter_path=adapter_path,
        )

    def load_adapter(self, model_id: str, adapter_path: str) -> Any:
        """
        STUB: Load a previously trained LoRA adapter.
        Real: use peft.PeftModel.from_pretrained(base_model, adapter_path)
        """
        raise NotImplementedError(
            "Loading LoRA adapters requires the [training] extras and GPU hardware. "
            "Install with: pip install 'mh-research[training]'"
        )
