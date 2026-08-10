"""DPO (Direct Preference Optimization) trainer for local open-weight models.

# Status: fully implemented
"""

from __future__ import annotations

import structlog

from src.mh_research.config.models import LoRAConfig
from src.mh_research.config.types import FineTuneJob
from src.mh_research.training.failures import stub_or_raise
from src.mh_research.training.reward_modeling import PreferenceDataset

logger = structlog.get_logger(__name__)


class DPOTrainer:
    """DPO training for local models (LLaMA, Mixtral) using trl."""

    def __init__(
        self,
        lora_config: LoRAConfig,
        output_dir: str = "data/adapters/dpo",
        beta: float = 0.1,
        max_length: int = 1024,
        max_prompt_length: int = 512,
        allow_stub: bool = False,
        mock_mode: bool = False,
    ):
        # See PEFTTrainer: mock_mode skips the attempt, allow_stub only tolerates failure.
        self._mock_mode = mock_mode
        self._allow_stub = allow_stub
        self._lora_config = lora_config
        self._output_dir = output_dir
        self._beta = beta
        self._max_length = max_length
        self._max_prompt_length = max_prompt_length

    def train(
        self,
        model_id: str,
        dataset: PreferenceDataset,
        run_name: str = "dpo_run",
    ) -> FineTuneJob:
        """
        Run DPO training on a local model.

        Requires GPU + pip install mh-research[training].
        Falls back to stub mode if torch/trl not available.
        """
        adapter_path = f"{self._output_dir}/{run_name}_{model_id.split('/')[-1]}"

        if self._mock_mode:
            return stub_or_raise(
                allow_stub=True,
                reason="mock_mode: DPO training skipped, no weights loaded or trained.",
                job_id=f"dpo-stub-{run_name}",
                model_name=model_id,
                adapter_path=adapter_path,
            )

        try:
            return self._run_dpo(model_id, dataset, adapter_path, run_name)
        except ImportError as e:
            return stub_or_raise(
                allow_stub=self._allow_stub,
                reason=(
                    f"DPO training requires the training extra: {e}. "
                    "Install mh-research[training], or pass allow_stub=True to accept "
                    "a run that trains nothing."
                ),
                job_id=f"dpo-stub-{run_name}",
                model_name=model_id,
                adapter_path=adapter_path,
                cause=e,
            )
        except Exception as e:
            logger.warning("dpo_training_error", error=str(e),
                           note="DPO training failed. Returning failed job.")
            return FineTuneJob(
                job_id=f"dpo-failed-{run_name}",
                model_name=model_id,
                status="failed",
                adapter_path=adapter_path,
                error=str(e),
            )

    def _run_dpo(self, model_id: str, dataset: PreferenceDataset,
                 adapter_path: str, run_name: str) -> FineTuneJob:
        """Actual DPO training implementation."""
        import torch
        from datasets import Dataset
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from trl import DPOConfig, DPOTrainer as TRLDPOTrainer

        logger.info("dpo_training_start", model=model_id, examples=len(dataset.pairs))

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

        peft_config = LoraConfig(
            r=self._lora_config.rank,
            lora_alpha=self._lora_config.alpha,
            lora_dropout=self._lora_config.dropout,
            bias=self._lora_config.bias,
            task_type=self._lora_config.task_type,
            target_modules=self._lora_config.target_modules,
        )

        dpo_data = dataset.to_dpo_format()
        train_dataset = Dataset.from_list(dpo_data)

        training_args = DPOConfig(
            output_dir=adapter_path,
            num_train_epochs=self._lora_config.num_epochs,
            per_device_train_batch_size=self._lora_config.batch_size,
            gradient_accumulation_steps=self._lora_config.gradient_accumulation_steps,
            learning_rate=self._lora_config.learning_rate,
            beta=self._beta,
            max_length=self._max_length,
            max_prompt_length=self._max_prompt_length,
            logging_steps=10,
            save_steps=100,
            warmup_ratio=0.05,
            lr_scheduler_type="cosine",
            bf16=torch.cuda.is_available(),
            run_name=run_name,
        )

        trainer = TRLDPOTrainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            tokenizer=tokenizer,
            peft_config=peft_config,
        )

        trainer.train()
        trainer.save_model(adapter_path)

        logger.info("dpo_training_complete", model=model_id, adapter_path=adapter_path)

        return FineTuneJob(
            job_id=f"dpo-{run_name}",
            model_name=model_id,
            status="succeeded",
            adapter_path=adapter_path,
        )
