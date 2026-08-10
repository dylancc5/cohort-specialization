"""LoRA/QLoRA PEFT fine-tuning for local open-source models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog

from src.mh_research.config.models import LoRAConfig
from src.mh_research.config.types import FineTuneDataset, FineTuneJob
from src.mh_research.training.failures import stub_or_raise

logger = structlog.get_logger(__name__)


class PEFTTrainer:
    """
    LoRA/QLoRA fine-tuning for local open-source models.

    Requires GPU hardware and pip install mh-research[training].
    Falls back to stub mode if training deps not installed.
    """

    def __init__(
        self,
        lora_config: LoRAConfig,
        output_dir: str = "data/adapters",
        allow_stub: bool = False,
        mock_mode: bool = False,
    ):
        # Distinct from allow_stub: mock_mode skips the training attempt entirely.
        # Without it, a "mock" run with torch+peft installed downloads real weights and
        # actually trains, because train() only falls back to a stub on ImportError.
        self._mock_mode = mock_mode
        self._lora_config = lora_config
        self._output_dir = Path(output_dir)
        # Default False: a missing training dependency raises rather than silently
        # producing a job object that reports success having trained nothing.
        self._allow_stub = allow_stub

    def train(
        self,
        model_id: str,
        dataset: FineTuneDataset,
        run_name: str = "peft_run",
        init_adapter_path: str | None = None,
    ) -> FineTuneJob:
        """
        Run LoRA fine-tuning on a local model.

        init_adapter_path: optional path to a previously trained adapter to use as initialization
        (used by knowledge_strategy="shared" and "hybrid" for teacher-student distillation).

        Requires GPU + pip install mh-research[training].
        Falls back to stub mode if torch/peft not available.
        """
        adapter_path = str(self._output_dir / f"{run_name}_{dataset.name}_adapter")
        if self._mock_mode:
            return stub_or_raise(
                allow_stub=True,
                reason="mock_mode: PEFT training skipped, no weights loaded or trained.",
                job_id=f"local-peft-{run_name}",
                model_name=model_id,
                adapter_path=adapter_path,
            )
        try:
            return self._run_train(model_id, dataset, adapter_path, run_name, init_adapter_path)
        except ImportError as e:
            return stub_or_raise(
                allow_stub=self._allow_stub,
                reason=(
                    f"PEFT training requires the training extra: {e}. "
                    "Install mh-research[training], or pass allow_stub=True to accept "
                    "a run that trains nothing."
                ),
                job_id=f"local-peft-{run_name}",
                model_name=model_id,
                adapter_path=adapter_path,
                cause=e,
            )
        except Exception as e:
            logger.warning("peft_training_error", error=str(e), note="PEFT training failed.")
            return FineTuneJob(
                job_id=f"local-peft-{run_name}",
                model_name=model_id,
                status="failed",
                adapter_path=adapter_path,
                error=str(e),
            )

    def _run_train(
        self,
        model_id: str,
        dataset: FineTuneDataset,
        adapter_path: str,
        run_name: str,
        init_adapter_path: str | None = None,
    ) -> FineTuneJob:
        """Actual LoRA training implementation."""
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

        logger.info(
            "peft_training_start",
            model=model_id,
            examples=len(dataset.examples),
            init_adapter=init_adapter_path,
        )

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )

        if init_adapter_path:
            # Initialize from a previous adapter (teacher-student / hybrid strategy)
            model = PeftModel.from_pretrained(model, init_adapter_path, is_trainable=True)
            logger.info("peft_init_from_adapter", adapter=init_adapter_path)
        else:
            peft_config = LoraConfig(
                r=self._lora_config.rank,
                lora_alpha=self._lora_config.alpha,
                lora_dropout=self._lora_config.dropout,
                bias=self._lora_config.bias,
                task_type=TaskType.CAUSAL_LM,
                target_modules=self._lora_config.target_modules,
            )
            model = get_peft_model(model, peft_config)

        hf_dataset = Dataset.from_list(dataset.examples)

        def tokenize(batch):
            combined = [p + c for p, c in zip(batch["prompt"], batch["completion"])]
            return tokenizer(combined, truncation=True, max_length=1024, padding="max_length")

        hf_dataset = hf_dataset.map(tokenize, batched=True)

        args = TrainingArguments(
            output_dir=adapter_path,
            num_train_epochs=self._lora_config.num_epochs,
            per_device_train_batch_size=self._lora_config.batch_size,
            gradient_accumulation_steps=self._lora_config.gradient_accumulation_steps,
            learning_rate=self._lora_config.learning_rate,
            bf16=torch.cuda.is_available(),
            logging_steps=10,
            save_steps=100,
            run_name=run_name,
        )
        trainer = Trainer(model=model, args=args, train_dataset=hf_dataset)
        trainer.train()
        model.save_pretrained(adapter_path)

        logger.info("peft_training_complete", model=model_id, adapter_path=adapter_path)

        return FineTuneJob(
            job_id=f"local-peft-{run_name}",
            model_name=model_id,
            status="succeeded",
            adapter_path=adapter_path,
        )

    def load_adapter(self, model_id: str, adapter_path: str) -> Any:
        """Load a previously trained LoRA adapter onto a base model."""
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            base = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="auto"
            )
            return PeftModel.from_pretrained(base, adapter_path)
        except ImportError as e:
            logger.warning(
                "peft_load_adapter_import_error",
                error=str(e),
                note="Install mh-research[training] to load adapters.",
            )
            raise NotImplementedError(
                "Loading LoRA adapters requires the [training] extras. "
                "Install with: pip install 'mh-research[training]'"
            ) from e
        except Exception as e:
            raise RuntimeError(f"Failed to load adapter '{adapter_path}': {e}") from e
