"""LoRA fine-tuning on Apple Silicon via mlx_lm. No API calls, no CUDA.

Why a new trainer rather than fixing the existing one
----------------------------------------------------
``peft_trainer.py`` is written for CUDA and cannot complete as written: its tokenize
step emits no ``labels`` and no data collator is passed to ``Trainer``, so the loss has
no target; ``bf16=torch.cuda.is_available()`` is False on this machine while weights
load as bfloat16; and ``device_map="auto"`` on MPS is fragile. Repairing all of that,
plus 4-bit on Metal without bitsandbytes, is a project in itself. ``mlx_lm.lora``
already trains this exact cached 4-bit model today.

This wrapper deliberately **raises** on failure. Both existing trainers catch bare
``Exception`` and return ``FineTuneJob(status="failed")``, which is precisely how a long
training run ends up having trained nothing while looking like it ran.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import structlog

from src.mh_research.config.types import FineTuneJob

logger = structlog.get_logger(__name__)

DEFAULT_BASE_MODEL = "mlx-community/Llama-3.1-8B-Instruct-4bit"


@dataclass
class MLXLoRAConfig:
    """Hyperparameters for a LoRA run.

    Rank 8 is deliberate for a dataset of ~100-300 examples: higher rank on this much
    data buys memorization rather than generalization.
    """

    base_model: str = DEFAULT_BASE_MODEL
    data_dir: str = "data/training/mlx_sft"
    adapter_path: str = "adapters/neuro_lora"
    rank: int = 8
    scale: float = 16.0
    dropout: float = 0.05
    num_layers: int = 16
    batch_size: int = 1
    iters: int = 400
    learning_rate: float = 1e-5
    max_seq_length: int = 3072
    steps_per_report: int = 10
    steps_per_eval: int = 50
    save_every: int = 100
    seed: int = 1337
    grad_checkpoint: bool = True
    #: Loss on the completion only. Without it the model is also trained to reproduce
    #: the (identical) system prompt, which wastes capacity and dilutes the signal.
    mask_prompt: bool = True
    extra_args: list[str] = field(default_factory=list)


class MLXLoRATrainer:
    """Runs ``mlx_lm.lora`` as a subprocess and reports honestly."""

    def __init__(self, config: MLXLoRAConfig | None = None) -> None:
        self._config = config or MLXLoRAConfig()

    def _config_yaml(self) -> Path:
        """LoRA rank/scale/dropout are only settable via a YAML config file."""
        cfg = self._config
        path = Path(cfg.adapter_path) / "lora_config.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "lora_parameters:\n"
            f"  rank: {cfg.rank}\n"
            f"  scale: {cfg.scale}\n"
            f"  dropout: {cfg.dropout}\n",
            encoding="utf-8",
        )
        return path

    def build_command(self) -> list[str]:
        cfg = self._config
        cmd = [
            "mlx_lm.lora",
            "--model", cfg.base_model,
            "--train",
            "--data", cfg.data_dir,
            "--fine-tune-type", "lora",
            "--num-layers", str(cfg.num_layers),
            "--batch-size", str(cfg.batch_size),
            "--iters", str(cfg.iters),
            "--learning-rate", str(cfg.learning_rate),
            "--max-seq-length", str(cfg.max_seq_length),
            "--steps-per-report", str(cfg.steps_per_report),
            "--steps-per-eval", str(cfg.steps_per_eval),
            "--save-every", str(cfg.save_every),
            "--adapter-path", cfg.adapter_path,
            "--seed", str(cfg.seed),
            "-c", str(self._config_yaml()),
        ]
        if cfg.grad_checkpoint:
            cmd.append("--grad-checkpoint")
        if cfg.mask_prompt:
            cmd.append("--mask-prompt")
        cmd.extend(cfg.extra_args)
        return cmd

    def train(self, log_path: str | Path | None = None) -> FineTuneJob:
        """Train the adapter. Raises on any failure -- never returns a silent stub."""
        cfg = self._config
        data_dir = Path(cfg.data_dir)
        for required in ("train.jsonl", "valid.jsonl"):
            if not (data_dir / required).exists():
                raise FileNotFoundError(
                    f"mlx_lm.lora requires {data_dir/required}. Run scripts/mlx_build_sft.py first."
                )

        cmd = self.build_command()
        logger.info("mlx_lora_start", command=" ".join(cmd))
        started = time.time()

        log_file = Path(log_path) if log_path else Path(cfg.adapter_path) / "train.log"
        log_file.parent.mkdir(parents=True, exist_ok=True)

        with log_file.open("w") as fh:
            # check=True: a non-zero exit must surface, not be reported as a job that
            # merely "failed" for the caller to notice later.
            result = subprocess.run(
                cmd, stdout=fh, stderr=subprocess.STDOUT, text=True, check=True
            )

        adapter_file = Path(cfg.adapter_path) / "adapters.safetensors"
        if not adapter_file.exists():
            raise RuntimeError(
                f"mlx_lm.lora exited {result.returncode} but wrote no adapter at "
                f"{adapter_file}. See {log_file}."
            )

        elapsed = time.time() - started
        losses = self.parse_losses(log_file)
        logger.info(
            "mlx_lora_complete",
            adapter=str(adapter_file),
            seconds=round(elapsed, 1),
            final_train_loss=losses["train"][-1] if losses["train"] else None,
            final_val_loss=losses["val"][-1] if losses["val"] else None,
        )
        (Path(cfg.adapter_path) / "losses.json").write_text(json.dumps(losses, indent=2))

        return FineTuneJob(
            job_id=f"mlx-lora-{cfg.seed}",
            model_name=cfg.base_model,
            status="succeeded",
            adapter_path=str(cfg.adapter_path),
        )

    @staticmethod
    def parse_losses(log_path: str | Path) -> dict[str, list[float]]:
        """Pull the loss curve out of mlx_lm's stdout so it can be inspected later."""
        train: list[float] = []
        val: list[float] = []
        for line in Path(log_path).read_text(errors="ignore").splitlines():
            lowered = line.lower()
            if "train loss" in lowered:
                train.append(_first_float_after(line, "train loss"))
            elif "val loss" in lowered:
                val.append(_first_float_after(line, "val loss"))
        return {
            "train": [v for v in train if v is not None],
            "val": [v for v in val if v is not None],
        }


def _first_float_after(line: str, marker: str) -> float | None:
    tail = line.lower().split(marker, 1)[-1]
    for token in tail.replace(",", " ").split():
        try:
            return float(token)
        except ValueError:
            continue
    return None
