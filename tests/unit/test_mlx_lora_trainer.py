"""The MLX trainer must fail loudly.

Both pre-existing trainers catch bare Exception and return
FineTuneJob(status="failed"), which is how a long training run ends up having trained
nothing while looking like it ran. This one raises.
"""

import subprocess
from pathlib import Path

import pytest

from src.mh_research.training.mlx_lora_trainer import MLXLoRAConfig, MLXLoRATrainer


def _data_dir(tmp_path, with_files=True):
    d = tmp_path / "sft"
    d.mkdir()
    if with_files:
        for name in ("train.jsonl", "valid.jsonl"):
            (d / name).write_text('{"prompt": "p", "completion": "c"}\n')
    return d


def test_missing_dataset_raises_rather_than_stubbing(tmp_path):
    cfg = MLXLoRAConfig(data_dir=str(_data_dir(tmp_path, with_files=False)),
                        adapter_path=str(tmp_path / "ad"))
    with pytest.raises(FileNotFoundError, match="mlx_build_sft"):
        MLXLoRATrainer(cfg).train()


def test_nonzero_exit_propagates(tmp_path, monkeypatch):
    cfg = MLXLoRAConfig(data_dir=str(_data_dir(tmp_path)), adapter_path=str(tmp_path / "ad"))

    def boom(*a, **kw):
        raise subprocess.CalledProcessError(1, "mlx_lm.lora")

    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(subprocess.CalledProcessError):
        MLXLoRATrainer(cfg).train()


def test_exit_zero_without_an_adapter_is_still_a_failure(tmp_path, monkeypatch):
    """mlx_lm could exit clean and write nothing; that is not a successful train."""
    cfg = MLXLoRAConfig(data_dir=str(_data_dir(tmp_path)), adapter_path=str(tmp_path / "ad"))

    class _Result:
        returncode = 0

    monkeypatch.setattr(subprocess, "run", lambda *a, **kw: _Result())
    with pytest.raises(RuntimeError, match="wrote no adapter"):
        MLXLoRATrainer(cfg).train()


def test_command_includes_the_guards_that_matter(tmp_path):
    cfg = MLXLoRAConfig(data_dir=str(_data_dir(tmp_path)), adapter_path=str(tmp_path / "ad"))
    cmd = MLXLoRATrainer(cfg).build_command()
    assert "--mask-prompt" in cmd, "loss must be on the completion, not the shared prompt"
    assert "--grad-checkpoint" in cmd
    assert "--train" in cmd
    # Rank lives in the YAML, not the CLI; make sure it was written.
    idx = cmd.index("-c")
    yaml_text = Path(cmd[idx + 1]).read_text()
    assert "rank: 8" in yaml_text


def test_loss_parsing(tmp_path):
    log = tmp_path / "train.log"
    log.write_text(
        "Iter 10: Train loss 2.431, Learning Rate 1.000e-05\n"
        "Iter 50: Val loss 2.118, Val took 3.2s\n"
        "Iter 60: Train loss 1.905, Learning Rate 1.000e-05\n"
    )
    losses = MLXLoRATrainer.parse_losses(log)
    assert losses["train"] == [2.431, 1.905]
    assert losses["val"] == [2.118]
