"""Training must never submit a paid job the caller did not ask for.

reasoning_trainer routed by a substring test on the model NAME: anything not
containing "llama" or "mixtral" fell through to fine_tune_openai. A local MLX model
named mlx-community/Mistral-7B therefore submitted a paid OpenAI fine-tuning job --
neither cheap nor interruptible -- with no flag, prompt or warning.
"""

import pytest

from src.mh_research.config.types import FineTuneDataset, FineTuneJob
from src.mh_research.training.failures import TrainingUnavailableError
from src.mh_research.training.reasoning_trainer import ReasoningTrainer, _is_local


class _SpyAPI:
    def __init__(self):
        self.called = False

    def fine_tune_openai(self, dataset, base_model=""):
        self.called = True
        return FineTuneJob(job_id="paid", model_name=base_model, status="succeeded")


class _SpyPEFT:
    def __init__(self):
        self.called = False

    def train(self, model_name, dataset, run_name=""):
        self.called = True
        return FineTuneJob(job_id="local", model_name=model_name, status="succeeded")


def _dataset():
    return FineTuneDataset(
        name="t", domain="neuropsychology",
        examples=[{"prompt": "p", "completion": "c"}],
    )


def _trainer():
    api, peft = _SpyAPI(), _SpyPEFT()
    return ReasoningTrainer(peft, api, mock_mode=False), api, peft


def test_unknown_model_does_not_silently_submit_a_paid_job():
    """A name the router does not recognise must fail closed, not bill the user.

    Under the old substring routing this exact call reached fine_tune_openai.
    """
    trainer, api, peft = _trainer()
    with pytest.raises(TrainingUnavailableError, match="allow_api_spend"):
        trainer.train("some-new-model-7b", _dataset())
    assert not api.called, "submitted a PAID fine-tuning job without being asked"
    assert not peft.called


def test_provider_local_trains_on_device_whatever_it_is_called():
    trainer, api, peft = _trainer()
    job = trainer.train("some-model-with-no-familiar-name", _dataset(), provider="local")
    assert peft.called and not api.called
    assert job.status == "succeeded"


def test_paid_path_requires_explicit_opt_in():
    trainer, api, _ = _trainer()
    with pytest.raises(TrainingUnavailableError):
        trainer.train("gpt-4o-mini", _dataset(), provider="openai")
    assert not api.called

    trainer2, api2, _ = _trainer()
    trainer2.train("gpt-4o-mini", _dataset(), provider="openai", allow_api_spend=True)
    assert api2.called, "explicit opt-in should reach the API trainer"


def test_refusal_is_raised_not_swallowed_into_a_failed_job():
    """The generic `except Exception` must not turn the refusal into status='failed'."""
    trainer, api, _ = _trainer()
    try:
        trainer.train("gpt-4o-mini", _dataset(), provider="openai")
    except TrainingUnavailableError:
        pass
    else:
        pytest.fail("refusal was swallowed instead of raised")
    assert not api.called


@pytest.mark.parametrize("provider,name,expected", [
    ("local", "anything", True),
    ("mlx", "anything", True),
    ("openai", "llama-lookalike", False),   # provider wins over a local-looking name
    ("anthropic", "mixtral-ish", False),
    ("", "meta-llama/Llama-3.1-8B", True),
    ("", "mlx-community/Mistral-7B", True),
    ("", "gpt-4o-mini", False),
])
def test_is_local_routing(provider, name, expected):
    assert _is_local(provider, name) is expected
