import pytest

from src.mh_research.training.calibration_trainer import CalibrationTrainer
from src.mh_research.config.types import DomainCase
from src.mh_research.training.failures import TrainingUnavailableError
from src.mh_research.training.reward_modeling import PreferenceDataset


def test_calibration_trainer_generate_preference_dataset():
    """CalibrationTrainer.generate_preference_dataset returns a PreferenceDataset."""
    trainer = CalibrationTrainer()
    cases = [DomainCase(case_id="c1", domain="neuropsychology", raw_input="Patient presents...")]
    # No consensus results or round histories — build_dataset handles empty input gracefully
    result = trainer.generate_preference_dataset(cases, results=[], round_histories=None, domain="neuropsychology")
    assert isinstance(result, PreferenceDataset)


def test_calibration_trainer_legacy_str_call_raises():
    """The legacy str call has no provider to route to, so it can never train.

    It previously returned status="stub" unconditionally -- and this is the path
    TrainingPipeline actually calls, so phase 3 calibration always reported a job
    while training nothing.
    """
    trainer = CalibrationTrainer()
    with pytest.raises(TrainingUnavailableError, match="ModelConfig"):
        trainer.train("llama", calibration_data=[{"case_id": "c1", "prompt": "p", "chosen": "good", "rejected": "bad"}])


def test_calibration_trainer_legacy_str_call_stubs_when_opted_in():
    trainer = CalibrationTrainer(allow_stub=True)
    job = trainer.train("llama", calibration_data=[{"case_id": "c1", "prompt": "p", "chosen": "good", "rejected": "bad"}])
    assert job.status == "stub"
    assert job.job_id is not None
    assert job.error
