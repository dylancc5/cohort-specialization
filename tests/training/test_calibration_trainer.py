from src.mh_research.training.calibration_trainer import CalibrationTrainer
from src.mh_research.config.types import DomainCase
from src.mh_research.training.reward_modeling import PreferenceDataset


def test_calibration_trainer_generate_preference_dataset():
    """CalibrationTrainer.generate_preference_dataset returns a PreferenceDataset."""
    trainer = CalibrationTrainer()
    cases = [DomainCase(case_id="c1", domain="neuropsychology", raw_input="Patient presents...")]
    # No consensus results or round histories — build_dataset handles empty input gracefully
    result = trainer.generate_preference_dataset(cases, results=[], round_histories=None, domain="neuropsychology")
    assert isinstance(result, PreferenceDataset)


def test_calibration_trainer_train_legacy_stub():
    """Legacy (model_name str) call returns a stub FineTuneJob without crashing."""
    trainer = CalibrationTrainer()
    job = trainer.train("llama", calibration_data=[{"case_id": "c1", "prompt": "p", "chosen": "good", "rejected": "bad"}])
    assert job.status in ("stub", "succeeded", "failed")
    assert job.job_id is not None
