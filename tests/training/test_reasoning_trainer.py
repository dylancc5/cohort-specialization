from src.mh_research.training.reasoning_trainer import ReasoningTrainer
from src.mh_research.training.peft_trainer import PEFTTrainer
from src.mh_research.training.api_finetuner import APIFineTuner
from src.mh_research.config.models import LoRAConfig
from src.mh_research.config.types import DomainCase, FineTuneDataset


def test_build_cot_dataset():
    cases = [DomainCase(case_id="c1", domain="neuropsychology", raw_input="Patient presents...")]
    traces = [["Analyze symptoms", "Apply DSM criteria", "Conclude diagnosis"]]
    peft = PEFTTrainer(LoRAConfig())
    api = APIFineTuner()
    trainer = ReasoningTrainer(peft, api)
    dataset = trainer.build_cot_dataset(cases, traces, "neuropsychology")
    assert len(dataset.examples) == 1
    assert "Step 1:" in dataset.examples[0]["completion"]


def test_reasoning_trainer_train():
    """Should not crash even in stub mode."""
    peft = PEFTTrainer(LoRAConfig())
    api = APIFineTuner()
    trainer = ReasoningTrainer(peft, api)
    dataset = FineTuneDataset(name="test", examples=[{"prompt": "p", "completion": "c"}], domain="neuropsychology")
    job = trainer.train("llama", dataset)
    assert job is not None
