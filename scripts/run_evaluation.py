#!/usr/bin/env python3
"""
Run evaluation harness comparing pipeline against 4 baselines.

Usage:
    python scripts/run_evaluation.py
    python scripts/run_evaluation.py --cases data/cases/ --output results/eval_run1.json
    python scripts/run_evaluation.py --wandb  # log to Weights & Biases
"""
import asyncio, re, sys
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--config", default="configs/default.yaml")
@click.option("--cases", default="data/cases/", help="Dir or file of test cases")
@click.option("--output", default="results/eval_latest.json")
@click.option("--mock/--no-mock", default=True)
@click.option("--wandb", "use_wandb", is_flag=True)
def main(config, cases, output, mock, use_wandb):
    asyncio.run(_run(config, cases, output, mock, use_wandb))

async def _run(config_path, cases_path, output_path, mock, use_wandb):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner
    from src.mh_research.evaluation import EvaluationHarness
    from src.mh_research.evaluation.reporter import ResultsReporter
    from src.mh_research.domains.neuropsychology import CaseLoader
    from src.mh_research.models import ModelRegistry
    from src.mh_research.rag import VectorStore
    from src.mh_research.config.models import RAGConfig

    configure_logging()
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    loader = CaseLoader()
    if Path(cases_path).is_file():
        test_cases = [loader.load(cases_path)]
    else:
        test_cases = loader.load_batch(cases_path)

    def _extract_dsm5_code(diag_text: str) -> str:
        m = re.search(r"\b[A-Z]?\d{2,3}\.\d{1,2}\b", diag_text)
        return m.group(0) if m else diag_text

    def _infer_category(diag_text: str) -> str:
        lower = diag_text.lower()
        if any(kw in lower for kw in ("neurocognitive", "dementia")):
            return "neurocognitive"
        if any(kw in lower for kw in ("depression", "anxiety", "adhd", "ptsd")):
            return "psychiatric"
        return "unknown"

    ground_truths = [
        {
            "dsm5_code": _extract_dsm5_code(c.metadata.get("ground_truth_diagnosis", "")),
            "diagnosis": c.metadata.get("ground_truth_diagnosis", ""),
            "category": _infer_category(c.metadata.get("ground_truth_diagnosis", "")),
        }
        for c in test_cases
    ]

    registry = ModelRegistry(cfg)
    vs = VectorStore(RAGConfig(), persist_dir="data/processed/chroma")
    runner = PipelineRunner.from_config(cfg)
    harness = EvaluationHarness(cfg, vs, registry, use_wandb=use_wandb)
    report = await harness.run(test_cases, ground_truths, pipeline_runner=runner)

    reporter = ResultsReporter()
    reporter.print_summary(report)
    reporter.save(report, run_name=output_path.replace("/", "_").replace(".json", ""))

if __name__ == "__main__":
    main()
