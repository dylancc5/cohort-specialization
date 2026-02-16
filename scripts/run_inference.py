#!/usr/bin/env python3
"""
Run inference on a single neuropsychological case.

Usage:
    python scripts/run_inference.py --case data/cases/sample_case.json
    python scripts/run_inference.py --case path/to/case.json --no-mock
    python scripts/run_inference.py --case path/to/case.json --output results/case_001.json
"""
import asyncio, sys, json
from pathlib import Path
import click

sys.path.insert(0, str(Path(__file__).parent.parent))

@click.command()
@click.option("--case", required=True, help="Path to case JSON file")
@click.option("--config", default="configs/default.yaml")
@click.option("--mock/--no-mock", default=True)
@click.option("--output", default=None, help="Save output to JSON file")
@click.option("--verbose", is_flag=True)
def main(case, config, mock, output, verbose):
    asyncio.run(_run(case, config, mock, output, verbose))

async def _run(case_path, config_path, mock, output_path, verbose):
    from src.mh_research.utils import configure_logging
    from src.mh_research.config.loader import load_config
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner
    from src.mh_research.domains.neuropsychology import CaseLoader

    configure_logging(level="DEBUG" if verbose else "INFO")
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock})

    loader = CaseLoader()
    case = loader.load(case_path)
    runner = PipelineRunner.from_config(cfg)
    output = await runner.run(case)

    print(f"\nCase: {output.case_id}")
    print(f"Confidence: {output.confidence:.2f}")
    print(f"Escalated: {output.escalated}")
    print(f"Consensus rounds: {output.consensus.rounds_taken}")
    print(f"Agreement: {output.consensus.agreement_score:.1%}")

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(output.model_dump_json(indent=2))
        print(f"Output saved: {output_path}")

if __name__ == "__main__":
    main()
