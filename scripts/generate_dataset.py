#!/usr/bin/env python3
"""
Generate a synthetic CoT + DPO dataset for Phase 3 reasoning training.

Uses DeepSeek-Reasoner to generate synthetic neuropsychology cases, runs each
through the full 5-agent pipeline debate, then extracts:
  - SFT data: (prompt, step-by-step reasoning trace) from the winning agent
  - DPO data: (prompt, chosen, rejected) preference pairs from debate outcomes

Usage:
    # Smoke test with mock_mode (no API keys needed)
    python scripts/generate_dataset.py --n-cases 3 --config configs/default.yaml

    # Full run (requires DEEPSEEK_API_KEY + all model API keys)
    python scripts/generate_dataset.py \\
        --n-cases 500 \\
        --config configs/default.yaml \\
        --no-mock \\
        --difficulty-mix '{"elementary":0.2,"intermediate":0.5,"advanced":0.3}' \\
        --output-dir data/training/
"""

import asyncio
import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.mh_research.utils.determinism import DEFAULT_SEED, seed_everything


@click.command()
@click.option("--n-cases", default=10, show_default=True, help="Number of synthetic cases to generate")
@click.option("--config", default="configs/default.yaml", show_default=True, help="Path to pipeline config YAML")
@click.option("--mock/--no-mock", default=True, show_default=True, help="Use mock mode (no real API calls)")
@click.option("--output-dir", default="data/training", show_default=True, help="Directory for output JSONL files")
@click.option(
    "--difficulty-mix",
    default='{"elementary":0.2,"intermediate":0.5,"advanced":0.3}',
    show_default=True,
    help="JSON dict mapping difficulty tier to fraction of cases",
)
@click.option("--domain", default="neuropsychology", show_default=True, help="Target domain")
@click.option("--concurrency", default=3, show_default=True, help="Max parallel pipeline runs")
@click.option("--seed", default=DEFAULT_SEED, show_default=True, help="RNG seed for case sampling")
@click.option(
    "--generator-provider",
    default="openai",
    show_default=True,
    type=click.Choice(["openai", "deepseek", "anthropic"]),
    help="Provider for synthetic case generation",
)
@click.option(
    "--generator-model",
    default="gpt-4o-mini",
    show_default=True,
    help="Model id used to generate cases",
)
@click.option("--verbose", is_flag=True)
def main(n_cases, config, mock, output_dir, difficulty_mix, domain, concurrency, seed,
         generator_provider, generator_model, verbose):
    seed_everything(seed)
    asyncio.run(_run(n_cases, config, mock, output_dir, difficulty_mix, domain, concurrency,
                     generator_provider, generator_model, verbose))


async def _run(n_cases, config_path, mock, output_dir, difficulty_mix_json, domain, concurrency,
               generator_provider="openai", generator_model="gpt-4o-mini", verbose=False):
    from src.mh_research.config.loader import load_config
    from src.mh_research.config.models import ModelConfig
    from src.mh_research.models.registry import ModelRegistry
    from src.mh_research.orchestration.pipeline_runner import PipelineRunner
    from src.mh_research.training.dataset_pipeline import DatasetPipeline
    from src.mh_research.training.reasoning_trainer import ReasoningTrainer
    from src.mh_research.training.reward_modeling import RewardExtractor
    from src.mh_research.training.synthetic_case_generator import SyntheticCaseGenerator
    from src.mh_research.utils import configure_logging

    configure_logging(level="DEBUG" if verbose else "INFO")

    # Parse difficulty mix
    try:
        difficulty_mix = json.loads(difficulty_mix_json)
    except json.JSONDecodeError as e:
        click.echo(f"Error: --difficulty-mix must be valid JSON: {e}", err=True)
        sys.exit(1)

    # Load and patch config
    cfg = load_config(config_path)
    cfg = cfg.model_copy(update={"mock_mode": mock, "domain": domain})

    click.echo(f"Config: {config_path} | mock_mode={cfg.mock_mode} | domain={cfg.domain}")
    click.echo(f"Generating {n_cases} cases | difficulty_mix={difficulty_mix}")

    # Build pipeline runner (handles full agent cohort, RAG, consensus, etc.)
    runner = PipelineRunner.from_config(cfg)

    # Build the case-generation client.
    # This was hardcoded to DeepSeek's "deepseek-reasoner", which the provider retired
    # on 2026-07-24 -- confirmed against /v1/models, which now lists only
    # deepseek-v4-flash and deepseek-v4-pro. A --no-mock run therefore failed on a dead
    # model name regardless of credentials. Provider and model are now flags.
    if cfg.mock_mode:
        click.echo("mock_mode=True: using stub case generator (no API calls)")
        generator = _MockCaseGenerator(domain=domain)
    else:
        from src.mh_research.config.models import ModelConfig

        _CLIENTS = {
            "openai": ("src.mh_research.models.gpt4", "GPT4Client"),
            "deepseek": ("src.mh_research.models.deepseek", "DeepSeekClient"),
            "anthropic": ("src.mh_research.models.claude", "ClaudeClient"),
        }
        module_path, class_name = _CLIENTS[generator_provider]
        client_cls = getattr(__import__(module_path, fromlist=[class_name]), class_name)

        generator_cfg = ModelConfig(
            name=f"{generator_provider}_generator",
            provider=generator_provider,
            model_id=generator_model,
            role="analytical_reasoner",
            max_tokens=4096,
            temperature=0.85,
        )
        try:
            # Clients raise RuntimeError at init when their API key is missing.
            generator_client = client_cls(generator_cfg)
        except RuntimeError as e:
            click.echo(f"Error: {e}", err=True)
            sys.exit(1)

        click.echo(f"Generating cases with {generator_provider}/{generator_model}")
        generator = SyntheticCaseGenerator(generator_client, domain=domain)

    # Wire training components
    # ReasoningTrainer needs PEFTTrainer + APIFineTuner but we only call build_cot_dataset()
    # which doesn't use either — pass None-stubs since we're not training here
    trainer = _DatasetOnlyTrainer()
    reward_extractor = RewardExtractor()

    pipeline = DatasetPipeline(
        pipeline_runner=runner,
        generator=generator,
        reward_extractor=reward_extractor,
        trainer=trainer,
        domain=domain,
        concurrency=concurrency,
    )

    stats = await pipeline.run(
        n_cases=n_cases,
        output_dir=Path(output_dir),
        difficulty_mix=difficulty_mix,
    )

    click.echo("\n--- Dataset Generation Complete ---")
    click.echo(f"Cases requested:  {stats.cases_requested}")
    click.echo(f"Cases succeeded:  {stats.cases_succeeded}")
    click.echo(f"Cases skipped:    {stats.cases_skipped}")
    click.echo(f"SFT examples:     {stats.sft_examples}")
    click.echo(f"DPO pairs:        {stats.dpo_pairs}")
    click.echo(f"Trace fallbacks:  {stats.trace_fallback_count}")
    click.echo(f"Total tokens:     {stats.total_tokens:,}")
    click.echo(f"Elapsed:          {stats.elapsed_ms / 1000:.1f}s")
    click.echo(f"\nSFT output: {stats.sft_path}")
    click.echo(f"DPO output: {stats.dpo_path}")


# ---------------------------------------------------------------------------
# Lightweight stubs used in mock_mode (avoid importing DeepSeekClient)
# ---------------------------------------------------------------------------

class _MockCaseGenerator:
    """Generates minimal stub cases for smoke testing without API calls."""

    def __init__(self, domain: str = "neuropsychology") -> None:
        self._domain = domain

    async def generate_batch(self, n: int, difficulty_mix=None):
        import uuid
        from src.mh_research.config.types import DomainCase

        difficulties = list((difficulty_mix or {"intermediate": 1.0}).keys())
        results = []
        for i in range(n):
            difficulty = difficulties[i % len(difficulties)]
            case = DomainCase(
                case_id=f"mock_{self._domain}_{uuid.uuid4().hex[:8]}",
                domain=self._domain,
                raw_input=(
                    f"[MOCK CASE {i+1}] A 45-year-old patient referred for neuropsychological "
                    "evaluation following a motor vehicle accident. Complaints include memory "
                    "difficulties, slowed processing, and concentration problems."
                ),
                structured_data={"mock": True, "difficulty": difficulty},
                metadata={"difficulty": difficulty, "source": "mock"},
            )
            trace = [
                "Identify key presenting features and referral reason",
                "Review test battery scores across cognitive domains",
                "Apply DSM-5 criteria for neurocognitive disorder",
                "Consider confounds (sleep, mood, validity)",
                "Formulate differential diagnosis with confidence ratings",
            ]
            results.append((case, trace))
        return results


class _DatasetOnlyTrainer:
    """Thin wrapper exposing only build_cot_dataset() without needing PEFTTrainer/APIFineTuner."""

    def build_cot_dataset(self, cases, expert_traces, domain):
        from src.mh_research.config.types import FineTuneDataset

        examples = []
        for case, trace in zip(cases, expert_traces):
            if not trace:
                continue
            prompt = f"Domain: {case.domain}\nCase ID: {case.case_id}\n\n{case.raw_input}"
            steps = "\n".join(f"Step {i + 1}: {step}" for i, step in enumerate(trace))
            completion = f"Let me reason through this step by step:\n\n{steps}"
            examples.append({"prompt": prompt, "completion": completion})

        return FineTuneDataset(
            name=f"cot_{domain}_{len(examples)}ex",
            examples=examples,
            domain=domain,
        )


if __name__ == "__main__":
    main()
