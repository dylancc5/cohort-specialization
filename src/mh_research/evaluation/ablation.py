"""Ablation framework: toggle pipeline components and measure cost vs accuracy."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import structlog
from pydantic import BaseModel

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import DomainCase, PipelineOutput
from src.mh_research.evaluation.cost_tracker import CostTracker, CostReport
from src.mh_research.evaluation.metrics import (
    case_reference_data,
    compute_all_metrics,
    mean_defined,
    MetricsResult,
)

log = structlog.get_logger()


class AblationConfig(BaseModel):
    """Configuration for a single ablation experiment."""
    name: str
    description: str = ""

    agent_count: int = 5
    enable_adversarial: bool = True
    enable_rag: bool = True
    enable_controller_nudge: bool = True
    collaborative_turns: int = 1
    adversarial_turns: int = 1
    max_rounds: int = 5
    max_total_tokens: int = 0


@dataclass
class AblationResult:
    """Result of a single ablation experiment."""
    config_name: str
    metrics: list[MetricsResult]
    cost_report: CostReport
    avg_metrics: dict[str, float | None] = field(default_factory=dict)

    def compute_averages(self) -> None:
        """Average each metric over cases, skipping cases where it is undefined.

        Metrics that do not apply to a configuration (consensus stability when a
        config runs a single round) arrive as None. Averaging them as 0.0 would make
        an inapplicable metric look like a failed one.
        """
        if not self.metrics:
            return
        self.avg_metrics = {
            k: mean_defined(self.metrics, k) for k in MetricsResult.model_fields
        }


class AblationRunner:
    """Runs ablation experiments across multiple configurations."""

    def __init__(self, base_config: PipelineConfig, pricing_yaml: str = "configs/pricing.yaml"):
        self._base_config = base_config
        self._pricing_yaml = pricing_yaml

    def _apply_ablation(self, ablation: AblationConfig) -> PipelineConfig:
        """Create a modified PipelineConfig with ablation toggles applied."""
        config = self._base_config.model_copy(deep=True)

        if ablation.agent_count < len(config.models):
            config.models = config.models[:ablation.agent_count]

        config = config.model_copy(update={"skip_rag": not ablation.enable_rag})

        config.consensus = config.consensus.model_copy(update={
            "collaborative_turns": ablation.collaborative_turns,
            "adversarial_turns": 0 if not ablation.enable_adversarial else ablation.adversarial_turns,
            "max_rounds": ablation.max_rounds,
            "max_total_tokens": ablation.max_total_tokens,
            "skip_nudge": not ablation.enable_controller_nudge,
        })

        return config

    async def run_experiment(
        self,
        ablation: AblationConfig,
        test_cases: list[DomainCase],
        ground_truths: list[dict],
    ) -> AblationResult:
        """Run a single ablation experiment."""
        config = self._apply_ablation(ablation)
        cost_tracker = CostTracker.from_yaml(self._pricing_yaml)

        from src.mh_research.orchestration.pipeline_runner import PipelineRunner
        runner = PipelineRunner.from_config(config)
        # The tracker was constructed here and never fed, so every ablation arm
        # reported 0 tokens / $0.00 -- and cost-vs-accuracy is this script's purpose.
        if runner.registry is not None:
            runner.registry.attach_cost_tracker(cost_tracker)
            runner.registry.set_cost_labels(phase=ablation.name)

        metrics_list = []
        for case, gt in zip(test_cases, ground_truths):
            output = await runner.run(case)
            metrics = compute_all_metrics(
                output, gt, reference_data=case_reference_data(case)
            )
            metrics_list.append(metrics)

        result = AblationResult(
            config_name=ablation.name,
            metrics=metrics_list,
            cost_report=cost_tracker.report(),
        )
        result.compute_averages()
        return result

    async def run_sweep(
        self,
        ablations: list[AblationConfig],
        test_cases: list[DomainCase],
        ground_truths: list[dict],
        on_result: "Callable[[AblationResult], None] | None" = None,
    ) -> list[AblationResult]:
        """Run all ablation experiments and return results.

        ``on_result`` is called after each arm finishes, so a caller can persist
        incrementally. A sweep is hours of billable API calls; the first real run died
        56 minutes in on a transient provider timeout and wrote nothing at all, losing
        every completed arm. An arm that has been paid for should survive the next
        arm's failure.

        A failing arm is logged and skipped rather than taking the remaining arms
        down with it; the returned list simply omits it.
        """
        results = []
        for ablation in ablations:
            try:
                result = await self.run_experiment(ablation, test_cases, ground_truths)
            except Exception as exc:
                log.error("ablation_arm_failed", arm=ablation.name, error=str(exc))
                continue
            results.append(result)
            if on_result is not None:
                on_result(result)
        return results

    @staticmethod
    def default_sweep() -> list[AblationConfig]:
        """Return a default set of ablation experiments."""
        return [
            AblationConfig(name="full_pipeline", description="All components enabled"),
            AblationConfig(name="no_adversarial", enable_adversarial=False,
                           description="Disable adversarial phase"),
            AblationConfig(name="3_agents", agent_count=3,
                           description="Only 3 agents (GPT-4, Claude, Gemini)"),
            AblationConfig(name="1_round", max_rounds=1,
                           description="Single round, no debate"),
            AblationConfig(name="no_rag", enable_rag=False,
                           description="Disable RAG retrieval"),
            AblationConfig(name="no_nudge", enable_controller_nudge=False,
                           description="Disable controller nudge"),
            AblationConfig(name="3_collab_turns", collaborative_turns=3,
                           description="3 collaborative sub-turns per round"),
            AblationConfig(name="minimal", agent_count=1, max_rounds=1,
                           enable_adversarial=False, enable_rag=False,
                           description="Minimal: 1 agent, 1 round, no adversarial, no RAG"),
        ]

    @staticmethod
    def print_results(results: list[AblationResult]) -> None:
        """Print a formatted comparison table."""
        try:
            import pandas as pd
            rows = []
            for r in results:
                row = {"config": r.config_name, **r.avg_metrics}
                row["total_tokens"] = r.cost_report.total_tokens
                row["cost_usd"] = r.cost_report.total_cost_usd
                row["num_calls"] = r.cost_report.num_calls
                rows.append(row)
            df = pd.DataFrame(rows).set_index("config")
            print("\n=== ABLATION RESULTS ===")
            print(df.to_string(float_format="{:.3f}".format))
        except ImportError:
            for r in results:
                print(f"\n{r.config_name}: overall={r.avg_metrics.get('overall_score', 0):.3f}, "
                      f"tokens={r.cost_report.total_tokens}, cost=${r.cost_report.total_cost_usd:.4f}")
