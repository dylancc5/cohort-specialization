"""Evaluation harness: runs all 4 baselines + full pipeline and compares results."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from src.mh_research.config.models import PipelineConfig
from src.mh_research.config.types import DomainCase
from src.mh_research.models import ModelRegistry
from src.mh_research.rag import VectorStore

from src.mh_research.evaluation.metrics import (
    MetricsResult,
    compute_all_metrics,
    case_reference_data,
    corpus_calibration_error,
    mean_consensus_stability,
    mean_defined,
)
from src.mh_research.evaluation.baselines.rag_only import RAGOnlyBaseline
from src.mh_research.evaluation.baselines.finetune_only import FinetuneOnlyBaseline
from src.mh_research.evaluation.baselines.prompt_eng import PromptEngineeringBaseline
from src.mh_research.evaluation.baselines.cot_baseline import CoTBaseline
from src.mh_research.utils.experiment_tracker import ExperimentTracker


class EvaluationHarness:
    """Runs all 4 baselines + full pipeline on the same test cases and compares results.

    Logs all runs to Weights & Biases if use_wandb=True.
    """

    def __init__(
        self,
        config: PipelineConfig,
        vector_store: VectorStore,
        registry: ModelRegistry,
        use_wandb: bool = False,
    ):
        gpt4_client = registry.get_controller_client()
        self._baselines: list = [
            RAGOnlyBaseline(config, vector_store, gpt4_client),
            FinetuneOnlyBaseline(config, gpt4_client),
            PromptEngineeringBaseline(config, gpt4_client, variant="zero_shot"),
            CoTBaseline(config, gpt4_client, mock_mode=config.mock_mode),
        ]
        self._use_wandb = use_wandb
        self._tracker = ExperimentTracker(config)

    async def run(
        self,
        test_cases: list[DomainCase],
        ground_truths: list[dict],
        pipeline_runner: Any | None = None,
        manifest_builder: Any | None = None,
    ) -> "ComparisonReport":
        """Run all systems on all test cases.

        Returns ComparisonReport with per-system metrics.

        manifest_builder, when supplied, records each full-pipeline case for the run's
        reproducibility manifest. Baseline outputs are deliberately not recorded --
        the manifest describes the pipeline run, and PerCaseRecord is keyed by case.
        """
        self._tracker.start_run()
        results: dict[str, list[MetricsResult]] = {}

        for baseline in self._baselines:
            system_results = []
            system_outputs = []
            for case, gt in zip(test_cases, ground_truths):
                output = await baseline.run(case)
                system_outputs.append(output)
                metrics = compute_all_metrics(
                    output, gt, reference_data=case_reference_data(case)
                )
                system_results.append(metrics)
                if self._use_wandb:
                    self._log_to_wandb(baseline.name, case.case_id, metrics)
                self._tracker.log({f"{baseline.name}/{k}": v for k, v in metrics.summary.items()})
            stability = mean_consensus_stability(system_outputs)
            ece = corpus_calibration_error(system_outputs, ground_truths)
            for m in system_results:
                m.mean_consensus_stability = stability
                m.corpus_calibration_error = ece
            results[baseline.name] = system_results

        if pipeline_runner:
            pipeline_results = []
            pipeline_outputs = []
            for case, gt in zip(test_cases, ground_truths):
                output = await pipeline_runner.run(case)
                pipeline_outputs.append(output)
                metrics = compute_all_metrics(
                    output, gt, reference_data=case_reference_data(case)
                )
                pipeline_results.append(metrics)
                if manifest_builder is not None:
                    manifest_builder.record_case(output, metrics)
                if self._use_wandb:
                    self._log_to_wandb("full_pipeline", case.case_id, metrics)
                self._tracker.log({f"full_pipeline/{k}": v for k, v in metrics.summary.items()})
            stability = mean_consensus_stability(pipeline_outputs)
            ece = corpus_calibration_error(pipeline_outputs, ground_truths)
            for m in pipeline_results:
                m.mean_consensus_stability = stability
                m.corpus_calibration_error = ece
            results["full_pipeline"] = pipeline_results

        self._tracker.finish()
        return ComparisonReport(results=results, system_names=list(results.keys()))

    def _log_to_wandb(self, system_name: str, case_id: str, metrics: MetricsResult) -> None:
        """Log metrics to W&B if available."""
        try:
            import wandb
            wandb.log({f"{system_name}/{k}": v for k, v in metrics.summary.items()})
        except ImportError:
            pass


class ComparisonReport(BaseModel):
    results: dict[str, list[MetricsResult]]
    system_names: list[str]

    def to_dataframe(self) -> "Any":
        """Return a Pandas DataFrame: rows=systems, columns=metrics (mean over test cases)."""
        import pandas as pd
        rows = []
        for system in self.system_names:
            metrics_list = self.results[system]
            if not metrics_list:
                continue
            # Undefined (None) metrics are skipped rather than coerced to 0.0, which
            # would report "perfectly unstable" for systems the metric doesn't apply to.
            avg = {k: mean_defined(metrics_list, k) for k in MetricsResult.model_fields}
            avg["system"] = system
            rows.append(avg)
        return pd.DataFrame(rows).set_index("system")

    def print_table(self) -> None:
        """Print a formatted comparison table to stdout."""
        try:
            df = self.to_dataframe()
            print("\n=== EVALUATION RESULTS ===")
            print(df.to_string(float_format="{:.3f}".format))
        except Exception as e:
            print(f"Could not format table: {e}")
            for system, metrics_list in self.results.items():
                print(f"\n{system}:")
                for m in metrics_list:
                    print(f"  {m}")
