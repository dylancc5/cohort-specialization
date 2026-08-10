"""Save evaluation results and generate formatted outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING
from src.mh_research.evaluation.metrics import mean_defined

if TYPE_CHECKING:
    from src.mh_research.evaluation.harness import ComparisonReport
    from src.mh_research.evaluation.stats import StatisticalReport


class ResultsReporter:
    """Save evaluation results and generate formatted outputs."""

    def __init__(self, output_dir: str = "results"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def save(self, report: "ComparisonReport", run_name: str = "eval") -> Path:
        """Save report as JSON + CSV to output_dir."""
        # JSON
        json_path = self._output_dir / f"{run_name}.json"
        payload = {
            system: [m.model_dump() for m in metrics_list]
            for system, metrics_list in report.results.items()
        }
        json_path.write_text(json.dumps(payload, indent=2))

        # CSV (mean per system)
        csv_path = self._output_dir / f"{run_name}.csv"
        try:
            df = report.to_dataframe()
            df.to_csv(csv_path)
        except Exception:
            pass

        return json_path

    def print_summary(self, report: "ComparisonReport") -> None:
        """Print formatted comparison table with Rich library if available."""
        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(title="Evaluation Results", show_header=True, header_style="bold magenta")
            table.add_column("System", style="cyan", no_wrap=True)

            from src.mh_research.evaluation.metrics import MetricsResult
            metric_keys = [k for k in MetricsResult.model_fields if k != "overall_score"]
            metric_keys.append("overall_score")

            for col in metric_keys:
                table.add_column(col.replace("_", " ").title(), justify="right")

            for system in report.system_names:
                metrics_list = report.results[system]
                if not metrics_list:
                    continue
                row = [system]
                for k in metric_keys:
                    avg = mean_defined(metrics_list, k)
                    # "n/a" rather than 0.000: undefined is not a low score.
                    row.append("n/a" if avg is None else f"{avg:.3f}")
                table.add_row(*row)

            console.print(table)
        except ImportError:
            report.print_table()

    def print_stats_summary(self, stat_reports: "list[StatisticalReport]") -> None:
        """Print a statistical summary table with CIs, p-values, and effect sizes.

        Uses Rich when available; falls back to plain text.
        Significance markers: * p<0.05, ** p<0.01.
        """
        if not stat_reports:
            print("No statistical reports to display.")
            return

        try:
            from rich.console import Console
            from rich.table import Table

            console = Console()
            table = Table(
                title="Statistical Summary (mean ± 95% CI)",
                show_header=True,
                header_style="bold cyan",
            )
            table.add_column("System", style="cyan", no_wrap=True)
            table.add_column("N", justify="right")
            table.add_column("Overall (mean±CI)", justify="right")
            table.add_column("Accuracy (mean±CI)", justify="right")
            table.add_column("Completeness (mean±CI)", justify="right")
            table.add_column("vs Baseline (p / d)", justify="right")

            for sr in stat_reports:
                overall = sr.metric_stats.get("overall_score")
                accuracy = sr.metric_stats.get("diagnostic_accuracy")
                completeness = sr.metric_stats.get("report_completeness")

                def _fmt(ms) -> str:
                    if ms is None:
                        return "—"
                    return f"{ms.mean:.3f} [{ms.ci_lower:.3f}, {ms.ci_upper:.3f}]"

                # Build comparison string (first comparison only for brevity)
                vs_str = "—"
                if sr.comparisons:
                    c = sr.comparisons[0]
                    sig = "**" if c.p_value < 0.01 else ("*" if c.significant else "")
                    vs_str = f"p={c.p_value:.3f}{sig} / d={c.cohens_d:+.2f}"

                table.add_row(
                    sr.system,
                    str(sr.n_cases),
                    _fmt(overall),
                    _fmt(accuracy),
                    _fmt(completeness),
                    vs_str,
                )

            console.print(table)

        except ImportError:
            # Plain text fallback
            print("\n=== Statistical Summary (mean ± 95% CI) ===")
            for sr in stat_reports:
                print(f"\n{sr.system} (N={sr.n_cases})")
                for metric, ms in sr.metric_stats.items():
                    print(f"  {metric}: {ms.mean:.3f} [{ms.ci_lower:.3f}, {ms.ci_upper:.3f}] (std={ms.std:.3f})")
                for c in sr.comparisons:
                    sig = "**" if c.p_value < 0.01 else ("*" if c.significant else "")
                    print(f"  vs {c.baseline}: p={c.p_value:.3f}{sig}, d={c.cohens_d:+.2f}")

    def log_to_wandb(self, report: "ComparisonReport", run_name: str = "eval") -> None:
        """Log all metrics to W&B as a summary table."""
        try:
            import wandb
            for system in report.system_names:
                metrics_list = report.results[system]
                if not metrics_list:
                    continue
                from src.mh_research.evaluation.metrics import MetricsResult
                for k in MetricsResult.model_fields:
                    avg = mean_defined(metrics_list, k)
                    if avg is not None:
                        wandb.summary[f"{run_name}/{system}/{k}"] = avg
        except ImportError:
            pass
