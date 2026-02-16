"""Save evaluation results and generate formatted outputs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from src.mh_research.evaluation.harness import ComparisonReport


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
                n = len(metrics_list)
                row = [system]
                for k in metric_keys:
                    avg = sum(getattr(m, k) for m in metrics_list) / n
                    row.append(f"{avg:.3f}")
                table.add_row(*row)

            console.print(table)
        except ImportError:
            report.print_table()

    def log_to_wandb(self, report: "ComparisonReport", run_name: str = "eval") -> None:
        """Log all metrics to W&B as a summary table."""
        try:
            import wandb
            for system in report.system_names:
                metrics_list = report.results[system]
                if not metrics_list:
                    continue
                n = len(metrics_list)
                from src.mh_research.evaluation.metrics import MetricsResult
                for k in MetricsResult.model_fields:
                    avg = sum(getattr(m, k) for m in metrics_list) / n
                    wandb.summary[f"{run_name}/{system}/{k}"] = avg
        except ImportError:
            pass
