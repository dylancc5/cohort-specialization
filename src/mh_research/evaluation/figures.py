"""Automated figure and table generation pipeline for whitepaper output.

Generates:
- Main results table (CSV + LaTeX)
- Ablation table (CSV + LaTeX)
- Consensus convergence plot (PNG)
- Cost/quality Pareto curve (PNG)
- Calibration curve (PNG)

All figures are saved at 300 DPI. No GUI required (uses Agg backend).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib
matplotlib.use("Agg")  # must be set before pyplot import
import matplotlib.pyplot as plt
import structlog

logger = structlog.get_logger(__name__)

if TYPE_CHECKING:
    from src.mh_research.evaluation.ablation import AblationResult
    from src.mh_research.evaluation.harness import ComparisonReport
    from src.mh_research.evaluation.stats import StatisticalReport


# ---------------------------------------------------------------------------
# Serialization helpers for AblationResult (dataclass, not Pydantic)
# ---------------------------------------------------------------------------

def ablation_result_to_dict(result: "AblationResult") -> dict:
    """Serialize an AblationResult dataclass to a plain dict."""
    return {
        "config_name": result.config_name,
        "avg_metrics": result.avg_metrics,
        "cost_report": dataclasses.asdict(result.cost_report),
        # metrics list omitted for brevity — avg_metrics is sufficient for figures
    }


def dict_to_ablation_result(d: dict) -> "AblationResult":
    """Reconstruct an AblationResult from a serialized dict."""
    from src.mh_research.evaluation.ablation import AblationResult
    from src.mh_research.evaluation.cost_tracker import CostReport

    cost_data = d.get("cost_report", {})
    cost_report = CostReport(
        total_prompt_tokens=cost_data.get("total_prompt_tokens", 0),
        total_completion_tokens=cost_data.get("total_completion_tokens", 0),
        total_tokens=cost_data.get("total_tokens", 0),
        total_cost_usd=cost_data.get("total_cost_usd", 0.0),
        total_latency_ms=cost_data.get("total_latency_ms", 0.0),
        per_model=cost_data.get("per_model", {}),
        per_phase=cost_data.get("per_phase", {}),
        per_round=cost_data.get("per_round", {}),
        num_calls=cost_data.get("num_calls", 0),
    )
    result = AblationResult(
        config_name=d["config_name"],
        metrics=[],
        cost_report=cost_report,
        avg_metrics=d.get("avg_metrics", {}),
    )
    return result


# ---------------------------------------------------------------------------
# FigureGenerator
# ---------------------------------------------------------------------------

_PALETTE = ["#2196F3", "#F44336", "#4CAF50", "#FF9800", "#9C27B0", "#00BCD4", "#E91E63", "#795548"]
_CONSENSUS_THRESHOLD = 0.80


class FigureGenerator:
    """Generate publication-ready figures and tables from evaluation artifacts.

    All methods save files to output_dir and return the path of the primary
    output file (CSV for tables, PNG for figures).
    """

    def __init__(self, output_dir: Path) -> None:
        self._out = Path(output_dir)
        self._out.mkdir(parents=True, exist_ok=True)
        self._dpi = 300

    # ------------------------------------------------------------------
    # Tables
    # ------------------------------------------------------------------

    def main_results_table(
        self,
        report: "ComparisonReport",
        stat_reports: "list[StatisticalReport] | None" = None,
    ) -> Path:
        """Generate main results CSV and LaTeX table.

        Columns: system × metrics (mean, optionally ± CI).
        Returns path to CSV file.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for table generation: pip install pandas")

        df = report.to_dataframe()

        if stat_reports:
            # Add CI columns for each metric
            ci_rows = {}
            for sr in stat_reports:
                ci_row = {}
                for metric, ms in sr.metric_stats.items():
                    ci_row[f"{metric}_ci_lower"] = ms.ci_lower
                    ci_row[f"{metric}_ci_upper"] = ms.ci_upper
                ci_rows[sr.system] = ci_row
            ci_df = pd.DataFrame(ci_rows).T
            ci_df.index.name = "system"
            df = df.join(ci_df, how="left")

        csv_path = self._out / "main_results.csv"
        df.to_csv(csv_path)

        tex_path = self._out / "main_results.tex"
        try:
            tex_str = df.to_latex(float_format="%.3f", caption="Main evaluation results.", label="tab:main_results")
            tex_path.write_text(tex_str, encoding="utf-8")
        except Exception as exc:
            logger.warning("main_results_table_tex_export_failed", error=str(exc))

        return csv_path

    def ablation_table(self, results: "list[AblationResult]") -> Path:
        """Generate ablation CSV and LaTeX table.

        Rows: ablation configs. Columns: metrics + num_calls (compute proxy).
        Returns path to CSV file.

        Note: total_cost_usd is not yet wired in PipelineRunner, so num_calls
        is used as a compute proxy instead.
        """
        try:
            import pandas as pd
        except ImportError:
            raise ImportError("pandas is required for table generation: pip install pandas")

        rows = []
        for r in results:
            row = {"config": r.config_name, **r.avg_metrics}
            row["num_calls"] = r.cost_report.num_calls
            rows.append(row)

        df = pd.DataFrame(rows).set_index("config")

        csv_path = self._out / "ablation_table.csv"
        df.to_csv(csv_path)

        tex_path = self._out / "ablation_table.tex"
        try:
            tex_str = df.to_latex(float_format="%.3f", caption="Ablation study results.", label="tab:ablation")
            tex_path.write_text(tex_str, encoding="utf-8")
        except Exception as exc:
            logger.warning("ablation_table_tex_export_failed", error=str(exc))

        return csv_path

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------

    def consensus_convergence_plot(
        self,
        audit_dir: Path,
        case_ids: list[str],
        threshold: float = _CONSENSUS_THRESHOLD,
    ) -> Path:
        """Plot agreement score vs. debate round for each case.

        Reads per-case round summaries from the audit trail.
        Shows individual case curves (light) + mean ± std band (bold).
        """
        from src.mh_research.quality.audit_trail import AuditTrail

        audit = AuditTrail(output_dir=str(audit_dir))
        all_series: list[list[float]] = []  # one list of agreement scores per case

        for case_id in case_ids:
            rounds = audit.get_rounds_summary(case_id)
            if rounds:
                scores = [r["agreement_score"] for r in rounds]
                all_series.append(scores)

        fig, ax = plt.subplots(figsize=(8, 5))

        if all_series:
            max_rounds = max(len(s) for s in all_series)
            rounds_x = list(range(1, max_rounds + 1))

            # Individual case lines
            for series in all_series:
                x = list(range(1, len(series) + 1))
                ax.plot(x, series, color=_PALETTE[0], alpha=0.25, linewidth=1)

            # Mean ± std band
            import statistics
            means, stds = [], []
            for r in range(max_rounds):
                vals = [s[r] for s in all_series if r < len(s)]
                means.append(sum(vals) / len(vals))
                stds.append(statistics.stdev(vals) if len(vals) > 1 else 0.0)

            ax.plot(rounds_x, means, color=_PALETTE[0], linewidth=2.5, label="Mean agreement")
            lower = [max(0.0, m - s) for m, s in zip(means, stds)]
            upper = [min(1.0, m + s) for m, s in zip(means, stds)]
            ax.fill_between(rounds_x, lower, upper, color=_PALETTE[0], alpha=0.15, label="±1 std")
        else:
            ax.text(0.5, 0.5, "No audit data found", transform=ax.transAxes, ha="center")

        ax.axhline(threshold, color="red", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.0%})")
        ax.set_xlabel("Debate Round")
        ax.set_ylabel("Agreement Score")
        ax.set_title("Consensus Convergence Across Cases")
        ax.set_ylim(0.0, 1.05)
        ax.legend(frameon=True)
        fig.tight_layout()

        out_path = self._out / "consensus_convergence.png"
        fig.savefig(out_path, dpi=self._dpi)
        plt.close(fig)
        return out_path

    def cost_quality_pareto(self, results: "list[AblationResult]") -> Path:
        """Scatter plot of compute (num_calls) vs. overall_score with Pareto frontier.

        x-axis: num_calls (LLM calls, compute proxy — cost_usd not yet wired)
        y-axis: overall_score
        Pareto-frontier points (not dominated) are highlighted.
        """
        names = [r.config_name for r in results]
        x_vals = [r.cost_report.num_calls for r in results]
        y_vals = [r.avg_metrics.get("overall_score", 0.0) for r in results]

        # Identify Pareto frontier: not dominated on both x (lower=better) and y (higher=better)
        pareto_mask = []
        for i in range(len(results)):
            dominated = any(
                x_vals[j] <= x_vals[i] and y_vals[j] >= y_vals[i] and (x_vals[j] < x_vals[i] or y_vals[j] > y_vals[i])
                for j in range(len(results)) if j != i
            )
            pareto_mask.append(not dominated)

        fig, ax = plt.subplots(figsize=(8, 5))

        for i, (name, x, y) in enumerate(zip(names, x_vals, y_vals)):
            color = _PALETTE[1] if pareto_mask[i] else _PALETTE[0]
            marker = "*" if pareto_mask[i] else "o"
            size = 120 if pareto_mask[i] else 80
            ax.scatter(x, y, color=color, marker=marker, s=size, zorder=3)
            ax.annotate(name, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=8)

        # Draw Pareto frontier line
        pareto_points = sorted(
            [(x_vals[i], y_vals[i]) for i in range(len(results)) if pareto_mask[i]],
            key=lambda p: p[0],
        )
        if len(pareto_points) > 1:
            px, py = zip(*pareto_points)
            ax.step(px, py, where="post", color=_PALETTE[1], linewidth=1.5, linestyle="--",
                    label="Pareto frontier", alpha=0.7)

        from matplotlib.lines import Line2D
        legend_elements = [
            Line2D([0], [0], marker="*", color="w", markerfacecolor=_PALETTE[1], markersize=12, label="Pareto-optimal"),
            Line2D([0], [0], marker="o", color="w", markerfacecolor=_PALETTE[0], markersize=8, label="Dominated"),
        ]
        ax.legend(handles=legend_elements, frameon=True)
        ax.set_xlabel("LLM Calls (compute proxy)")
        ax.set_ylabel("Overall Score")
        ax.set_title("Cost–Quality Pareto Curve (Ablation Configs)")
        fig.tight_layout()

        out_path = self._out / "cost_quality_pareto.png"
        fig.savefig(out_path, dpi=self._dpi)
        plt.close(fig)
        return out_path

    def calibration_plot(
        self,
        confidences: list[float],
        correct: list[bool],
    ) -> Path:
        """Plot reliability curve (calibration) + diagonal perfect-calibration line.

        Uses existing reliability_curve() from metrics.py.
        """
        from src.mh_research.evaluation.metrics import reliability_curve

        curve = reliability_curve(confidences, correct)
        bin_conf = curve["bin_confidence"]
        bin_acc = curve["bin_accuracy"]
        bin_counts = curve["bin_counts"]

        fig, ax = plt.subplots(figsize=(6, 6))

        # Diagonal
        ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Perfect calibration")

        # Calibration curve (only non-empty bins)
        plot_conf = [c for c, n in zip(bin_conf, bin_counts) if n > 0]
        plot_acc = [a for a, n in zip(bin_acc, bin_counts) if n > 0]
        if plot_conf:
            ax.plot(plot_conf, plot_acc, color=_PALETTE[0], linewidth=2, marker="o",
                    markersize=6, label="Model calibration")

        ax.set_xlabel("Mean Predicted Confidence")
        ax.set_ylabel("Fraction Correct")
        ax.set_title("Reliability (Calibration) Curve")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.legend(frameon=True)
        fig.tight_layout()

        out_path = self._out / "calibration_curve.png"
        fig.savefig(out_path, dpi=self._dpi)
        plt.close(fig)
        return out_path
