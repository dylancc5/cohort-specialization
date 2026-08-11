"""Run manifest and reproducibility bundle for experiment tracking.

Captures a complete snapshot of every experiment run:
- Git commit hash
- Full config snapshot
- Model versions
- Dataset hashes (sha256)
- Per-case outputs (lightweight metadata: metrics, costs, consensus fields)

Required for whitepaper appendix and reproducible experiments.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel

if TYPE_CHECKING:
    from src.mh_research.config.models import PipelineConfig
    from src.mh_research.config.types import PipelineOutput
    from src.mh_research.evaluation.metrics import MetricsResult


class PerCaseRecord(BaseModel):
    """Lightweight per-case metadata captured in the manifest."""

    case_id: str
    domain: str
    confidence: float
    escalated: bool
    processing_time_ms: float
    tokens_used: int       # from output.consensus.tokens_used
    rounds_taken: int      # from output.consensus.rounds_taken
    agreement_score: float # from output.consensus.agreement_score
    # MetricsResult.model_dump() if ground truth provided. Values are optional because
    # metrics that do not apply to a system (e.g. consensus stability for a single-shot
    # baseline) are recorded as null rather than as a misleading 0.0.
    metrics: dict[str, float | None] = {}
    # What the system actually concluded. Without these, a manifest records that a case
    # scored 0.0 but not what was predicted, so a failure cannot be diagnosed without
    # paying to re-run: there is no way to tell over-diagnosis from a parse failure
    # from a wrong specifier.
    predicted_diagnosis: str = ""
    predicted_codes: list[str] = []


class RunManifest(BaseModel):
    """Complete reproducibility snapshot of a single experiment run."""

    run_id: str
    timestamp: str                    # ISO-8601 UTC
    git_commit: str                   # "unknown" if git unavailable
    config_snapshot: dict             # PipelineConfig.model_dump()
    model_versions: dict[str, str]    # model_name → model_id
    dataset_hashes: dict[str, str]    # relative_path → sha256 hex
    per_case_records: list[PerCaseRecord]
    total_tokens: int
    total_cases: int
    ablation_name: str | None = None
    #: RNG seed the run was launched with. Local sampling is reproducible from it;
    #: LLM outputs are not (providers do not guarantee determinism, and the agents
    #: run at temperature 0.7), so this identifies a run rather than pinning it.
    seed: int | None = None


class ManifestBuilder:
    """Accumulates per-case outputs and builds a final RunManifest.

    Usage::

        builder = ManifestBuilder(config)
        for case, gt in zip(cases, ground_truths):
            output = await runner.run(case)
            metrics = compute_all_metrics(output, gt)
            builder.record_case(output, metrics)
        manifest = builder.build(data_paths=[Path("data/cases/")])
        saved_path = builder.save(manifest, Path("results/"))
    """

    def __init__(self, config: "PipelineConfig") -> None:
        self._config = config
        self._records: list[PerCaseRecord] = []

    def record_case(
        self,
        output: "PipelineOutput",
        metrics: "MetricsResult | None" = None,
    ) -> None:
        """Append a per-case record from a PipelineOutput.

        metrics is optional — pass it when ground truth is available.
        """
        record = PerCaseRecord(
            case_id=output.case_id,
            domain=output.domain,
            confidence=output.confidence,
            escalated=output.escalated,
            processing_time_ms=output.processing_time_ms,
            tokens_used=output.consensus.tokens_used,
            rounds_taken=output.consensus.rounds_taken,
            agreement_score=output.consensus.agreement_score,
            metrics=metrics.model_dump() if metrics is not None else {},
            predicted_diagnosis=str(output.report.get("primary_diagnosis", "") or "")[:300],
            predicted_codes=list(output.report.get("dsm5_codes", []) or []),
        )
        self._records.append(record)

    def build(
        self,
        data_paths: list[Path] | None = None,
        ablation_name: str | None = None,
        seed: int | None = None,
    ) -> RunManifest:
        """Finalize and return a RunManifest.

        Args:
            data_paths: Files/dirs to sha256-hash for dataset provenance.
            ablation_name: If this run is part of an ablation sweep, its name.
            seed: RNG seed the run was launched with.
        """
        return RunManifest(
            run_id=str(uuid.uuid4()),
            timestamp=datetime.now(timezone.utc).isoformat(),
            git_commit=_get_git_commit(),
            config_snapshot=self._config.model_dump(),
            model_versions={m.name: m.model_id for m in self._config.models},
            dataset_hashes=_hash_paths(data_paths or []),
            per_case_records=self._records,
            total_tokens=sum(r.tokens_used for r in self._records),
            total_cases=len(self._records),
            ablation_name=ablation_name,
            seed=seed,
        )

    @staticmethod
    def save(manifest: RunManifest, output_dir: Path) -> Path:
        """Write manifest JSON + sha256 sidecar to output_dir.

        Returns the path to the JSON file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        json_path = output_dir / f"manifest_{manifest.run_id}.json"
        json_text = manifest.model_dump_json(indent=2)
        json_path.write_text(json_text, encoding="utf-8")

        # Integrity sidecar: sha256 of the JSON itself
        manifest_hash = hashlib.sha256(json_text.encode()).hexdigest()
        sha_path = output_dir / f"manifest_{manifest.run_id}.sha256"
        sha_path.write_text(f"{manifest_hash}  manifest_{manifest.run_id}.json\n", encoding="utf-8")

        return json_path


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_git_commit() -> str:
    """Return the current git HEAD commit hash, or 'unknown' on failure."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _hash_file(path: Path) -> str:
    """Return the sha256 hex digest of a single file."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _hash_paths(paths: list[Path]) -> dict[str, str]:
    """Return {relative_or_absolute_path_str: sha256} for each path.

    Directories are walked recursively. Non-existent paths are skipped.
    """
    hashes: dict[str, str] = {}
    for path in paths:
        path = Path(path)
        if not path.exists():
            continue
        if path.is_file():
            hashes[str(path)] = _hash_file(path)
        elif path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file():
                    hashes[str(child)] = _hash_file(child)
    return hashes
