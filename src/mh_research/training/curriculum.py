"""Curriculum progression manager for K-12 to PhD domain specialization training."""

from __future__ import annotations

import random
from pathlib import Path

import structlog
import yaml

from src.mh_research.config.types import DomainCase

logger = structlog.get_logger(__name__)

_DEFAULT_CONFIG = Path(__file__).parent.parent.parent.parent.parent / "configs" / "training" / "curriculum.yaml"


class CurriculumManager:
    """
    Manages the K-12 to PhD curriculum progression for training.
    Sequences training cases from simple to complex using 6 difficulty levels:
    Elementary → Middle → High School → Undergraduate → Graduate → PhD

    In the current implementation, 'complexity ordering' is a future enhancement —
    start with flat random sampling within each level's filter criteria.
    The level structure is fully in place for future curriculum ordering.
    """

    LEVELS = ["elementary", "middle", "high_school", "undergraduate", "graduate", "phd"]

    def __init__(self, config_path: str | Path = "configs/training/curriculum.yaml"):
        self._levels = self._load_levels(config_path)

    def _load_levels(self, config_path: str | Path) -> list[dict]:
        """Load curriculum level definitions from YAML."""
        path = Path(config_path)
        if not path.is_absolute():
            # Resolve relative to project root (two levels up from src/mh_research/training/)
            project_root = Path(__file__).resolve().parent.parent.parent.parent.parent
            path = project_root / config_path
        if not path.exists():
            logger.warning("curriculum config not found, using defaults", path=str(path))
            return self._default_levels()
        with path.open() as f:
            data = yaml.safe_load(f)
        return data.get("levels", self._default_levels())

    def _default_levels(self) -> list[dict]:
        return [
            {"name": level, "complexity_score": i + 1, "description": level,
             "reasoning_depth": i + 2, "sample_count": max(10, 50 - i * 8), "case_filters": {}}
            for i, level in enumerate(self.LEVELS)
        ]

    def get_training_batch(
        self,
        level: str,
        domain: str,
        cases: list[DomainCase],
        batch_size: int | None = None,
    ) -> list[DomainCase]:
        """
        Return a filtered batch of cases appropriate for the given level.
        Applies case_filters from the level config.
        batch_size: if None, use level.sample_count from config.
        For now: random sampling from the full cases list (curriculum ordering is enhancement).
        """
        level_cfg = self.get_level_config(level)
        n = batch_size if batch_size is not None else level_cfg.get("sample_count", 50)

        # Filter to matching domain
        domain_cases = [c for c in cases if c.domain == domain]
        if not domain_cases:
            domain_cases = list(cases)

        # Apply case_filters from config (basic metadata matching)
        filters = level_cfg.get("case_filters", {})
        filtered = self._apply_filters(domain_cases, filters)

        # Random sample up to n
        sample_size = min(n, len(filtered))
        result = random.sample(filtered, sample_size) if sample_size < len(filtered) else list(filtered)
        logger.debug("curriculum_batch", level=level, domain=domain, returned=len(result))
        return result

    def _apply_filters(self, cases: list[DomainCase], filters: dict) -> list[DomainCase]:
        """Apply case_filters dict to a list of cases. Matches against case.metadata."""
        if not filters:
            return list(cases)
        result = []
        for case in cases:
            meta = case.metadata
            match = True
            for key, value in filters.items():
                if key in meta and meta[key] != value:
                    match = False
                    break
            if match:
                result.append(case)
        # If filters eliminate everything, return all (graceful degradation)
        return result if result else list(cases)

    def get_level_config(self, level: str) -> dict:
        """Return the config dict for a curriculum level."""
        for lvl in self._levels:
            if lvl["name"] == level:
                return lvl
        raise ValueError(f"Unknown curriculum level: {level!r}. Valid: {self.LEVELS}")

    def get_progression(self, max_level: str = "phd") -> list[str]:
        """Return the list of levels up to max_level in order."""
        max_idx = self.level_index(max_level)
        return self.LEVELS[: max_idx + 1]

    def level_index(self, level: str) -> int:
        """Return 0-based index of a level name."""
        if level not in self.LEVELS:
            raise ValueError(f"Unknown curriculum level: {level!r}. Valid: {self.LEVELS}")
        return self.LEVELS.index(level)
