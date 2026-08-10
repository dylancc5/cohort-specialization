"""Global RNG seeding for reproducible experiment runs.

The repo had no seeding anywhere in ``src/`` or ``scripts/``: no ``random.seed``, no
``np.random.seed``, no ``torch.manual_seed``, and no seed passed to any LLM call. The
only fixed seeds were inside the bootstrap CI helper and two hardcoded 42s in the
figure/notebook generators. Two runs of the same command could therefore not be
compared, which undercuts every number a run produces.

What this does and does not buy you
-----------------------------------
Seeding makes the *local* stochastic choices reproducible: which demographics a
synthetic case draws, which cases a curriculum samples, bootstrap resampling. It does
NOT make LLM outputs reproducible -- providers do not guarantee determinism even at
temperature 0, and the agents run at temperature 0.7 by design.

So a seed makes a run *addressable*, not identical. For a stochastic multi-agent
system the honest reporting design is N repeated runs with variance, not a single run
claimed as reproducible; the seed is what lets you name and re-run each repeat.
"""

from __future__ import annotations

import os
import random

import structlog

logger = structlog.get_logger()

DEFAULT_SEED = 42


def seed_everything(seed: int = DEFAULT_SEED) -> int:
    """Seed every RNG the pipeline touches. Returns the seed, for recording.

    Safe to call when numpy or torch are absent -- each is seeded only if importable,
    since neither is required to run the evaluation path.
    """
    random.seed(seed)
    # Hash randomisation affects set/dict iteration order in subprocesses.
    os.environ["PYTHONHASHSEED"] = str(seed)

    seeded = ["random"]

    try:
        import numpy as np

        np.random.seed(seed)
        seeded.append("numpy")
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeded.append("torch")
    except ImportError:
        pass

    logger.info("rng_seeded", seed=seed, generators=seeded)
    return seed
