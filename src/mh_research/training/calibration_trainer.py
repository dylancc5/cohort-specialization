"""Phase 4: Collaborative calibration training (DPO/RLHF stub)."""

from __future__ import annotations

from typing import Any

import structlog

from src.mh_research.config.types import DomainCase, FineTuneJob

logger = structlog.get_logger(__name__)


class CalibrationTrainer:
    """
    Phase 4: Train agents on consensus calibration using debate transcripts.

    Full flow (partially stubbed):
    1. Run consensus engine on calibration case set (in training mode)
    2. Collect all debate transcripts as training data
    3. Format as preference data (winning positions vs losing positions)
    4. STUB: actual DPO/RLHF training deferred
    """

    def generate_calibration_data(
        self,
        cases: list[DomainCase],
        consensus_engine: Any,  # ConsensusEngine
    ) -> list[dict]:
        """
        Run the consensus engine on calibration cases to generate debate transcripts.
        Each transcript becomes a training example: case → winning consensus position.
        Returns list of {case_id, prompt, chosen, rejected} dicts.
        """
        calibration_data = []
        for case in cases:
            try:
                # Run consensus engine — expected to return a ConsensusResult-like object
                result = consensus_engine.run(case)

                # Build preference pair from consensus result
                prompt = f"Domain: {case.domain}\nCase: {case.raw_input}"
                chosen = getattr(result, "final_draft", None)
                chosen_text = getattr(chosen, "content", str(chosen)) if chosen else ""

                # Collect rejected positions from non-winning votes
                rejected_text = ""
                votes = getattr(result, "all_votes", [])
                if votes:
                    # Use the lowest-confidence vote as "rejected"
                    sorted_votes = sorted(votes, key=lambda v: getattr(v, "confidence", 0))
                    rejected_text = getattr(sorted_votes[0], "position", "")

                calibration_data.append({
                    "case_id": case.case_id,
                    "prompt": prompt,
                    "chosen": chosen_text,
                    "rejected": rejected_text,
                })
            except Exception as e:
                logger.warning("calibration_case_failed", case_id=case.case_id, error=str(e))

        logger.info("calibration_data_generated", cases=len(cases), examples=len(calibration_data))
        return calibration_data

    def train(self, model_name: str, calibration_data: list[dict]) -> FineTuneJob:
        """STUB: log and return dummy job."""
        logger.info(
            "calibration_train_stub",
            model=model_name,
            examples=len(calibration_data),
            note="STUB: DPO/RLHF calibration training deferred.",
        )
        return FineTuneJob(
            job_id=f"calib-{model_name}",
            model_name=model_name,
            status="stub",
        )
