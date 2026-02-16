"""Append-only JSONL audit trail for full pipeline auditability.

Event types:
- case_start: case ingested by pipeline
- rag_retrieval: RAG query and result counts
- agent_draft: initial draft per agent
- round_start / round_end: debate round boundaries
- collaborative_response: each agent's collaborative phase output
- adversarial_response: each agent's adversarial phase output
- controller_nudge: nudge prompt sent
- vote_cast: each agent's structured vote
- consensus_reached / escalation_triggered: termination events
- report_generated: final output
- validation_result: report schema validation result
"""

from __future__ import annotations

import json
import sys
import threading
from datetime import datetime
from pathlib import Path

from src.mh_research.config.types import AuditEvent


class AuditTrail:
    """
    Append-only event log for full pipeline auditability.
    Writes to a JSONL file (one JSON object per line).
    Supports replaying a case's full execution history.
    Designed for healthcare regulatory compliance.
    """

    def __init__(self, output_dir: str | Path = "data/audit_trails"):
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._current_file: Path | None = None
        self._file_handle = None
        self._event_count = 0
        self._lock = threading.Lock()

    def start_case(self, case_id: str) -> Path:
        """
        Open a new JSONL file for the given case_id.
        File name: audit_{case_id}_{timestamp}.jsonl
        Returns the file path.
        """
        with self._lock:
            if self._file_handle is not None:
                try:
                    self._file_handle.close()
                except Exception:
                    pass
            timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
            self._current_file = self._output_dir / f"audit_{case_id}_{timestamp}.jsonl"
            self._file_handle = open(self._current_file, "a", encoding="utf-8")
            self._event_count = 0
        return self._current_file

    def log(self, event: AuditEvent) -> None:
        """
        Append an AuditEvent to the current file as a JSON line.
        If no case is open (start_case not called), creates a default file.
        Thread-safe: uses a threading.Lock.
        """
        try:
            with self._lock:
                if self._file_handle is None:
                    timestamp = datetime.utcnow().strftime("%Y%m%dT%H%M%S")
                    self._current_file = self._output_dir / f"audit_default_{timestamp}.jsonl"
                    self._file_handle = open(self._current_file, "a", encoding="utf-8")

                line = event.model_dump_json() + "\n"
                self._file_handle.write(line)
                self._file_handle.flush()
                self._event_count += 1
        except Exception as exc:
            print(f"[AuditTrail] Failed to log event: {exc}", file=sys.stderr)

    def close(self) -> None:
        """Close the current file handle."""
        with self._lock:
            if self._file_handle is not None:
                try:
                    self._file_handle.close()
                except Exception:
                    pass
                self._file_handle = None

    def replay(self, case_id: str) -> list[AuditEvent]:
        """
        Load and replay all events for a case_id.
        Scans output_dir for files matching audit_{case_id}_*.jsonl.
        Returns events sorted by timestamp.
        """
        events: list[AuditEvent] = []
        pattern = f"audit_{case_id}_*.jsonl"
        for path in self._output_dir.glob(pattern):
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if line:
                            events.append(AuditEvent.model_validate_json(line))
            except Exception as exc:
                print(f"[AuditTrail] Failed to replay {path}: {exc}", file=sys.stderr)

        events.sort(key=lambda e: e.timestamp)
        return events

    def get_rounds_summary(self, case_id: str) -> list[dict]:
        """
        Return a list of round-level summaries:
        [{round_number, agreement_score, stability_counter, drafts_count}]
        Parsed from the audit trail.
        """
        events = self.replay(case_id)
        rounds: dict[int, dict] = {}

        for event in events:
            rn = event.round_number
            if rn is None:
                continue

            if rn not in rounds:
                rounds[rn] = {
                    "round_number": rn,
                    "agreement_score": 0.0,
                    "stability_counter": 0,
                    "drafts_count": 0,
                }

            if event.event_type == "agent_draft":
                rounds[rn]["drafts_count"] += 1
            elif event.event_type == "round_end":
                rounds[rn]["agreement_score"] = event.payload.get("agreement_score", 0.0)
                rounds[rn]["stability_counter"] = event.payload.get("stability_counter", 0)
            elif event.event_type == "consensus_reached":
                rounds[rn]["agreement_score"] = event.payload.get("agreement", 0.0)

        return sorted(rounds.values(), key=lambda r: r["round_number"])

    @property
    def current_file_path(self) -> str | None:
        return str(self._current_file) if self._current_file else None

    def __enter__(self) -> "AuditTrail":
        return self

    def __exit__(self, *_) -> None:
        self.close()
