"""
trace_utils.py — Multi-Agent Trace Pipeline
=============================================
Session-level event tracing for all agents (RAG, MODEL, MATLAB, PAPER, VERIFY).
Writes one JSON line per event to workspace/{label}_trace.jsonl.

Zero-invasion design: all agent functions accept optional `trace=None`.
When trace is None, no logging occurs (backward compatible).

Usage:
  from trace_utils import TraceSession
  trace = TraceSession(workspace, "2026_C")
  trace.log("RAG", "search", chunks=5, top_score=0.678)
"""

import json
import time
from pathlib import Path
from datetime import datetime


class TraceSession:
    """One trace session per modeling run. Writes events as JSON lines."""

    def __init__(self, filepath: Path, label: str = "session"):
        """
        Args:
          filepath: Path to the .jsonl file (e.g. workspace/2026_C_trace.jsonl)
          label: Session identifier for the header
        """
        self.filepath = filepath
        self.filepath.parent.mkdir(exist_ok=True, parents=True)
        self.event_count = 0
        self.started_at = time.time()

        # Write session header
        header = {
            "ts": _ts(),
            "agent": "SYSTEM",
            "event": "session_start",
            "label": label,
            "pid": None,
        }
        try:
            import os
            header["pid"] = os.getpid()
        except Exception:
            pass
        self._write(header)

    def log(self, agent: str, event: str, **kwargs):
        """
        Write one trace event.

        Args:
          agent: "RAG" | "MODEL" | "MATLAB" | "PAPER" | "VERIFY" | "SYSTEM"
          event: e.g. "search", "hyde_expand", "propose", "generate", "run", "phase1"
          **kwargs: Arbitrary key-value pairs included in the event record.
                    Common keys: input, output_len, chunks, score, section, etc.
        """
        self.event_count += 1
        record = {
            "ts": _ts(),
            "elapsed": round(time.time() - self.started_at, 2),
            "agent": agent,
            "event": event,
            **kwargs
        }
        self._write(record)

    def close(self, **summary):
        """Write session end marker with summary stats."""
        self._write({
            "ts": _ts(),
            "elapsed": round(time.time() - self.started_at, 1),
            "agent": "SYSTEM",
            "event": "session_end",
            "total_events": self.event_count,
            **summary
        })

    def _write(self, record: dict):
        """Write one JSON line and flush to disk."""
        try:
            line = json.dumps(record, ensure_ascii=False)
            with open(self.filepath, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
        except OSError:
            pass  # Trace failure should never break the pipeline


def _ts() -> str:
    """ISO 8601 timestamp with milliseconds."""
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S.") + f"{datetime.now().microsecond // 1000:03d}"
