"""Isolated run directories and append-only audit records for Codex checkpoints."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from codex_contracts import canonical_hash


RUN_SUBDIRECTORIES = ("decisions", "evidence", "code", "outputs", "paper")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RunAudit:
    def __init__(self, runs_root: str | Path, run_id: str):
        if not run_id or any(part in run_id for part in ("..", "/", "\\")):
            raise ValueError("run_id must be a non-empty path-safe identifier")
        self.run_id = run_id
        self.run_dir = Path(runs_root).resolve() / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        for name in RUN_SUBDIRECTORIES:
            (self.run_dir / name).mkdir(exist_ok=True)
        self.events_path = self.run_dir / "events.jsonl"
        self.manifest_path = self.run_dir / "manifest.json"
        if not self.manifest_path.exists():
            self._write_json(self.manifest_path, {
                "schema_version": "run-manifest-v1",
                "run_id": run_id,
                "created_at": utc_now(),
                "artifacts": [],
            })

    @staticmethod
    def _write_json(path: Path, value: Any) -> None:
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")
        os.replace(temp, path)

    def write_packet(self, relative_path: str, value: dict) -> Path:
        target = (self.run_dir / relative_path).resolve()
        if self.run_dir not in target.parents:
            raise ValueError("audit path escapes run directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        self._write_json(target, value)
        self.record_artifact(target, kind="packet")
        return target

    def log(self, stage: str, event: str, state_revision: int | None = None, **fields) -> None:
        record = {
            "timestamp": utc_now(), "run_id": self.run_id,
            "stage": stage, "event": event, "state_revision": state_revision,
            **fields,
        }
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def record_artifact(self, path: str | Path, kind: str, source_ids: list[str] | None = None) -> None:
        target = Path(path).resolve()
        manifest = json.loads(self.manifest_path.read_text("utf-8"))
        relative = target.relative_to(self.run_dir).as_posix()
        entry = {
            "path": relative, "kind": kind,
            "content_hash": canonical_hash(target.read_text("utf-8")) if target.suffix in {".json", ".jsonl", ".md", ".txt"} else None,
            "source_ids": list(source_ids or []), "recorded_at": utc_now(),
        }
        manifest["artifacts"] = [row for row in manifest["artifacts"] if row["path"] != relative]
        manifest["artifacts"].append(entry)
        self._write_json(self.manifest_path, manifest)
