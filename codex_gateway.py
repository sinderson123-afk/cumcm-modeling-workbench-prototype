"""The only supported Codex access point for pipeline agents.

The gateway is disabled by default. Tests and shadow-mode evaluation can use the
fake backend without credentials or a live Codex session.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from codex_contracts import (
    CONTRACT_SCHEMA_VERSION, ContractValidationError, DecisionPacket,
    TaskPacket, canonical_hash,
)
from run_audit import RunAudit


@dataclass(frozen=True)
class GatewayConfig:
    enabled: bool = False
    backend: str = "disabled"
    timeout_seconds: float = 120.0
    max_retries: int = 1
    command: tuple[str, ...] = ()
    backend_version: str = "unconfigured"

    @classmethod
    def from_env(cls) -> "GatewayConfig":
        enabled = os.environ.get("CODEX_PIPELINE_ENABLED", "").lower() in {"1", "true", "yes", "on"}
        backend = os.environ.get("CODEX_PIPELINE_BACKEND", "disabled").strip().lower()
        raw_command = os.environ.get("CODEX_PIPELINE_COMMAND", "").strip()
        command: tuple[str, ...] = ()
        if raw_command:
            try:
                decoded = json.loads(raw_command)
                command = tuple(str(item) for item in decoded) if isinstance(decoded, list) else ()
            except json.JSONDecodeError:
                command = tuple(shlex.split(raw_command, posix=os.name != "nt"))
        return cls(
            enabled=enabled, backend=backend,
            timeout_seconds=float(os.environ.get("CODEX_PIPELINE_TIMEOUT", "120")),
            max_retries=max(0, int(os.environ.get("CODEX_PIPELINE_RETRIES", "1"))),
            command=command,
            backend_version=os.environ.get("CODEX_PIPELINE_BACKEND_VERSION", "unconfigured"),
        )


@dataclass
class GatewayError:
    category: str
    message: str
    retryable: bool = False
    attempt: int = 0

    def to_dict(self) -> dict:
        return {
            "category": self.category, "message": self.message,
            "retryable": self.retryable, "attempt": self.attempt,
        }


@dataclass
class GatewayResponse:
    success: bool
    decision: dict | None = None
    error: GatewayError | None = None
    attempts: int = 0
    elapsed_seconds: float = 0.0


class GatewayCancelled(Exception):
    pass


class CodexGateway:
    def __init__(self, config: GatewayConfig | None = None,
                 fake_responder: Callable[[dict], dict] | None = None):
        self.config = config or GatewayConfig.from_env()
        self.fake_responder = fake_responder

    @property
    def enabled(self) -> bool:
        return self.config.enabled and self.config.backend != "disabled"

    def run(self, task_type: str, task_packet: dict,
            output_schema: str = "schemas/decision_packet.schema.json",
            workspace: str | Path = "runs",
            cancel_event: threading.Event | None = None) -> GatewayResponse:
        started = time.monotonic()
        try:
            packet = TaskPacket.from_dict(task_packet)
        except ContractValidationError as exc:
            return GatewayResponse(False, error=GatewayError("schema_error", str(exc)), elapsed_seconds=time.monotonic() - started)
        if task_type != packet.task_type:
            return GatewayResponse(False, error=GatewayError("schema_error", "task_type does not match TaskPacket"), elapsed_seconds=time.monotonic() - started)
        if not self.enabled:
            return GatewayResponse(False, error=GatewayError("disabled", "Codex gateway is disabled by configuration"), elapsed_seconds=time.monotonic() - started)

        audit = RunAudit(workspace, packet.run_id)
        audit.write_packet("task_packet.json", packet.to_dict())
        audit.log(task_type, "gateway_start", packet.state_revision,
                  backend=self.config.backend, backend_version=self.config.backend_version,
                  input_hash=canonical_hash(packet.to_dict()), output_schema=output_schema)

        last_error = None
        for attempt in range(1, self.config.max_retries + 2):
            if cancel_event and cancel_event.is_set():
                last_error = GatewayError("cancelled", "request cancelled", False, attempt)
                audit.log(task_type, "gateway_error", packet.state_revision, **last_error.to_dict())
                break
            try:
                raw = self._invoke_with_timeout(packet.to_dict(), output_schema, cancel_event)
                decision = DecisionPacket.from_dict(raw).to_dict()
                if decision["run_id"] != packet.run_id:
                    raise ContractValidationError("DecisionPacket", ["run_id does not match TaskPacket"])
                target = audit.write_packet(f"decisions/{task_type}.json", decision)
                audit.log(task_type, "gateway_success", packet.state_revision,
                          attempt=attempt, output_hash=canonical_hash(decision), file=target.name)
                return GatewayResponse(True, decision=decision, attempts=attempt,
                                       elapsed_seconds=time.monotonic() - started)
            except ContractValidationError as exc:
                last_error = GatewayError("schema_error", str(exc), False, attempt)
            except TimeoutError as exc:
                last_error = GatewayError("timeout", str(exc), True, attempt)
            except GatewayCancelled as exc:
                last_error = GatewayError("cancelled", str(exc), False, attempt)
            except FileNotFoundError as exc:
                last_error = GatewayError("configuration_error", str(exc), False, attempt)
            except subprocess.CalledProcessError as exc:
                message = (exc.stderr or exc.stdout or str(exc))[-2000:]
                last_error = GatewayError("backend_error", message, True, attempt)
            except Exception as exc:  # Backend boundary: always convert to structured failure.
                last_error = GatewayError("backend_error", str(exc), True, attempt)
            audit.log(task_type, "gateway_error", packet.state_revision, **last_error.to_dict())
            if not last_error.retryable or attempt > self.config.max_retries:
                break

        return GatewayResponse(False, error=last_error, attempts=(last_error.attempt if last_error else 0),
                               elapsed_seconds=time.monotonic() - started)

    def _invoke_with_timeout(self, packet: dict, output_schema: str,
                             cancel_event: threading.Event | None) -> dict:
        if self.config.backend == "subprocess":
            return self._invoke_subprocess(packet, output_schema, cancel_event)
        if self.config.backend not in {"fake", "dry-run", "dry_run"}:
            raise FileNotFoundError(f"unsupported Codex backend: {self.config.backend}")
        executor = ThreadPoolExecutor(max_workers=1)
        future = executor.submit(self._invoke_fake, packet)
        try:
            return future.result(timeout=self.config.timeout_seconds)
        except FutureTimeout as exc:
            future.cancel()
            raise TimeoutError(f"Codex backend timed out after {self.config.timeout_seconds:g}s") from exc
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def _invoke_fake(self, packet: dict) -> dict:
        if self.fake_responder:
            return self.fake_responder(packet)
        return {
            "schema_version": CONTRACT_SCHEMA_VERSION,
            "run_id": packet["run_id"],
            "base_state_revision": packet["state_revision"],
            "inherited_items": [], "new_variables": [], "new_constraints": [],
            "selected_approach": {"name": "shadow_noop", "rationale": "fake backend"},
            "rejected_approaches": [],
            "evidence_ids": [row["source_id"] for row in packet["evidence_bundle"] if isinstance(row, dict) and row.get("source_id")],
            "execution_requests": [], "expected_outputs": [], "risks": [],
            "uncertainties": ["fake backend produced no modeling judgment"],
            "downstream_contract": {"mode": "shadow"},
        }

    def _invoke_subprocess(self, packet: dict, output_schema: str,
                           cancel_event: threading.Event | None) -> dict:
        if not self.config.command:
            raise FileNotFoundError("CODEX_PIPELINE_COMMAND is not configured")
        command = [part.format(output_schema=output_schema) for part in self.config.command]
        process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        payload = json.dumps(packet, ensure_ascii=False)
        assert process.stdin is not None
        process.stdin.write(payload)
        process.stdin.close()
        deadline = time.monotonic() + self.config.timeout_seconds
        while process.poll() is None:
            if cancel_event and cancel_event.is_set():
                process.terminate()
                raise GatewayCancelled("Codex request cancelled")
            if time.monotonic() >= deadline:
                process.kill()
                raise TimeoutError(f"Codex backend timed out after {self.config.timeout_seconds:g}s")
            time.sleep(0.05)
        stdout = process.stdout.read() if process.stdout else ""
        stderr = process.stderr.read() if process.stderr else ""
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, command, stdout, stderr)
        return json.loads(stdout)


def run(task_type: str, task_packet: dict,
        output_schema: str = "schemas/decision_packet.schema.json",
        workspace: str | Path = "runs") -> GatewayResponse:
    """Backward-stable module-level entry point used by orchestration code only."""
    return CodexGateway().run(task_type, task_packet, output_schema, workspace)
