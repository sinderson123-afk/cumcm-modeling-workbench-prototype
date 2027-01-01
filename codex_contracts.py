"""Versioned, dependency-free contracts for the optional Codex control plane."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, ClassVar


CONTRACT_SCHEMA_VERSION = "1.1"


class ContractValidationError(ValueError):
    """Raised when a control-plane packet violates its versioned contract."""

    def __init__(self, contract: str, errors: list[str]):
        self.contract = contract
        self.errors = errors
        super().__init__(f"{contract} validation failed: " + "; ".join(errors))


def canonical_hash(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass
class Contract:
    """Base contract that preserves unknown fields for forward compatibility."""

    schema_version: str
    extra: dict[str, Any] = field(default_factory=dict, repr=False)

    CONTRACT_NAME: ClassVar[str] = "Contract"
    REQUIRED: ClassVar[dict[str, type | tuple[type, ...]]] = {"schema_version": str}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Contract":
        if not isinstance(data, dict):
            raise ContractValidationError(cls.CONTRACT_NAME, ["packet must be an object"])
        errors = []
        for key, expected in cls.REQUIRED.items():
            if key not in data:
                errors.append(f"missing required field: {key}")
            elif not isinstance(data[key], expected):
                names = (
                    ", ".join(t.__name__ for t in expected)
                    if isinstance(expected, tuple) else expected.__name__
                )
                errors.append(f"{key} must be {names}")
        version = data.get("schema_version")
        if isinstance(version, str) and version.split(".", 1)[0] != CONTRACT_SCHEMA_VERSION.split(".", 1)[0]:
            errors.append(f"unsupported schema_version: {version}")
        errors.extend(cls._semantic_errors(data))
        if errors:
            raise ContractValidationError(cls.CONTRACT_NAME, errors)
        known = {item.name for item in fields(cls)} - {"extra"}
        values = {key: deepcopy(data[key]) for key in known if key in data}
        values["extra"] = {key: deepcopy(value) for key, value in data.items() if key not in known}
        return cls(**values)

    @classmethod
    def _semantic_errors(cls, data: dict[str, Any]) -> list[str]:
        return []

    def to_dict(self) -> dict[str, Any]:
        result = deepcopy(self.extra)
        for item in fields(self):
            if item.name != "extra":
                result[item.name] = deepcopy(getattr(self, item.name))
        return result

    def validate(self) -> "Contract":
        return type(self).from_dict(self.to_dict())


@dataclass
class TaskPacket(Contract):
    run_id: str = ""
    task_type: str = ""
    problem_statement: str = ""
    subproblem_id: str = ""
    dependency_ids: list = field(default_factory=list)
    state_revision: int = 0
    global_symbols: dict = field(default_factory=dict)
    global_assumptions: list = field(default_factory=list)
    upstream_results: list = field(default_factory=list)
    evidence_bundle: list = field(default_factory=list)
    allowed_tools: list = field(default_factory=list)
    allowed_files: list = field(default_factory=list)
    acceptance_criteria: list = field(default_factory=list)

    CONTRACT_NAME: ClassVar[str] = "TaskPacket"
    REQUIRED: ClassVar[dict[str, type | tuple[type, ...]]] = {
        "schema_version": str, "run_id": str, "task_type": str,
        "problem_statement": str, "subproblem_id": str, "dependency_ids": list,
        "state_revision": int, "global_symbols": dict, "global_assumptions": list,
        "upstream_results": list, "evidence_bundle": list, "allowed_tools": list,
        "allowed_files": list, "acceptance_criteria": list,
    }

    @classmethod
    def _semantic_errors(cls, data: dict[str, Any]) -> list[str]:
        return ["run_id must not be empty"] if not data.get("run_id") else []


@dataclass
class DecisionPacket(Contract):
    run_id: str = ""
    base_state_revision: int = 0
    inherited_items: list = field(default_factory=list)
    new_variables: list = field(default_factory=list)
    new_constraints: list = field(default_factory=list)
    selected_approach: dict = field(default_factory=dict)
    rejected_approaches: list = field(default_factory=list)
    evidence_ids: list = field(default_factory=list)
    execution_requests: list = field(default_factory=list)
    expected_outputs: list = field(default_factory=list)
    risks: list = field(default_factory=list)
    uncertainties: list = field(default_factory=list)
    downstream_contract: dict = field(default_factory=dict)

    CONTRACT_NAME: ClassVar[str] = "DecisionPacket"
    REQUIRED: ClassVar[dict[str, type | tuple[type, ...]]] = {
        "schema_version": str, "run_id": str, "base_state_revision": int,
        "inherited_items": list, "new_variables": list, "new_constraints": list,
        "selected_approach": dict, "rejected_approaches": list,
        "evidence_ids": list, "execution_requests": list, "expected_outputs": list,
        "risks": list, "uncertainties": list, "downstream_contract": dict,
    }


@dataclass
class ExecutionResult(Contract):
    run_id: str = ""
    execution_id: str = ""
    subproblem_id: str = ""
    status: str = ""
    values_and_units: list = field(default_factory=list)
    random_seed: int | None = None
    parameters: dict = field(default_factory=dict)
    artifacts: list = field(default_factory=list)
    stdout_summary: str = ""
    stderr_summary: str = ""
    data_hashes: dict = field(default_factory=dict)
    parameter_hash: str = ""
    downstream_exports: list = field(default_factory=list)
    # Added in contract v1.1.  They remain optional on read so v1.0 audit
    # records can still be loaded, but new successful executions populate all
    # three fields and the deterministic quality gate treats their absence as
    # unverified provenance.
    reproducibility: dict = field(default_factory=dict)
    state_revision: int | None = None
    state_hash: str = ""
    validation_failure: str | None = None

    CONTRACT_NAME: ClassVar[str] = "ExecutionResult"
    REQUIRED: ClassVar[dict[str, type | tuple[type, ...]]] = {
        "schema_version": str, "run_id": str, "execution_id": str,
        "status": str, "values_and_units": list,
        "random_seed": (int, type(None)), "parameters": dict, "artifacts": list,
        "stdout_summary": str, "stderr_summary": str, "data_hashes": dict,
        "parameter_hash": str, "downstream_exports": list,
    }

    @classmethod
    def _semantic_errors(cls, data: dict[str, Any]) -> list[str]:
        errors = []
        try:
            minor_version = int(str(data.get("schema_version", "1.0")).split(".", 1)[1])
        except (IndexError, ValueError):
            minor_version = 0
        if data.get("status") not in {"succeeded", "failed", "cancelled", "timed_out"}:
            errors.append("status must be succeeded, failed, cancelled, or timed_out")
        if not data.get("execution_id"):
            errors.append("execution_id must not be empty")
        if minor_version >= 1:
            if not data.get("subproblem_id"):
                errors.append("execution requires subproblem_id")
            reproducibility = data.get("reproducibility") or {}
            if reproducibility.get("mode") not in {
                "seeded", "deterministic_no_rng", "unseeded_random",
            }:
                errors.append("execution requires a recognized reproducibility.mode")
            revision = data.get("state_revision")
            if not isinstance(revision, int) or isinstance(revision, bool) or revision < 0:
                errors.append("execution requires a non-negative state_revision")
            if not data.get("state_hash"):
                errors.append("execution requires state_hash")
            if not data.get("data_hashes"):
                errors.append("execution requires data_hashes")
            if not data.get("parameter_hash"):
                errors.append("execution requires parameter_hash")
        if data.get("status") == "succeeded":
            reproducibility = data.get("reproducibility") or {}
            mode = reproducibility.get("mode")
            if minor_version >= 1:
                if mode not in {"seeded", "deterministic_no_rng"}:
                    errors.append(
                        "successful execution requires reproducibility.mode "
                        "seeded or deterministic_no_rng"
                    )
                if mode == "seeded" and data.get("random_seed") is None:
                    errors.append("seeded execution requires random_seed")
            elif data.get("random_seed") is None:
                errors.append("successful v1.0 execution requires random_seed")
            if minor_version < 1 and not data.get("parameter_hash"):
                errors.append("successful execution requires parameter_hash")
        return errors


@dataclass
class RepairRequest(Contract):
    gate_id: str = ""
    failure_type: str = ""
    affected_state_ids: list = field(default_factory=list)
    expected: Any = None
    actual: Any = None
    evidence: list = field(default_factory=list)
    allowed_repairs: list = field(default_factory=list)
    retry_budget: int = 0

    CONTRACT_NAME: ClassVar[str] = "RepairRequest"
    REQUIRED: ClassVar[dict[str, type | tuple[type, ...]]] = {
        "schema_version": str, "gate_id": str, "failure_type": str,
        "affected_state_ids": list, "expected": object, "actual": object,
        "evidence": list, "allowed_repairs": list, "retry_budget": int,
    }


CONTRACT_TYPES = {
    "task_packet": TaskPacket,
    "decision_packet": DecisionPacket,
    "execution_result": ExecutionResult,
    "repair_request": RepairRequest,
}


def validate_contract(data: dict[str, Any], contract_type: str | type[Contract]) -> Contract:
    cls = CONTRACT_TYPES.get(contract_type) if isinstance(contract_type, str) else contract_type
    if cls is None:
        raise ValueError(f"unknown contract type: {contract_type}")
    return cls.from_dict(data)
