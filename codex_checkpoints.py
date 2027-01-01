"""Optional Agent0-owned Codex checkpoints and the P0 shadow-mode loop."""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from pathlib import Path

from codex_contracts import (
    CONTRACT_SCHEMA_VERSION, ExecutionResult, TaskPacket, canonical_hash, file_sha256,
)
from codex_gateway import CodexGateway, GatewayError, GatewayResponse
from problem_state import ProblemState
from quality_gates import run_quality_gates
from run_audit import RunAudit


_RNG_SEED_RE = re.compile(r"\brng\s*\(\s*(\d+)\s*\)", re.IGNORECASE)
_RANDOM_CALL_RE = re.compile(
    r"\b(?:rand|randn|randi|randperm|datasample|randsample|cvpartition|"
    r"normrnd|unifrnd|poissrnd|binornd|mvnrnd|lhsdesign|bootstrp|crossval|"
    r"kmeans|ga|particleswarm|simulannealbnd)\b",
    re.IGNORECASE,
)


def _matlab_executable_text(code: str) -> str:
    """Remove strings/comments before scanning MATLAB randomness controls."""
    executable = []
    for raw_line in code.splitlines():
        output = []
        index = 0
        quote = None
        previous_code = ""
        while index < len(raw_line):
            char = raw_line[index]
            if quote == '"':
                if char == '"' and index + 1 < len(raw_line) and raw_line[index + 1] == '"':
                    index += 2
                    continue
                if char == '"':
                    quote = None
                index += 1
                continue
            if quote == "'":
                if char == "'" and index + 1 < len(raw_line) and raw_line[index + 1] == "'":
                    index += 2
                    continue
                if char == "'":
                    quote = None
                index += 1
                continue
            if char == "%":
                break
            if char == '"':
                quote = '"'
                output.append(" ")
                index += 1
                continue
            if char == "'":
                # A quote after a value/closing delimiter is MATLAB transpose;
                # after an operator/opening delimiter it starts a char vector.
                if not previous_code or previous_code in "=([{,;:+-*/\\^<>~&|":
                    quote = "'"
                    output.append(" ")
                else:
                    output.append(char)
                    previous_code = char
                index += 1
                continue
            output.append(char)
            if not char.isspace():
                previous_code = char
            index += 1
        executable.append("".join(output))
    return "\n".join(executable)


def _safe_run_id(problem_id: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", problem_id).strip("-.") or "problem"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{stem}-{stamp}"


class CodexCheckpointSession:
    """A single optional control-plane session owned by Agent0."""

    def __init__(self, problem_state: ProblemState, problem_statement: str,
                 runs_root: str | Path, gateway: CodexGateway | None = None,
                 run_id: str | None = None, mode: str | None = None):
        self.state = problem_state
        self.problem_statement = problem_statement
        self.gateway = gateway or CodexGateway()
        self.mode = (mode or os.environ.get("CODEX_CHECKPOINT_MODE", "shadow")).lower()
        self.run_id = run_id or _safe_run_id(str(problem_state.data.get("problem_id", "problem")))
        self.runs_root = Path(runs_root)
        self.audit = RunAudit(self.runs_root, self.run_id) if self.gateway.enabled else None

    @property
    def enabled(self) -> bool:
        return self.gateway.enabled

    def _task_packet(self, task_type: str, subproblem_id: str = "GLOBAL",
                     extra_criteria: list | None = None) -> dict:
        contract = self.state.data.get("global_contract") or {}
        node = self.state.data.get("subproblems", {}).get(subproblem_id, {})
        evidence = list(self.state.data.get("evidence_registry", {}).values())
        packet = TaskPacket(
            schema_version=CONTRACT_SCHEMA_VERSION, run_id=self.run_id,
            task_type=task_type, problem_statement=self.problem_statement,
            subproblem_id=subproblem_id,
            dependency_ids=list(node.get("depends_on") or []),
            state_revision=self.state.revision,
            global_symbols=dict(contract.get("symbols") or {}),
            global_assumptions=list(contract.get("assumptions") or []),
            upstream_results=list(self.state.data.get("numerical_lineage") or []),
            evidence_bundle=evidence,
            allowed_tools=[],
            allowed_files=["problem_state.json", "paper/final.md"],
            acceptance_criteria=list(extra_criteria or []),
        )
        return packet.to_dict()

    def _run(self, task_type: str, criteria: list[str]) -> GatewayResponse | None:
        if not self.enabled:
            return None
        assert self.audit is not None
        self.audit.write_packet("problem_state.json", self.state.data)
        response = self.gateway.run(
            task_type, self._task_packet(task_type, extra_criteria=criteria),
            "schemas/decision_packet.schema.json", self.runs_root,
        )
        if response.success and self.mode == "apply":
            try:
                self.state.apply_decision(response.decision)
                self.audit.write_packet("problem_state.json", self.state.data)
            except ValueError as exc:
                self.audit.log(task_type, "stale_decision_rejected", self.state.revision,
                               error=str(exc))
                return GatewayResponse(
                    False, error=GatewayError("stale_state", str(exc), True, response.attempts),
                    attempts=response.attempts, elapsed_seconds=response.elapsed_seconds,
                )
        return response

    def pre_modeling_checkpoint(self) -> GatewayResponse | None:
        return self._run("pre_modeling_checkpoint", [
            "dependency DAG is acyclic and reflects actual data/model dependencies",
            "global symbols and assumptions are internally consistent",
            "decision remains advisory unless checkpoint mode is apply",
        ])

    def post_assembly_checkpoint(self, paper_text: str) -> dict | None:
        if not self.enabled:
            return None
        assert self.audit is not None
        paper_path = self.audit.run_dir / "paper" / "final.md"
        paper_path.write_text(paper_text, "utf-8")
        self.audit.record_artifact(paper_path, "paper")
        gate_report = self.evaluate_quality_gates(
            paper_text, gate_id="post_assembly",
            output_name="outputs/post_assembly_quality_gate_report.json",
        )
        response = self._run("post_assembly_checkpoint", [
            "cross-subproblem inheritance and narrative are explicit",
            "every numeric claim traces to a successful execution",
            "deterministic quality gates, not Codex, make the final approval",
        ])
        return {"gateway_response": response, "quality_gate_report": gate_report}

    def evaluate_quality_gates(self, paper_text: str | None = None,
                               gate_id: str = "deterministic_final",
                               output_name: str = "outputs/final_quality_gate_report.json") -> dict:
        """Run deterministic gates regardless of the optional Codex backend.

        Execution provenance and final approval belong to the deterministic
        execution plane.  Keeping this method available while the gateway is
        disabled prevents the default production path from silently skipping
        its own acceptance criteria.
        """
        gate_report = run_quality_gates(self.state, paper_text=paper_text)
        self.state.set_quality_gate_status(gate_id, gate_report)
        if self.audit is not None:
            self.audit.write_packet(output_name, gate_report)
            self.audit.write_packet("problem_state.json", self.state.data)
            self.audit.log(
                gate_id, "quality_gate_complete", self.state.revision,
                passed=gate_report["passed"],
                repair_requests=len(gate_report["repair_requests"]),
            )
        return gate_report

    def capture_execution_state(self) -> dict:
        """Capture the state token that an external execution is about to consume."""
        return {
            "state_revision": self.state.revision,
            "state_hash": canonical_hash(self.state.composite_contract()),
        }

    def execution_result(self, subproblem_id: str, matlab_result: dict,
                         script_path: str | Path, parameters: dict,
                         data_files: list[str | Path] | None = None,
                         base_state: dict | None = None) -> dict:
        script = Path(script_path)
        code = script.read_text("utf-8")
        executable_code = _matlab_executable_text(code)
        seed_match = _RNG_SEED_RE.search(executable_code)
        seed = int(seed_match.group(1)) if seed_match else None
        has_random_calls = bool(_RANDOM_CALL_RE.search(executable_code))
        if seed is not None:
            reproducibility = {"mode": "seeded", "seed_source": "matlab_rng"}
        elif has_random_calls:
            reproducibility = {"mode": "unseeded_random", "seed_source": None}
        else:
            reproducibility = {"mode": "deterministic_no_rng", "seed_source": None}
        raw_summary = matlab_result.get("results_summary")
        summary = raw_summary if isinstance(raw_summary, dict) else {}
        values = []
        for row in summary.get("metrics_manifest") or []:
            if isinstance(row, dict):
                values.append({"name": row.get("name"), "value": row.get("value"), "unit": row.get("unit", "")})
        if not values:
            values = [{"name": key, "value": value, "unit": ""} for key, value in (summary.get("key_metrics") or {}).items()]
        hashes = {}
        for item in data_files or []:
            path = Path(item)
            if path.is_file():
                hashes[path.resolve().as_posix()] = file_sha256(path)
        if not hashes:
            hashes["problem_statement"] = canonical_hash(self.problem_statement)
        status = (
            "succeeded"
            if matlab_result.get("success") and isinstance(raw_summary, dict)
            else "failed"
        )
        validation_failure = (
            None if isinstance(raw_summary, dict)
            else "missing_or_invalid_results_summary"
        )
        if status == "succeeded" and reproducibility["mode"] == "unseeded_random":
            status = "failed"
            validation_failure = "unseeded_random_execution"
        state_token = dict(base_state or self.capture_execution_state())
        state_revision = state_token.get("state_revision")
        state_hash = str(state_token.get("state_hash") or "")
        execution_id = "exec-" + canonical_hash({
            "subproblem": subproblem_id, "script": file_sha256(script),
            "results": summary, "data_hashes": hashes,
            "parameter_hash": canonical_hash(parameters or {}),
            "state_revision": state_revision, "state_hash": state_hash,
        })[:20]
        return ExecutionResult(
            schema_version=CONTRACT_SCHEMA_VERSION, run_id=self.run_id,
            execution_id=execution_id, subproblem_id=subproblem_id, status=status,
            values_and_units=values, random_seed=seed,
            parameters=dict(parameters or {}), artifacts=[{
                "path": str(script.resolve()), "sha256": file_sha256(script), "kind": "code",
            }],
            stdout_summary=str(matlab_result.get("output", ""))[-2000:],
            stderr_summary=str(matlab_result.get("error", ""))[-2000:],
            data_hashes=hashes, parameter_hash=canonical_hash(parameters or {}),
            downstream_exports=list(summary.get("state_outputs") or values),
            reproducibility=reproducibility,
            state_revision=state_revision, state_hash=state_hash,
            validation_failure=validation_failure,
        ).validate().to_dict()
