import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from agent2 import serialize_evidence, serialize_evidence_bundle
from agent3 import (
    _load_llm_json, _normalize_visualizations,
    generate_and_fix_matlab, reason_model,
)
from codex_checkpoints import CodexCheckpointSession
from codex_contracts import (
    CONTRACT_SCHEMA_VERSION, ContractValidationError, DecisionPacket,
    ExecutionResult, TaskPacket, canonical_hash,
)
from codex_gateway import CodexGateway, GatewayConfig
from Modeling_Workbench import _capture_matlab_execution
from problem_state import ProblemState
from quality_gates import run_quality_gates


def task_packet(run_id="run-1", revision=0):
    return {
        "schema_version": CONTRACT_SCHEMA_VERSION, "run_id": run_id,
        "task_type": "pre_modeling_checkpoint", "problem_statement": "问题一：求 x。",
        "subproblem_id": "GLOBAL", "dependency_ids": [], "state_revision": revision,
        "global_symbols": {}, "global_assumptions": [], "upstream_results": [],
        "evidence_bundle": [], "allowed_tools": [], "allowed_files": [],
        "acceptance_criteria": [],
    }


def decision_for(packet):
    return {
        "schema_version": CONTRACT_SCHEMA_VERSION, "run_id": packet["run_id"],
        "base_state_revision": packet["state_revision"], "inherited_items": [],
        "new_variables": [], "new_constraints": [],
        "selected_approach": {"name": "baseline"}, "rejected_approaches": [],
        "evidence_ids": [], "execution_requests": [], "expected_outputs": [],
        "risks": [], "uncertainties": [], "downstream_contract": {},
    }


class ContractTests(unittest.TestCase):
    def test_compact_visualization_strings_are_normalized(self):
        rows = _normalize_visualizations(["成本对比", "灵敏度曲线"], "optimization")
        self.assertEqual(rows[0]["title_cn"], "成本对比")
        self.assertEqual(rows[0]["index"], 1)
        self.assertIsInstance(rows[1]["variables_to_plot"], list)

    def test_failed_code_generation_never_returns_a_stale_path(self):
        with patch("agent3.code_model", return_value=None):
            result = generate_and_fix_matlab(
                {"domain": "statistics", "model_name": "test", "visualizations": []},
                "stale-path-regression",
            )
        self.assertIsNone(result)

    def test_reasoner_compacts_an_incomplete_first_response(self):
        repaired = json.dumps({
            "domain": "statistics", "model_name": "binomial", "variables": [],
            "parameters": [], "assumptions": [], "formulas": [], "pseudo_code": "solve",
            "inheritance": {}, "visualizations": [],
        })
        with patch("agent3.call_gemini_sync", side_effect=['{"domain":', repaired]) as call:
            result = reason_model("problem", "evidence")
        self.assertNotIn("error", result)
        self.assertEqual(result["model_name"], "binomial")
        self.assertEqual(call.call_count, 2)

    def test_llm_json_parser_repairs_latex_newlines_and_trailing_commas(self):
        raw = 'prefix ```json\n{"formulas":["\\min \\sum x",],"pseudo":"a\nb",}\n``` suffix'
        parsed = _load_llm_json(raw)
        self.assertEqual(parsed["formulas"], ["\\min \\sum x"])
        self.assertEqual(parsed["pseudo"], "a\nb")

    def test_required_fields_are_rejected_and_extra_fields_survive(self):
        invalid = task_packet()
        invalid.pop("state_revision")
        with self.assertRaises(ContractValidationError):
            TaskPacket.from_dict(invalid)
        valid = task_packet()
        valid["future_field"] = {"kept": True}
        self.assertEqual(TaskPacket.from_dict(valid).to_dict()["future_field"], {"kept": True})

    def test_execution_result_requires_reproducibility_metadata(self):
        base = {
            "schema_version": CONTRACT_SCHEMA_VERSION, "run_id": "r", "execution_id": "e",
            "subproblem_id": "Q1",
            "status": "succeeded", "values_and_units": [], "random_seed": 42,
            "parameters": {}, "artifacts": [], "stdout_summary": "", "stderr_summary": "",
            "data_hashes": {"input": "hash"}, "parameter_hash": "hash",
            "downstream_exports": [], "state_revision": 0, "state_hash": "",
        }
        with self.assertRaises(ContractValidationError) as caught:
            ExecutionResult.from_dict(base)
        self.assertIn("reproducibility.mode", str(caught.exception))
        self.assertIn("state_hash", str(caught.exception))

    def test_execution_result_v1_0_remains_readable_but_unverified(self):
        legacy = {
            "schema_version": "1.0", "run_id": "r", "execution_id": "legacy-e",
            "status": "succeeded", "values_and_units": [], "random_seed": 42,
            "parameters": {}, "artifacts": [], "stdout_summary": "", "stderr_summary": "",
            "data_hashes": {"input": "hash"}, "parameter_hash": "hash",
            "downstream_exports": [],
        }
        parsed = ExecutionResult.from_dict(legacy)
        self.assertEqual(parsed.execution_id, "legacy-e")
        self.assertEqual(parsed.reproducibility, {})
        state = ProblemState.create("case", "问题一：输出结果。")
        state.record_execution(parsed)
        report = run_quality_gates(state)
        failures = report["gates"]["reproducibility"]["failures"]
        self.assertEqual(failures[0]["type"], "NON_REPRODUCIBLE_EXECUTION")

    def test_execution_json_schema_rejects_unlocked_v1_1_failure(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        packet = {
            "schema_version": "1.1", "run_id": "r", "execution_id": "failed-e",
            "subproblem_id": "Q1",
            "status": "failed", "values_and_units": [], "random_seed": None,
            "parameters": {}, "artifacts": [], "stdout_summary": "", "stderr_summary": "boom",
            "data_hashes": {}, "parameter_hash": "", "downstream_exports": [],
        }
        schema_path = Path(__file__).parents[1] / "schemas" / "execution_result.schema.json"
        schema = json.loads(schema_path.read_text("utf-8"))
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(packet, schema)
        with self.assertRaises(ContractValidationError):
            ExecutionResult.from_dict(packet)

    def test_execution_json_schema_rejects_unseeded_success(self):
        try:
            import jsonschema
        except ImportError:
            self.skipTest("jsonschema is not installed")
        packet = {
            "schema_version": "1.1", "run_id": "r", "execution_id": "e",
            "subproblem_id": "Q1", "status": "succeeded",
            "values_and_units": [], "random_seed": None, "parameters": {},
            "artifacts": [], "stdout_summary": "", "stderr_summary": "",
            "data_hashes": {"input": "hash"}, "parameter_hash": "hash",
            "downstream_exports": [],
            "reproducibility": {"mode": "unseeded_random"},
            "state_revision": 0, "state_hash": "hash",
        }
        schema_path = Path(__file__).parents[1] / "schemas" / "execution_result.schema.json"
        schema = json.loads(schema_path.read_text("utf-8"))
        with self.assertRaises(jsonschema.ValidationError):
            jsonschema.validate(packet, schema)
        with self.assertRaises(ContractValidationError):
            ExecutionResult.from_dict(packet)


class ProblemStateV2Tests(unittest.TestCase):
    def test_old_state_is_migrated_without_losing_fields(self):
        old = {
            "schema_version": "problem-state-v1", "problem_id": "old",
            "dependency_graph": {"nodes": [], "execution_layers": []},
            "global_contract": {"symbols": {}, "parameters": {}, "assumptions": []},
            "subproblems": {}, "numerical_lineage": [], "contract_violations": [],
            "legacy_extension": {"preserve": True},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "old.json"
            path.write_text(json.dumps(old), "utf-8")
            state = ProblemState.load(path)
        self.assertEqual(state.data["schema_version"], "problem-state-v2")
        self.assertEqual(state.revision, 0)
        self.assertEqual(state.data["legacy_extension"], {"preserve": True})
        self.assertIn("evidence_registry", state.data)

    def test_revision_increments_and_stale_decision_is_rejected(self):
        state = ProblemState.create("case", "问题一：求解。")
        initial = state.revision
        state.register_data_contract({"files": [], "variables": [], "summary_text": ""})
        self.assertEqual(state.revision, initial + 1)
        stale = decision_for({"run_id": "r", "state_revision": initial})
        snapshot = json.dumps(state.data, sort_keys=True)
        with self.assertRaisesRegex(ValueError, "stale decision"):
            state.apply_decision(stale)
        self.assertEqual(json.dumps(state.data, sort_keys=True), snapshot)


class EvidenceBoundaryTests(unittest.TestCase):
    def test_evidence_serialization_preserves_source_and_transfer_rules(self):
        chunk = {
            "source_path": "MCMICM/2024/paper.md", "filename": "paper.md", "year": 2024,
            "heading_path": "Optimization", "chunk_index": 2, "score": 0.91,
            "_transferable_aspects": ["multi-objective structure"],
            "_non_transferable_aspects": ["paper-specific coefficient"],
            "_evidence_role": "cross_domain",
        }
        row = serialize_evidence(chunk)
        self.assertTrue(row["source_id"].startswith("ev-"))
        self.assertEqual(row["competition"], "MCMICM")
        self.assertEqual(row["year"], 2024)
        self.assertEqual(row["non_transferable_values"], ["paper-specific coefficient"])
        bundle = serialize_evidence_bundle({"chunks": [chunk, chunk], "creative_evidence": {}})
        self.assertEqual(len(bundle), 1)


class GatewayAndCheckpointTests(unittest.TestCase):
    def test_disabled_checkpoint_is_a_strict_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：求解。")
            gateway = CodexGateway(GatewayConfig(enabled=False, backend="disabled"))
            session = CodexCheckpointSession(state, "问题一：求解。", tmp, gateway=gateway)
            before = json.dumps(state.data, sort_keys=True)
            self.assertIsNone(session.pre_modeling_checkpoint())
            self.assertEqual(json.dumps(state.data, sort_keys=True), before)
            self.assertEqual(list(Path(tmp).iterdir()), [])

    def test_fake_backend_complete_loop_writes_isolated_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            gateway = CodexGateway(
                GatewayConfig(enabled=True, backend="fake", timeout_seconds=1, max_retries=0),
                fake_responder=decision_for,
            )
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp, gateway=gateway, run_id="fake-loop",
            )
            pre = session.pre_modeling_checkpoint()
            self.assertTrue(pre.success)
            script = Path(tmp) / "model.m"
            script.write_text("rng(42);\nx = 1;\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            execution = session.execution_result("Q1", raw_result, script, {"alpha": 1})
            state.register_results("Q1", raw_result["results_summary"], execution)
            self.assertEqual(state.data["execution_history"][0]["execution_id"], execution["execution_id"])
            self.assertEqual(state.data["artifact_manifest"][0]["execution_id"], execution["execution_id"])
            post = session.post_assembly_checkpoint("结果为 [[metric:Q1.x=1]]。")
            self.assertTrue(post["quality_gate_report"]["passed"])
            run_dir = Path(tmp) / "fake-loop"
            self.assertTrue((run_dir / "task_packet.json").exists())
            self.assertTrue((run_dir / "problem_state.json").exists())
            self.assertTrue((run_dir / "decisions" / "post_assembly_checkpoint.json").exists())
            self.assertTrue((run_dir / "events.jsonl").exists())
            self.assertTrue((run_dir / "manifest.json").exists())

    def test_timeout_returns_structured_error_without_touching_state(self):
        def slow(packet):
            time.sleep(0.08)
            return decision_for(packet)

        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：求解。")
            before = json.dumps(state.data, sort_keys=True)
            gateway = CodexGateway(
                GatewayConfig(enabled=True, backend="fake", timeout_seconds=0.01, max_retries=0),
                fake_responder=slow,
            )
            response = gateway.run(
                "pre_modeling_checkpoint", task_packet("timeout", state.revision),
                workspace=tmp,
            )
            self.assertFalse(response.success)
            self.assertEqual(response.error.category, "timeout")
            self.assertEqual(json.dumps(state.data, sort_keys=True), before)

    def test_pre_cancelled_request_is_not_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            cancelled = threading.Event()
            cancelled.set()
            gateway = CodexGateway(
                GatewayConfig(enabled=True, backend="fake", timeout_seconds=1, max_retries=2),
                fake_responder=decision_for,
            )
            response = gateway.run(
                "pre_modeling_checkpoint", task_packet("cancelled"),
                workspace=tmp, cancel_event=cancelled,
            )
            self.assertFalse(response.success)
            self.assertEqual(response.error.category, "cancelled")
            self.assertEqual(response.attempts, 1)

    def test_apply_mode_rejects_revision_changed_during_backend_call(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：求解。")

            def racing_responder(packet):
                state.register_data_contract({"files": [], "variables": [], "summary_text": "race"})
                return decision_for(packet)

            gateway = CodexGateway(
                GatewayConfig(enabled=True, backend="fake", timeout_seconds=1, max_retries=0),
                fake_responder=racing_responder,
            )
            session = CodexCheckpointSession(
                state, "问题一：求解。", tmp, gateway=gateway,
                run_id="stale", mode="apply",
            )
            response = session.pre_modeling_checkpoint()
            self.assertFalse(response.success)
            self.assertEqual(response.error.category, "stale_state")
            self.assertNotIn("codex_decisions", state.data)

    def test_disabled_gateway_still_records_execution_and_runs_final_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            gateway = CodexGateway(GatewayConfig(enabled=False, backend="disabled"))
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp, gateway=gateway,
            )
            script = Path(tmp) / "deterministic.m"
            script.write_text("x = 1;\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }

            summary, execution, error = _capture_matlab_execution(
                state, session, "Q1", raw_result, script, {}, [], "failed",
            )

            self.assertIsNone(error)
            self.assertEqual(summary["execution_id"], execution["execution_id"])
            self.assertEqual(execution["reproducibility"]["mode"], "deterministic_no_rng")
            self.assertIsNone(execution["random_seed"])
            self.assertEqual(len(state.data["execution_history"]), 1)
            report = session.evaluate_quality_gates("[[metric:Q1.x=1]]")
            self.assertTrue(report["passed"])
            self.assertTrue(state.data["quality_gate_status"]["deterministic_final"]["passed"])
            self.assertEqual(list(Path(tmp).glob("*/manifest.json")), [])

    def test_failed_matlab_attempt_is_preserved_without_publishing_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "failed.m"
            script.write_text("rng(42);\nerror('boom');\n", "utf-8")
            raw_result = {
                "success": False, "output": "", "error": "boom",
                "results_summary": None,
            }

            summary, execution, error = _capture_matlab_execution(
                state, session, "Q1", raw_result, script, {}, [], "matlab_failed",
            )

            self.assertIsNone(summary)
            self.assertIsNone(error)
            self.assertEqual(execution["status"], "failed")
            self.assertEqual(state.data["execution_history"][0]["status"], "failed")
            self.assertEqual(state.node("Q1")["contract"]["outputs"], [])
            self.assertEqual(state.node("Q1")["status"], "failed")

    def test_malformed_results_summary_becomes_a_failed_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "malformed.m"
            script.write_text("x = 1;\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": ["not", "an", "object"],
            }

            summary, execution, error = _capture_matlab_execution(
                state, session, "Q1", raw_result, script, {}, [], "invalid_export",
            )

            self.assertIsNone(summary)
            self.assertIsNone(error)
            self.assertEqual(execution["status"], "failed")
            self.assertEqual(
                execution["validation_failure"], "missing_or_invalid_results_summary",
            )
            self.assertEqual(state.node("Q1")["status"], "failed")

    def test_failed_rerun_clears_old_outputs_and_downstream_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            problem = "问题一：输出 x。\n问题二：根据问题一结果优化。"
            state = ProblemState.create("case", problem)
            session = CodexCheckpointSession(
                state, problem, tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("rng(42);\nx = 1;\n", "utf-8")
            success = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            _capture_matlab_execution(
                state, session, "Q1", success, script, {}, [], "failed",
            )
            state.register_blueprint("Q2", {
                "variables": [], "assumptions": [],
                "inheritance": {"upstream_inputs": [{"metric_id": "Q1.x"}]},
            })
            state.register_results("Q2", {"key_metrics": {"y": 2}})
            self.assertTrue(any(edge["from_subproblem"] == "Q1" for edge in state.data["numerical_lineage"]))

            failed = {
                "success": False, "output": "", "error": "boom",
                "results_summary": None,
            }
            _capture_matlab_execution(
                state, session, "Q1", failed, script, {}, [], "rerun_failed",
            )

            self.assertEqual(state.node("Q1")["contract"]["outputs"], [])
            self.assertFalse(any(
                edge.get("from_subproblem") == "Q1" or edge.get("to_subproblem") == "Q1"
                for edge in state.data["numerical_lineage"]
            ))
            self.assertEqual(
                [row["status"] for row in state.data["execution_history"]],
                ["succeeded", "failed"],
            )

    def test_unseeded_random_success_is_rejected_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "random.m"
            script.write_text("x = rand;\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 0.5}},
            }

            summary, execution, error = _capture_matlab_execution(
                state, session, "Q1", raw_result, script, {}, [], "failed",
            )

            self.assertIsNone(summary)
            self.assertEqual(execution["status"], "failed")
            self.assertIn("failed execution cannot publish", error)
            self.assertEqual(state.data["execution_history"][0]["status"], "failed")
            self.assertEqual(
                state.data["execution_history"][0]["validation_failure"],
                "unseeded_random_execution",
            )
            self.assertEqual(state.node("Q1")["status"], "failed")

    def test_randomness_scanner_ignores_comments_and_strings(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "comments.m"
            script.write_text(
                "% rand() is not executed\nlabel = 'rng(9)';\n"
                'label2 = "rand()";\nx = 1;\n',
                "utf-8",
            )
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            execution = session.execution_result("Q1", raw_result, script, {})
            self.assertEqual(execution["reproducibility"]["mode"], "deterministic_no_rng")
            self.assertIsNone(execution["random_seed"])

    def test_randomness_scanner_handles_transpose_before_char_vector(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "transpose.m"
            script.write_text("x=A'; y=rand; label='foo';\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"y": 0.5}},
            }
            execution = session.execution_result("Q1", raw_result, script, {})
            self.assertEqual(execution["status"], "failed")
            self.assertEqual(execution["reproducibility"]["mode"], "unseeded_random")

    def test_pre_execution_state_token_and_generated_data_are_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("rng(42);\nx = 1;\n", "utf-8")
            generated_data = Path(tmp) / "attachment1.csv"
            generated_data.write_text("x\n1\n", "utf-8")
            base_state = session.capture_execution_state()
            state.register_data_contract({"files": [], "variables": [], "summary_text": "changed"})
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            execution = session.execution_result(
                "Q1", raw_result, script, {}, [generated_data], base_state=base_state,
            )

            self.assertIn(generated_data.resolve().as_posix(), execution["data_hashes"])
            generated_data.write_text("x\n2\n", "utf-8")
            changed_input_execution = session.execution_result(
                "Q1", raw_result, script, {}, [generated_data], base_state=base_state,
            )
            self.assertNotEqual(
                execution["execution_id"], changed_input_execution["execution_id"],
            )
            with self.assertRaisesRegex(ValueError, "stale execution"):
                state.register_results("Q1", raw_result["results_summary"], execution)

    def test_tampered_summary_is_rejected_before_state_mutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("rng(42);\nx = 1;\n", "utf-8")
            original = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            execution = session.execution_result("Q1", original, script, {})
            tampered = {"key_metrics": {"x": 2}}

            with self.assertRaisesRegex(ValueError, "value mismatch"):
                state.register_results("Q1", tampered, execution)
            self.assertEqual(state.data["execution_history"], [])
            self.assertEqual(state.node("Q1")["contract"]["outputs"], [])

    def test_execution_cannot_be_replayed_into_another_subproblem(self):
        with tempfile.TemporaryDirectory() as tmp:
            problem = "问题一：输出 x。\n问题二：也输出 x。"
            state = ProblemState.create("case", problem)
            session = CodexCheckpointSession(
                state, problem, tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("x = 1;\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            execution = session.execution_result("Q1", raw_result, script, {})

            with self.assertRaisesRegex(ValueError, "subproblem mismatch"):
                state.register_results("Q2", raw_result["results_summary"], execution)
            self.assertEqual(state.node("Q2")["contract"]["outputs"], [])
            self.assertEqual(state.data["execution_history"], [])

    def test_quality_gate_detects_output_tampering_after_registration(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("rng(42);\nx = 1;\n", "utf-8")
            raw_result = {
                "success": True, "output": "ok", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            execution = session.execution_result("Q1", raw_result, script, {})
            state.register_results("Q1", raw_result["results_summary"], execution)
            state.node("Q1")["contract"]["outputs"][0]["value"] = 99

            report = run_quality_gates(state)
            self.assertFalse(report["passed"])
            failures = report["gates"]["execution_claims"]["failures"]
            self.assertEqual(failures[0]["type"], "EXECUTION_OUTPUT_MISMATCH")

    def test_stale_execution_cannot_erase_newer_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("rng(42);\nx = 1;\n", "utf-8")
            stale_raw = {
                "success": True, "output": "old", "error": "",
                "results_summary": {"key_metrics": {"x": 1}},
            }
            stale_execution = session.execution_result("Q1", stale_raw, script, {})
            state.register_results("Q1", {"key_metrics": {"x": 7}})

            class StaleSession:
                @staticmethod
                def execution_result(*_args, **_kwargs):
                    return stale_execution

            summary, _execution, error = _capture_matlab_execution(
                state, StaleSession(), "Q1", stale_raw, script, {}, [], "failed",
            )
            self.assertIsNone(summary)
            self.assertIn("stale execution", error)
            self.assertEqual(state.node("Q1")["contract"]["outputs"][0]["value"], 7)
            self.assertEqual(state.data["execution_history"][0]["execution_id"], stale_execution["execution_id"])

    def test_contract_build_failure_cannot_erase_newer_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            state = ProblemState.create("case", "问题一：输出结果。")
            session = CodexCheckpointSession(
                state, "问题一：输出结果。", tmp,
                gateway=CodexGateway(GatewayConfig(enabled=False, backend="disabled")),
            )
            script = Path(tmp) / "model.m"
            script.write_text("x = 1;\n", "utf-8")
            base_state = session.capture_execution_state()
            state.register_results("Q1", {"key_metrics": {"x": 7}})

            class BrokenSession:
                @staticmethod
                def execution_result(*_args, **_kwargs):
                    raise OSError("script vanished")

                @staticmethod
                def capture_execution_state():
                    return session.capture_execution_state()

            summary, execution, error = _capture_matlab_execution(
                state, BrokenSession(), "Q1",
                {"success": False, "results_summary": None},
                script, {}, [], "failed", base_state=base_state,
            )
            self.assertIsNone(summary)
            self.assertIsNone(execution)
            self.assertIn("stale execution", error)
            self.assertEqual(state.node("Q1")["contract"]["outputs"][0]["value"], 7)

    def test_unlocked_legacy_failure_cannot_invalidate_current_results(self):
        state = ProblemState.create("case", "问题一：输出结果。")
        state.register_results("Q1", {"key_metrics": {"x": 7}})
        legacy_failure = ExecutionResult.from_dict({
            "schema_version": "1.0", "run_id": "r", "execution_id": "legacy-f",
            "status": "failed", "values_and_units": [], "random_seed": None,
            "parameters": {}, "artifacts": [], "stdout_summary": "", "stderr_summary": "boom",
            "data_hashes": {}, "parameter_hash": "", "downstream_exports": [],
        })

        with self.assertRaisesRegex(ValueError, "unlocked execution"):
            state.invalidate_results("Q1", "failed", legacy_failure)
        self.assertEqual(state.node("Q1")["contract"]["outputs"][0]["value"], 7)


class QualityGateTests(unittest.TestCase):
    def test_incomplete_subproblem_prevents_final_approval(self):
        state = ProblemState.create(
            "case", "问题一：输出 x。\n问题二：根据问题一继续分析。",
        )
        state.register_results("Q1", {"key_metrics": {"x": 1}})
        state.invalidate_results("Q2", "execution_failed")

        report = run_quality_gates(state)
        self.assertFalse(report["passed"])
        failures = report["gates"]["subproblem_completion"]["failures"]
        self.assertEqual(failures[0]["subproblem"], "Q2")
        self.assertEqual(failures[0]["type"], "SUBPROBLEM_NOT_SOLVED")

    def test_lineage_mismatch_emits_bounded_repair_request(self):
        problem = "问题一：输出需求。\n问题二：根据问题一结果优化。"
        state = ProblemState.create("case", problem)
        state.register_results("Q1", {"key_metrics": {"demand": 12.5}})
        state.register_blueprint("Q2", {
            "variables": [], "assumptions": [],
            "inheritance": {"upstream_inputs": [{
                "metric_id": "Q1.demand", "value": 10.0,
            }]},
        })
        report = run_quality_gates(state)
        self.assertFalse(report["passed"])
        lineage = next(row for row in report["repair_requests"] if row["gate_id"] == "numeric_lineage")
        self.assertEqual(lineage["failure_type"], "CROSS_SUBPROBLEM_VALUE_MISMATCH")
        self.assertGreater(lineage["retry_budget"], 0)
        self.assertIn("repair only affected state records", lineage["allowed_repairs"])


if __name__ == "__main__":
    unittest.main()
