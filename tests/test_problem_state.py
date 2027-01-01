import json
import tempfile
import unittest
from pathlib import Path

from problem_state import (
    ProblemState,
    extract_subproblem_specs,
    infer_dependency_graph,
)


PROBLEM = """问题一：估计需求参数并输出需求率。
给定历史数据，建立参数估计模型。

问题二：独立分析运输网络的连通性。
本问无需使用前问结果。

问题三：综合优化与稳健性评价。
根据问题一的需求率和问题二的网络结果，建立稳健优化模型。
"""


class ProblemStateTests(unittest.TestCase):
    def test_dependency_graph_does_not_force_linear_chain(self):
        specs = extract_subproblem_specs(PROBLEM)
        graph = infer_dependency_graph(specs)
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(nodes["Q1"]["depends_on"], [])
        self.assertEqual(nodes["Q2"]["depends_on"], [])
        self.assertEqual(nodes["Q3"]["depends_on"], ["Q1", "Q2"])
        self.assertEqual(graph["execution_layers"], [["Q1", "Q2"], ["Q3"]])

    def test_llm_edges_are_sanitized_to_earlier_nodes(self):
        specs = extract_subproblem_specs(PROBLEM)

        def fake_analyzer(_prompt):
            return json.dumps({"nodes": [
                {"id": "Q1", "depends_on": ["Q3"], "role": "extension"},
                {"id": "Q2", "depends_on": [], "role": "independent"},
                {"id": "Q3", "depends_on": ["Q1", "Q2"], "role": "evaluation"},
            ]})

        graph = infer_dependency_graph(specs, analyzer=fake_analyzer)
        nodes = {node["id"]: node for node in graph["nodes"]}
        self.assertEqual(nodes["Q1"]["depends_on"], [])
        self.assertEqual(nodes["Q3"]["depends_on"], ["Q1", "Q2"])

    def test_llm_cannot_remove_explicit_problem_reference(self):
        specs = extract_subproblem_specs(PROBLEM)

        def fake_analyzer(_prompt):
            return json.dumps({"nodes": [
                {"id": "Q1", "depends_on": [], "role": "foundation"},
                {"id": "Q2", "depends_on": [], "role": "independent"},
                {"id": "Q3", "depends_on": [], "role": "evaluation"},
            ]})

        graph = infer_dependency_graph(specs, analyzer=fake_analyzer)
        q3 = next(node for node in graph["nodes"] if node["id"] == "Q3")
        self.assertEqual(q3["depends_on"], ["Q1", "Q2"])
        self.assertEqual(q3["role"], "evaluation")

    def test_state_registers_and_validates_numeric_lineage(self):
        state = ProblemState.create("2026-A", PROBLEM)
        state.register_blueprint("Q1", {
            "model_name": "Demand estimator",
            "variables": ["lambda: demand rate (requests/hour)"],
            "assumptions": ["Demand is stationary in each time window"],
            "inheritance": {},
        })
        q1_result = state.register_results("Q1", {
            "algorithms_used": ["fitglm"],
            "key_metrics": {"demand_rate": 12.5},
            "metrics_manifest": [{
                "name": "demand_rate", "value": 12.5,
                "unit": "requests/hour", "role": "derived_kpi",
            }],
        })
        self.assertEqual(q1_result["state_outputs"][0]["metric_id"], "Q1.demand_rate")

        state.register_blueprint("Q3", {
            "model_name": "Robust network optimizer",
            "variables": ["x_ij: allocation decision"],
            "assumptions": ["Network capacity is bounded"],
            "inheritance": {
                "depends_on": ["Q1", "Q2"],
                "upstream_inputs": [{
                    "metric_id": "Q1.demand_rate", "value": 12.5,
                    "unit": "requests/hour", "binding": "lambda_input",
                }],
                "new_variables": ["x_ij"],
                "new_constraints": ["capacity constraint"],
                "upgrade_reason": "Convert estimates into robust decisions",
            },
        })
        state.register_results("Q3", {"key_metrics": {"objective": 88.0}})
        violations = state.validate_lineage()
        self.assertFalse(any(v["type"] == "CROSS_SUBPROBLEM_VALUE_MISMATCH" for v in violations))
        edge = next(e for e in state.data["numerical_lineage"] if e["metric_id"] == "Q1.demand_rate")
        self.assertEqual(edge["value"], 12.5)
        self.assertTrue(edge["resolved"])

    def test_mismatch_and_missing_binding_are_detected(self):
        state = ProblemState.create("2026-A", PROBLEM)
        state.register_results("Q1", {"key_metrics": {"demand_rate": 12.5}})
        state.register_results("Q2", {"key_metrics": {"connectivity": 0.8}})
        state.register_blueprint("Q3", {
            "model_name": "Optimizer", "variables": [], "assumptions": [],
            "inheritance": {"upstream_inputs": [{
                "metric_id": "Q1.demand_rate", "value": 10.0,
            }]},
        })
        violations = state.validate_lineage()
        self.assertTrue(any(v["type"] == "CROSS_SUBPROBLEM_VALUE_MISMATCH" for v in violations))

        state.node("Q3")["contract"]["upstream_inputs"] = []
        violations = state.validate_lineage()
        self.assertTrue(any(v["type"] == "MISSING_UPSTREAM_BINDING" for v in violations))

    def test_missing_solved_dependency_binding_is_added_deterministically(self):
        state = ProblemState.create("case", PROBLEM)
        for qid, name, value in (("Q1", "demand", 12), ("Q2", "budget", 8)):
            state.register_results(qid, {
                "metrics_manifest": [{"name": name, "value": value, "unit": "u"}]
            })
        state.register_blueprint("Q3", {
            "variables": [], "assumptions": [],
            "inheritance": {
                "upstream_inputs": [{
                    "metric_id": "Q1.demand", "source_subproblem": "Q1",
                    "binding": "demand", "value": 12, "unit": "u",
                }]
            },
        })
        missing = [
            violation for violation in state.validate_lineage()
            if violation["type"] == "MISSING_UPSTREAM_BINDING"
        ]
        self.assertEqual([], missing)
        sources = {
            item["source_subproblem"]
            for item in state.node("Q3")["contract"]["upstream_inputs"]
        }
        self.assertEqual({"Q1", "Q2"}, sources)

    def test_structured_symbol_objects_keep_their_real_symbols(self):
        state = ProblemState.create("case", "问题一：求解。")
        state.register_blueprint("Q1", {
            "variables": [
                {"symbol": "d_1", "definition": "inspection decision", "unit": ""},
                {"symbol": "d_2", "definition": "second decision", "unit": ""},
            ],
            "parameters": [
                {"symbol": "c_t", "definition": "testing cost", "unit": "元/件"},
            ],
            "assumptions": [], "inheritance": {},
        })
        self.assertEqual(
            ["d_1", "d_2"],
            [row["symbol"] for row in state.node("Q1")["contract"]["variables"]],
        )
        self.assertEqual("元/件", state.data["global_contract"]["parameters"]["c_t"]["unit"])
        self.assertEqual([], state.data["contract_violations"])

    def test_matlab_loader_and_atomic_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            state = ProblemState.create("2026-A", PROBLEM, path=path)
            state.register_results("Q1", {"key_metrics": {"demand_rate": 12.5}})
            loader = state.export_matlab_loader("Q3", tmp)
            self.assertIsNotNone(loader)
            text = loader.read_text("utf-8")
            self.assertIn("upstream_Q1_demand_rate = 12.5", text)
            loaded = ProblemState.load(path)
            self.assertEqual(loaded.node("Q1")["contract"]["outputs"][0]["value"], 12.5)

    def test_global_data_and_parameter_contract_are_persisted(self):
        state = ProblemState.create("case", PROBLEM)
        state.register_data_contract({
            "files": [{"name": "input.csv", "rows": 10}],
            "variables": [{"name": "demand", "unit": "requests/hour"}],
            "summary_text": "ten observations",
        })
        state.register_blueprint("Q1", {
            "variables": ["x: decision"],
            "parameters": ["lambda: demand rate (requests/hour), estimated"],
            "assumptions": [], "inheritance": {},
        })
        context = state.context_for("Q2")
        self.assertEqual(context["global_contract"]["data_sources"][0]["name"], "input.csv")
        self.assertIn("lambda", context["global_contract"]["parameters"])


if __name__ == "__main__":
    unittest.main()
