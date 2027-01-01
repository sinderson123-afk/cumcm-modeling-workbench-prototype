import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from FactVerifier import check_cross_subproblem_lineage, validate_and_fix
from agent3 import _inject_upstream_loader, _normalize_inheritance
from agent4 import _build_progression_bridge, merge_subproblem_results


class CrossSubproblemPipelineTests(unittest.TestCase):
    def test_agent3_normalizes_inheritance_contract(self):
        contract = {
            "current_subproblem": {"id": "Q2", "depends_on": ["Q1"]}
        }
        blueprint = _normalize_inheritance({"model_name": "extended"}, contract)
        self.assertEqual(blueprint["inheritance"]["depends_on"], ["Q1"])
        self.assertEqual(blueprint["inheritance"]["upstream_inputs"], [])

    def test_matlab_loader_is_injected_once_after_prologue(self):
        code = "% model\nrng(42);\ntic;\nx = 1;"
        injected = _inject_upstream_loader(code, "upstream_contract_Q2.m")
        self.assertLess(injected.index("tic;"), injected.index("run('upstream_contract_Q2.m')"))
        self.assertLess(injected.index("run('upstream_contract_Q2.m')"), injected.index("x = 1;"))
        self.assertEqual(
            _inject_upstream_loader(injected, "upstream_contract_Q2.m").count("upstream_contract_Q2.m"),
            1,
        )

    def test_writer_bridge_names_upstream_metric_and_increment(self):
        bridge = _build_progression_bridge({
            "current_subproblem": {"id": "Q2", "role": "extension", "depends_on": ["Q1"]},
            "upstream_state": [{
                "subproblem_id": "Q1", "title": "问题一",
                "outputs": [{"name": "demand_rate"}],
            }],
            "inheritance": {
                "upstream_inputs": [{"metric_id": "Q1.demand_rate"}],
                "new_constraints": ["capacity constraint"],
            },
        })
        self.assertIn("问题一", bridge)
        self.assertIn("Q1.demand_rate", bridge)
        self.assertIn("capacity constraint", bridge)

    def test_composite_contract_and_verifier_detect_tampered_chain(self):
        q1 = {
            "subproblem_id": "Q1", "sub_name": "问题一",
            "results_summary": {
                "subproblem_id": "Q1", "key_metrics": {"demand": 12.5},
                "state_outputs": [{
                    "metric_id": "Q1.demand", "name": "demand", "value": 12.5,
                    "unit": "requests/hour", "source_subproblem": "Q1",
                }],
                "lineage_inputs": [],
            },
        }
        q2 = {
            "subproblem_id": "Q2", "sub_name": "问题二",
            "results_summary": {
                "subproblem_id": "Q2", "key_metrics": {"cost": 8},
                "state_outputs": [{
                    "metric_id": "Q2.cost", "name": "cost", "value": 8,
                    "unit": "yuan", "source_subproblem": "Q2",
                }],
                "lineage_inputs": [{
                    "metric_id": "Q1.demand", "source_subproblem": "Q1",
                    "binding": "lambda", "value": 10.0, "unit": "requests/hour",
                }],
            },
        }
        state = {
            "numerical_lineage": [{
                "from_subproblem": "Q1", "to_subproblem": "Q2",
                "metric_id": "Q1.demand", "name": "demand", "value": 12.5,
                "unit": "requests/hour", "binding": "lambda", "resolved": True,
            }],
            "lineage_violations": [],
            "dependency_graph": {"nodes": []},
        }
        composite = merge_subproblem_results([q1, q2], problem_state=state)
        self.assertEqual(composite["schema_version"], "composite-results-v2")
        violations = check_cross_subproblem_lineage(composite)
        self.assertTrue(any(v["type"] == "CROSS_SUBPROBLEM_VALUE_MISMATCH" for v in violations))

    def test_lineage_contract_error_never_triggers_paper_rewrite(self):
        report = {
            "status": "verified", "passed": False, "score": 88,
            "violations": [{
                "type": "CROSS_SUBPROBLEM_VALUE_MISMATCH",
                "subject": "Q1->Q2:Q1.demand", "detail": "contract mismatch",
            }],
        }
        with tempfile.TemporaryDirectory() as tmp, patch(
            "FactVerifier.verify_consistency", return_value=report
        ), patch("FactVerifier.auto_correct") as correction:
            text, final_report = validate_and_fix(
                "## 一、模型\n正文", {"key_metrics": {"x": 1}},
                Path(tmp) / "paper.md", samples=1,
            )
        correction.assert_not_called()
        self.assertEqual(text, "## 一、模型\n正文")
        self.assertEqual(final_report, report)


if __name__ == "__main__":
    unittest.main()
