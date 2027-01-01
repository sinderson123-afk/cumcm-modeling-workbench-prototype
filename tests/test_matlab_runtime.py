"""Opt-in MATLAB integration test for the Agent3 execution contract.

Run with:
    RUN_MATLAB_INTEGRATION=1 python -m unittest tests.test_matlab_runtime
"""

import os
import shutil
import tempfile
import unittest
from pathlib import Path

from agent3 import _checkcode, enrich_results_summary, run_matlab


REPO_ROOT = Path(__file__).parent.parent
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "matlab_smoke.m"
CHECKCODE_FIXTURE = REPO_ROOT / "tests" / "fixtures" / "matlab_checkcode_warning.m"


@unittest.skipUnless(
    os.environ.get("RUN_MATLAB_INTEGRATION") == "1",
    "set RUN_MATLAB_INTEGRATION=1 to execute MATLAB",
)
class MatlabRuntimeIntegrationTests(unittest.TestCase):
    def test_checkcode_returns_warning_id_line_and_unicode_message(self):
        warnings = _checkcode(CHECKCODE_FIXTURE)
        agrow = next((item for item in warnings if item["code"] == "AGROW"), None)
        self.assertIsNotNone(agrow, warnings)
        self.assertEqual(agrow["line"], 4)
        self.assertIn("变量", agrow["message"])

    def test_linprog_exports_fresh_ground_truth_and_figure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            script_path = Path(temp_dir) / FIXTURE.name
            shutil.copy2(FIXTURE, script_path)

            result = run_matlab(script_path)
            self.assertTrue(result["success"], result.get("error") or result.get("output"))
            self.assertIn("matlab_smoke_allocation.png", result["figures"])

            summary = result["results_summary"]
            self.assertEqual(summary["algorithms_used"], ["linprog"])
            self.assertAlmostEqual(summary["key_metrics"]["objective_cost"], 550.0)
            self.assertAlmostEqual(summary["key_metrics"]["demand_fulfillment"], 1.0)

            enriched = enrich_results_summary(
                script_path.parent / "results_summary.json",
                script_path.read_text("utf-8"),
            )
            manifest = {item["name"]: item for item in enriched["metrics_manifest"]}
            self.assertEqual(enriched["headline"]["name"], "objective_cost")
            self.assertEqual(manifest["objective_cost"]["display"], "550 元")
            self.assertEqual(manifest["input_total_supply"]["role"], "input_param")
            self.assertEqual(manifest["demand_fulfillment"]["display"], "100.00%")

    def test_runtime_crash_exposes_no_stale_ground_truth(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            script_path = temp_path / "intentional_crash.m"
            script_path.write_text(
                "disp('before crash'); error('SmokeTest:Intentional', 'boom');\n",
                encoding="utf-8",
            )
            (temp_path / "results_summary.json").write_text(
                '{"algorithms_used":["stale"],"key_metrics":{"objective":999}}',
                encoding="utf-8",
            )
            (temp_path / "stale.png").write_bytes(b"not a current figure")

            result = run_matlab(script_path)

            self.assertFalse(result["success"])
            self.assertIsNone(result["results_summary"])
            self.assertIsNone(result["visual_assets"])
            self.assertEqual(result["figures"], [])
            self.assertIn("=== MATLAB_ERROR ===", result["output"])

    def test_missing_fresh_export_fails_closed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            script_path = temp_path / "no_export.m"
            script_path.write_text("disp('completed without export');\n", encoding="utf-8")
            (temp_path / "results_summary.json").write_text(
                '{"algorithms_used":["stale"],"key_metrics":{"objective":999}}',
                encoding="utf-8",
            )

            result = run_matlab(script_path)

            self.assertFalse(result["success"])
            self.assertIsNone(result["results_summary"])
            self.assertEqual(result["figures"], [])
            self.assertIn("did not export a fresh results_summary.json", result["error"])


if __name__ == "__main__":
    unittest.main()
