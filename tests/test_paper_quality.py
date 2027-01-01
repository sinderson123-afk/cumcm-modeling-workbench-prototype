"""
tests/test_paper_quality.py — Automated Paper Quality & System Architecture Test Suite

Verifies:
  1. LaTeX in-memory syntax repair (repair_latex_string)
  2. Dynamic context budgeting (_smart_context_budget)
  3. Programmatic figure placement (_programmatic_insert_figures)
  4. Chunked section-level FactVerifier auto-correction (auto_correct)
  5. Sub-problem breakdown and sensitivity analysis section generation
"""

import sys
import inspect
import unittest
from pathlib import Path
from unittest.mock import patch

# Add repo root to path
REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from fix_latex import repair_latex_string, scan_file
from FactVerifier import (
    _preserves_correction_structure,
    auto_correct,
    check_chapter_numbers,
    verify_consistency,
)
from agent4 import (
    _smart_context_budget,
    _programmatic_insert_figures,
    init_draft,
    draft_sub_problem,
    draft_sensitivity_analysis,
    draft_paper_iterative,
    merge_subproblem_results,
)

class TestPaperQualityArchitecture(unittest.TestCase):

    def test_iterative_writer_keeps_legacy_and_multi_problem_api(self):
        params = inspect.signature(draft_paper_iterative).parameters
        for name in (
            "model_info", "results_data", "algorithms_used", "matlab_code",
            "domain", "visual_assets", "sub_problems_data",
        ):
            self.assertIn(name, params)

    def test_composite_results_contract_preserves_scope(self):
        merged = merge_subproblem_results([
            {
                "sub_name": "问题一",
                "results_summary": {
                    "algorithms_used": ["linprog"],
                    "key_metrics": {"cost": 12.5},
                    "metrics_manifest": [{
                        "name": "cost", "value": 12.5, "role": "objective",
                    }],
                },
            },
            {
                "sub_name": "问题二",
                "results_summary": {
                    "algorithms_used": ["intlinprog"],
                    "key_metrics": {"profit": 20},
                },
            },
        ])
        self.assertEqual(merged["algorithms_used"], ["linprog", "intlinprog"])
        self.assertEqual(merged["key_metrics"]["问题一.cost"], 12.5)
        self.assertEqual(merged["key_metrics"]["问题二.profit"], 20)
        self.assertEqual(merged["metrics_manifest"][0]["subproblem"], "问题一")

    def test_verifier_fails_closed_without_ground_truth_or_service(self):
        no_gt = verify_consistency({}, "## 一、问题重述\n正文", samples=1)
        self.assertFalse(no_gt["passed"])
        self.assertEqual(no_gt["status"], "unverified")

        with patch("FactVerifier.call_deepseek_sync", return_value=None):
            unavailable = verify_consistency(
                {"algorithms_used": ["linprog"], "key_metrics": {"z": 1}},
                "## 一、问题重述\n正文",
                samples=1,
            )
        self.assertFalse(unavailable["passed"])
        self.assertEqual(unavailable["status"], "unavailable")
        self.assertEqual(unavailable["score"], 0)

    def test_arabic_chapter_jump_is_detected(self):
        violations = check_chapter_numbers(
            "## 1. 问题重述\n正文\n## 3. 模型建立\n正文"
        )
        self.assertTrue(any(v["type"] == "FORMAT_ERROR" for v in violations))

    def test_h3_chinese_heading_is_not_counted_as_a_chapter(self):
        violations = check_chapter_numbers(
            "## 三、模型建立\n### 四、只是子标题\n## 四、灵敏度分析"
        )
        self.assertEqual(violations, [])

    def test_display_rounding_is_not_a_fabricated_number(self):
        response = '{"violations":[{"type":"FABRICATED_NUMBER","subject":"cost","detail":"The paper states \'最小成本7.43元\', but truth is 7.42625","location":"line ~1"}],"score":50}'
        with patch("FactVerifier.call_deepseek_sync", return_value=response):
            report = verify_consistency(
                {"algorithms_used": [], "key_metrics": {"cost": 7.42625}},
                "## 一、结果\n最小成本为7.43元。",
                samples=1,
            )
        self.assertTrue(report["passed"])

    def test_latex_string_repair(self):
        """Test in-memory repair of unclosed $ and $$ math delimiters."""
        # Unclosed inline $
        raw_inline = "设决策变量为 $x_i，满足约束条件。"
        repaired_inline = repair_latex_string(raw_inline)
        self.assertTrue(repaired_inline.endswith("$"), "Unclosed inline $ should be closed at line end")

        # Unclosed display $$
        raw_display = "目标函数定义如下：\n$$\n\\max Z = \\sum c_i x_i"
        repaired_display = repair_latex_string(raw_display)
        self.assertIn("$$", repaired_display[15:], "Unclosed display $$ should have a closing $$")

        # Balanced text should remain unchanged
        balanced = "公式 $E=mc^2$ 与 display $$\n\\sum x = 1\n$$ 都是平衡的。"
        self.assertEqual(repair_latex_string(balanced), balanced)

    def test_smart_context_budget(self):
        """Test budget-aware context manager preserving full text under budget."""
        short_text = "这是简短的赛题描述。问题一要求计算最优解。"
        self.assertEqual(_smart_context_budget(short_text, max_chars=1000), short_text)

        # Long text over budget should trim at clean paragraph boundaries
        long_text = ("段落一：赛题背景介绍。\n\n" * 50) + ("段落二：数据细节描述。\n\n" * 50)
        budgeted = _smart_context_budget(long_text, max_chars=500)
        self.assertLessEqual(len(budgeted), 700)
        self.assertIn("依篇幅预算省略", budgeted)

    def test_programmatic_figure_insertion(self):
        """Test programmatic figure tag injection when LLM omits markdown image tags."""
        text_without_fig = "这是模型求解与分析的结果说明段落。"
        visual_assets = [
            {
                "filename": "figure_convergence.png",
                "title_cn": "收敛曲线图",
                "description": "展示了算法迭代收敛过程",
                "paper_section": "模型求解"
            }
        ]

        # Programmatic injection should append missing figure
        processed = _programmatic_insert_figures(text_without_fig, visual_assets, section="模型求解")
        self.assertIn("![收敛曲线图](figure_convergence.png)", processed)
        self.assertIn("收敛曲线图", processed)

        # If figure already present, content should not be duplicated
        text_with_fig = "如图所示：\n![收敛曲线图](figure_convergence.png)\n分析文本。"
        processed_again = _programmatic_insert_figures(text_with_fig, visual_assets, section="模型求解")
        self.assertEqual(processed_again, text_with_fig)

    def test_chunked_factverifier_correction(self):
        """Test chunked section-level correction preserving non-target text."""
        paper_text = """## 一、摘要
本文建立了线性规划模型。

## 二、模型建立
决策变量为 x1, x2。目标函数 max 2*x1 + 3*x2。

## 三、求解结果
采用了遗传算法求解，得到最优利润为 800 元。

## 四、模型评价
模型表现优异。
"""
        violations = [
            {
                "type": "WRONG_ALGORITHM",
                "subject": "遗传算法",
                "detail": "Paper mentions '遗传算法' but executed list was ['linprog']",
                "location": "line ~9"
            }
        ]

        results_data = {
            "algorithms_used": ["linprog"],
            "key_metrics": {"profit": 800}
        }

        with patch(
            "FactVerifier.call_deepseek_sync",
            return_value="""## 三、求解结果
采用 linprog 求解，得到最优利润为 800 元。
""",
        ) as correction:
            corrected = auto_correct(paper_text, violations, results_data)
        # Verify unaffected sections remain intact
        self.assertIn("## 一、摘要", corrected)
        self.assertIn("## 四、模型评价", corrected)
        self.assertIn("采用 linprog 求解", corrected)
        self.assertEqual(correction.call_count, 1)

    def test_factverifier_location_targets_only_one_long_section_chunk(self):
        untouched = "无需修改的论述。" * 900
        target_prefix = "目标章节的前置论述。" * 700
        paper_text = (
            f"## 一、模型建立\n{untouched}\n\n"
            f"## 二、求解结果\n{target_prefix}\n错误算法为遗传算法。\n"
            "## 三、模型评价\n保持原样。\n"
        )
        target_line = paper_text[:paper_text.index("错误算法")].count("\n") + 1
        violations = [{
            "type": "WRONG_ALGORITHM",
            "subject": "遗传算法",
            "detail": "遗传算法未实际执行",
            "location": f"line ~{target_line}",
        }]

        def repair(prompt, **_kwargs):
            section = prompt.split("SECTION TEXT:\n", 1)[1]
            return section.replace("遗传算法", "linprog")

        with patch("FactVerifier.call_deepseek_sync", side_effect=repair) as correction:
            corrected = auto_correct(
                paper_text, violations,
                {"algorithms_used": ["linprog"], "key_metrics": {"z": 1}},
            )

        self.assertIn(untouched, corrected)
        self.assertIn("错误算法为linprog", corrected)
        self.assertIn("## 三、模型评价\n保持原样。", corrected)
        self.assertEqual(correction.call_count, 1)
        sent_prompt = correction.call_args.args[0]
        self.assertLess(len(sent_prompt.split("SECTION TEXT:\n", 1)[1]), 6500)

    def test_factverifier_preserves_paper_when_violation_cannot_be_located(self):
        paper_text = "## 一、摘要\n正文。\n## 二、模型\n更多正文。\n"
        violations = [{
            "type": "INCONSISTENT_METRIC",
            "subject": "missing_metric",
            "detail": "unknown mismatch without an exact marker",
            "location": "unknown",
        }]
        with patch("FactVerifier.call_deepseek_sync") as correction:
            corrected = auto_correct(paper_text, violations, {"key_metrics": {"z": 1}})
        self.assertEqual(corrected, paper_text)
        correction.assert_not_called()

    def test_correction_guard_allows_value_fix_but_rejects_truncation(self):
        original = """## 三、结果
$$
z = 100
$$
| 指标 | 数值 |
|---|---:|
| z | 100 |
![结果图](figure.png)
结论说明保持完整。
"""
        corrected_value = original.replace("z = 100", "z = 120").replace("| z | 100 |", "| z | 120 |")
        truncated = "## 三、结果\n结论已修正。\n"
        self.assertTrue(_preserves_correction_structure(original, corrected_value))
        self.assertFalse(_preserves_correction_structure(original, truncated))

    def test_sub_problem_and_sensitivity_structure(self):
        """Test sub-problem and sensitivity analysis section drafting."""
        draft_file = REPO_ROOT / "workspace" / "test_quality_draft.md"
        if draft_file.exists():
            draft_file.unlink()

        init_draft(2025, "QualityTest", "测试赛题")

        # Test sub-problem section creation
        res_sub = draft_sub_problem(
            draft_file, 1, "问题一模型的建立与求解",
            problem_text="问题一要求计算资源最大化利用。",
            model_info="0-1规划模型",
            results_data={"key_metrics": {"opt": 100}},
            algorithms_used=["intlinprog"]
        )
        self.assertEqual(res_sub.get("status"), "ok")

        # Test sensitivity analysis section creation
        res_sens = draft_sensitivity_analysis(
            draft_file,
            model_info="参数扰动分析",
            results_data={"key_metrics": {"opt": 100}}
        )
        self.assertEqual(res_sens.get("status"), "ok")

        # Check content on disk
        content = draft_file.read_text("utf-8")
        self.assertIn("3.1 问题一模型的建立与求解", content)
        self.assertIn("四、灵敏度分析与鲁棒性检验", content)

        # Cleanup both the explicit test path and init_draft's canonical path.
        if draft_file.exists():
            draft_file.unlink()
        canonical_draft = REPO_ROOT / "workspace" / "2025_QualityTest_draft.md"
        if canonical_draft.exists():
            canonical_draft.unlink()

    def test_offline_section_fallbacks_are_grounded(self):
        draft_file = REPO_ROOT / "workspace" / "test_offline_fallback_draft.md"
        if draft_file.exists():
            draft_file.unlink()
        draft_file.parent.mkdir(exist_ok=True)

        with patch("agent4._deepseek_with_retry", return_value=""):
            sub_result = draft_sub_problem(
                draft_file, 1, "资源配置",
                problem_text="在约束下优化资源配置。",
                model_info="0-1 整数规划",
                results_data={"key_metrics": {"objective": 100}},
                algorithms_used=["intlinprog"],
            )
            sensitivity_result = draft_sensitivity_analysis(
                draft_file,
                model_info="0-1 整数规划",
                results_data={"key_metrics": {"objective": 100}},
            )

        content = draft_file.read_text("utf-8")
        self.assertEqual(sub_result["status"], "ok")
        self.assertEqual(sensitivity_result["status"], "ok")
        self.assertIn("intlinprog", content)
        self.assertIn("| objective | 100 |", content)
        self.assertIn("定量结论标记为待计算", content)
        self.assertNotIn("扰动 10%", content)

        draft_file.unlink()


if __name__ == "__main__":
    unittest.main()
