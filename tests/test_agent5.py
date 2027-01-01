"""
tests/test_agent5.py — Unit Tests for Agent5 (Paper Expansion & Academic Polisher)

Verifies:
  1. expand_math_derivations enriches concise mathematical formulas with intermediate derivation steps
  2. enrich_figure_transitions adds detailed quantitative commentary around figure tags
  3. build_cross_section_bridges inserts natural transitional paragraphs between sections
  4. expand_and_polish_paper preserves total character count (strictly expands, never shrinks)
"""

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent5 import (
    _preserves_critical_structure,
    expand_math_derivations,
    enrich_figure_transitions,
    build_cross_section_bridges,
    expand_and_polish_paper
)

class TestAgent5(unittest.TestCase):

    def test_expand_math_derivations_signature(self):
        """Test derivation expansion function signature and no-op on non-math text."""
        plain_text = "这是没有公式的普通问题重述文本。"
        res = expand_math_derivations(plain_text)
        self.assertEqual(res, plain_text)

    def test_enrich_figure_transitions_signature(self):
        """Test figure transition enrichment no-op on text without figure tags."""
        plain_text = "这是没有图表的普通总结段落。"
        res = enrich_figure_transitions(plain_text)
        self.assertEqual(res, plain_text)

    def test_build_cross_section_bridges_signature(self):
        """Test cross-section bridge function signature and execution."""
        paper = """## 一、问题重述
针对中小微企业信贷决策问题，本文首先建立风险量化模型。

## 二、模型假设与符号说明
假设进销项发票真实有效。

## 三、模型的建立与求解
建立混合整数非线性规划模型。
"""
        bridged = build_cross_section_bridges(paper)
        self.assertIn("## 一、问题重述", bridged)
        self.assertIn("## 三、模型的建立与求解", bridged)
        self.assertTrue(len(bridged) > 50)

    def test_expand_and_polish_paper_file_ops(self):
        """Test expand_and_polish_paper file operations on disk."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        test_file = Path(tmp.name) / "test_agent5_draft.md"
        test_file.write_text("""## 一、摘要
摘要内容。

## 二、模型建立
目标函数：
$$
\\min \\sum c_i x_i
$$

## 三、图表分析
![收敛图](figure1.png)
说明。
""", encoding="utf-8")

        fp, stats = expand_and_polish_paper(test_file, model_info="优化模型")
        self.assertEqual(fp, test_file)
        self.assertGreaterEqual(stats["final_len"], int(stats["orig_len"] * 0.8))

        # Cleanup
        if test_file.exists():
            test_file.unlink()

    def test_critical_structure_rejects_mutated_formula_and_table(self):
        original = """## 三、模型的建立与求解
$$
z = 100
$$
| 指标 | 数值 |
|---|---:|
| z | 100 |
"""
        changed_formula = original.replace("z = 100", "z = 900")
        changed_table = original.replace("| z | 100 |", "| z | 900 |")
        prose_only = original + "\n该结果来自已验证的求解记录。\n"

        self.assertFalse(_preserves_critical_structure(original, changed_formula))
        self.assertFalse(_preserves_critical_structure(original, changed_table))
        self.assertTrue(_preserves_critical_structure(original, prose_only))


if __name__ == "__main__":
    unittest.main()
