"""
tests/test_paper_renumbering.py — Unit Tests for Paper Renumbering & Structure Normalization
"""

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent5 import (
    clean_meta_prompt_traces,
    canonicalize_paper_structure,
    renumber_figures_tables_equations
)

class TestPaperRenumbering(unittest.TestCase):

    def test_clean_meta_prompt_traces(self):
        """Test stripping AI meta-prompts and template leakage."""
        raw_text = """## 一、问题重述

*在本部分开始之前，结合上一阶段（关键词) 的结论，进一步拓展说明如下：*

基于问题描述，对信贷模型进行量化。

(待补充)

## 一致性审计
PASS: Check algorithms.
"""
        cleaned = clean_meta_prompt_traces(raw_text)
        self.assertNotIn("在本部分开始之前", cleaned)
        self.assertNotIn("待补充", cleaned)
        self.assertNotIn("一致性审计", cleaned)
        self.assertIn("基于问题描述，对信贷模型进行量化。", cleaned)

    def test_canonicalize_paper_structure(self):
        """Test AST chapter and section structure canonicalization & numbering inversion fix."""
        raw_paper = """好的，作为CUMCM数学建模竞赛的高级学术评审，我将对您提供的模型建立与求解部分进行深度扩充。

## 问题重述
背景描述。

## 2. 模型假设
假设1。

## 符号说明
| 符号 | 含义 |
|---|---|
| x | 变量 |

## 符号说明
| 符号 | 含义 |
|---|---|
| x | 变量 |

## 3. 模型的建立与求解
## 3.1 决策变量定义
内容一。

## 4. 灵敏度分析与鲁棒性检验
## 5.1 单因素灵敏度分析
分析内容 5.1。
### 5.2 双因素交互分析
分析内容 5.2。

## 5. 模型评价与推广
## 4.4 模型评价
评价内容 4.4。
### 4.5 模型推广
推广内容 4.5。
"""
        canonical = canonicalize_paper_structure(raw_paper)
        self.assertNotIn("好的，作为CUMCM", canonical)
        self.assertIn("## 一、问题重述", canonical)
        self.assertIn("## 二、模型假设与符号说明", canonical)
        self.assertIn("## 三、模型的建立与求解", canonical)
        self.assertIn("### 3.1 决策变量定义", canonical)
        self.assertIn("## 四、灵敏度分析与鲁棒性检验", canonical)
        self.assertIn("### 4.1 单因素灵敏度分析", canonical)
        self.assertIn("### 4.2 双因素交互分析", canonical)
        self.assertNotIn("### 5.1 单因素灵敏度分析", canonical)
        self.assertIn("## 五、模型评价与推广", canonical)
        self.assertIn("### 5.1 模型评价", canonical)
        self.assertIn("### 5.2 模型推广", canonical)
        self.assertNotIn("### 4.4 模型评价", canonical)

    def test_renumber_figures_tables_equations(self):
        """Test sequential renumbering of figures, tables, and display math tags."""
        raw_text = """## 三、模型的建立与求解

如图3所示，并结合表5与式(8)进行分析。
![图3 趋势图](figure1.png)
**图2 趋势图** — 图展示趋势。

**表5 模型求解关键指标**
| 指标 | 数值 |
|------|------|
| A    | 1.0  |

目标函数：
$$
\\max Z = \\sum c_i x_i \\tag{8}
$$
"""
        renumbered = renumber_figures_tables_equations(raw_text)
        self.assertIn("![图1 趋势图](figure1.png)", renumbered)
        self.assertIn("**图1 趋势图**", renumbered)
        self.assertIn("**表1 模型求解关键指标**", renumbered)
        self.assertIn("\\tag{1}", renumbered)
        self.assertIn("如图1所示，并结合表1与式(1)进行分析。", renumbered)

    def test_canonicalizer_preserves_markdown_and_latex_blocks(self):
        raw = """## 三、模型的建立与求解

| 指标 | 数值 |
|---|---|
| 1 | 2 |

$$
1 + 2 = 3
$$
"""
        canonical = canonicalize_paper_structure(raw)
        self.assertIn("|---|---|", canonical)
        self.assertIn("| 1 | 2 |", canonical)
        self.assertEqual(canonical.count("$$"), 2)
        self.assertIn("1 + 2 = 3", canonical)

if __name__ == "__main__":
    unittest.main()
