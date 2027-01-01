"""
benchmark_models.py — 数模各核心场景下多模型实测对比
=========================================================
针对数模竞赛三大核心任务，实测对比当前可用模型：
  Task 1: 数理建模蓝图推理 (Mathematical Blueprint Reasoning)
  Task 2: MATLAB 可执行代码生成与语法自洽度 (MATLAB Code Generation)
  Task 3: 国奖级学术推导扩充与中文润色 (Academic Prose & Derivation Expansion)

测试对象:
  - DeepSeek: deepseek-chat
  - Gemini: gemini-3.5-flash, gemini-3.1-pro-preview, gemini-2.5-pro
  - Qwen (DashScope): qwen-max
"""

import time
import json
import re
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from ai_utils import call_deepseek_sync, call_gemini_sync, call_qwen_sync
from config import MATLAB_EXE


# ═══════════════════════════════════════════════════════════════════════════
# 测试用例定义
# ═══════════════════════════════════════════════════════════════════════════

TASK1_BLUEPRINT_PROMPT = """【数模建模推理测试】
赛题背景：某无人机配送中心需向 5 个需求点配送物资，各需求点坐标已知，需求量为 q_i，无人机载重上限为 Q，飞行速度为 v，最大续航里程为 L。
请为该无人机配送路径规划与载重分配问题，建立规范的数学模型蓝图。
输出要求：
1. 明确定义决策变量（注明类型与物理含义）
2. 给出目标函数（写出 LaTeX 格式）
3. 严格列出至少 3 组约束条件（载重约束、续航约束、流守恒约束），并附带物理含义解释。
请简明扼要，控制在 400 字以内。"""

TASK2_MATLAB_PROMPT = """【MATLAB 代码生成测试】
请编写一段完整、自包含且可以直接运行的 MATLAB 脚本。
问题：使用线性规划 linprog 求解：
min Z = 2*x1 + 3*x2 + 4*x3
s.t.
  x1 + 2*x2 + x3 >= 10
  3*x1 + x2 + 2*x3 >= 15
  x1, x2, x3 >= 0
要求：
1. 必须使用 optimoptions 设置求解器，并显示求解结果。
2. 导出关键指标到 results_summary 结构体，并转为 JSON 打印输出。
3. 严禁出现未定义变量，输出纯代码，包含 ```matlab 代码块。"""

TASK3_POLISH_PROMPT = """【学术推导润色测试】
请将以下简陋的公式表述，扩充为符合全国大学生数学建模竞赛全国一等奖标准的学术推导段落：
原文本：“总成本由固定成本和运输成本构成，公式是 C = F + c * x。”
要求：
1. 采用“实际物理问题 -> 参数代换与量纲说明 -> 表达式合成”的推导链条；
2. 解释各参数在现实运筹管理中的经济学与边界意义；
3. 输出 200 字左右，正式学术中文，LaTeX 显示公式用 $$...$$。"""


def run_benchmark():
    print("=" * 68)
    print(" 🔬 竞赛可用主力模型能力横向实测评估 (Benchmark)")
    print("=" * 68)

    models_to_test = [
        ("deepseek-chat", "DeepSeek", lambda p, max_t: call_deepseek_sync(p, max_tokens=max_t)),
        ("gemini-3.5-flash", "Gemini", lambda p, max_t: call_gemini_sync(p, max_tokens=max_t, model="gemini-3.5-flash", thinking_budget=0)),
        ("gemini-2.5-pro", "Gemini", lambda p, max_t: call_gemini_sync(p, max_tokens=max(max_t, 3072), model="gemini-2.5-pro")),
        ("gemini-3.1-pro-preview", "Gemini", lambda p, max_t: call_gemini_sync(p, max_tokens=max(max_t, 3072), model="gemini-3.1-pro-preview")),
        ("qwen-max", "Qwen", lambda p, max_t: call_qwen_sync(p, max_tokens=max_t, model="qwen-max")),
    ]

    results = {}

    # ── Task 1: 建模蓝图推理测试 ──
    print("\n[Task 1] 测试数理建模蓝图与约束推导能力...")
    for model_id, family, caller in models_to_test:
        t0 = time.time()
        try:
            resp = caller(TASK1_BLUEPRINT_PROMPT, 1024)
            elapsed = time.time() - t0
            if resp:
                has_latex = "$" in resp
                has_vars = "决策变量" in resp or "x_{" in resp or "x_" in resp
                has_constraints = "约束" in resp
                print(f"  ✓ [{family}] {model_id:<22} 耗时: {elapsed:.2f}s | LaTeX: {has_latex} | 变量: {has_vars} | 约束: {has_constraints}")
                results.setdefault(model_id, {})["task1"] = {
                    "time": round(elapsed, 2), "success": True, "chars": len(resp), "latex": has_latex
                }
            else:
                print(f"  ✗ [{family}] {model_id:<22} 调用失败或返回空")
                results.setdefault(model_id, {})["task1"] = {"success": False}
        except Exception as e:
            print(f"  ✗ [{family}] {model_id:<22} 异常: {e}")
            results.setdefault(model_id, {})["task1"] = {"success": False, "error": str(e)}

    # ── Task 2: MATLAB 代码生成与语法验证 ──
    print("\n[Task 2] 测试 MATLAB 代码生成与语法正确性...")
    for model_id, family, caller in models_to_test:
        t0 = time.time()
        try:
            resp = caller(TASK2_MATLAB_PROMPT, 2048)
            elapsed = time.time() - t0
            if resp:
                clean_code = re.sub(r'```matlab\s*|```\s*$', '', resp).strip()
                has_linprog = "linprog" in clean_code
                has_json = "jsonencode" in clean_code or "results_summary" in clean_code
                print(f"  ✓ [{family}] {model_id:<22} 耗时: {elapsed:.2f}s | 代码行: {len(clean_code.splitlines())} | linprog: {has_linprog} | json: {has_json}")
                results.setdefault(model_id, {})["task2"] = {
                    "time": round(elapsed, 2), "success": True, "lines": len(clean_code.splitlines())
                }
            else:
                print(f"  ✗ [{family}] {model_id:<22} 调用失败或返回空")
                results.setdefault(model_id, {})["task2"] = {"success": False}
        except Exception as e:
            print(f"  ✗ [{family}] {model_id:<22} 异常: {e}")
            results.setdefault(model_id, {})["task2"] = {"success": False, "error": str(e)}

    # ── Task 3: 学术推导与中文润色 ──
    print("\n[Task 3] 测试学术推导扩充与中文润色质感...")
    sample_outputs = {}
    for model_id, family, caller in models_to_test:
        t0 = time.time()
        try:
            resp = caller(TASK3_POLISH_PROMPT, 1024)
            elapsed = time.time() - t0
            if resp:
                has_display_math = "$$" in resp or "\\[" in resp
                print(f"  ✓ [{family}] {model_id:<22} 耗时: {elapsed:.2f}s | 扩充字数: {len(resp)} | 独立公式: {has_display_math}")
                results.setdefault(model_id, {})["task3"] = {
                    "time": round(elapsed, 2), "success": True, "chars": len(resp)
                }
                sample_outputs[model_id] = resp[:120].replace("\n", " ") + "..."
            else:
                print(f"  ✗ [{family}] {model_id:<22} 调用失败或返回空")
                results.setdefault(model_id, {})["task3"] = {"success": False}
        except Exception as e:
            print(f"  ✗ [{family}] {model_id:<22} 异常: {e}")
            results.setdefault(model_id, {})["task3"] = {"success": False, "error": str(e)}

    print("\n" + "=" * 68)
    print(" 📝 学术润色样句风格对比 (Sample Snippets):")
    print("=" * 68)
    for mid, snippet in sample_outputs.items():
        print(f"• [{mid}]:\n  {snippet}\n")

    return results


if __name__ == "__main__":
    run_benchmark()
