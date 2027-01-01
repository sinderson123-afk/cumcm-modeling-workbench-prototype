"""
A/B 评测脚本 — 对比两种配置下的论文生成质量。

使用方式:
  python tests/ab_test.py          # 默认测试 (refinement_passes=1 vs 2)
  python tests/ab_test.py --full   # 全流程对比 (耗 20+ API 调用)
"""
import sys, json, time
from pathlib import Path
from datetime import datetime

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from agent4 import (init_draft, draft_model_formulation, draft_evaluation_only,
                    _make_result, draft_paper_iterative)

PROBLEM = {
    "text": "某工厂生产A、B两种产品，每件A获利2元需原料3kg、工时2h，每件B获利3元需原料2kg、工时4h。现有原料100kg、工时120h，求最优生产计划。",
    "topic": "生产计划 整数规划 线性规划",
    "keywords": "线性规划, 整数规划, 优化, 生产调度",
    "model_info": "0-1整数规划模型：决策变量x1,x2为A,B产量，目标函数max 2x1+3x2，约束3x1+2x2≤100, 2x1+4x2≤120, x1,x2∈ℤ+",
    "domain": "optimization",
    "year": 2025,
    "label": "Test",
}

def run_ab_test_model_section():
    """A/B: draft_model_formulation 精炼 1-pass vs 2-pass"""
    fp = init_draft(2025, "AB_Test")
    
    print("=" * 50)
    print("A/B Test: Model Formulation (refinement_passes=1 vs 2)")
    print("=" * 50)
    
    # ── Baseline (A) ──
    print("\n--- Baseline (A): 1-pass ---")
    t0 = time.time()
    r_a = draft_model_formulation(
        fp, PROBLEM["model_info"],
        problem_context=PROBLEM["text"],
        topic=PROBLEM["topic"],
        domain=PROBLEM["domain"],
        refinement_passes=1
    )
    t_a = time.time() - t0
    
    # ── Variant (B) ──
    print("\n--- Variant (B): 2-pass refinement ---")
    t0 = time.time()
    r_b = draft_model_formulation(
        fp, PROBLEM["model_info"],
        problem_context=PROBLEM["text"],
        topic=PROBLEM["topic"],
        domain=PROBLEM["domain"],
        refinement_passes=2
    )
    t_b = time.time() - t0
    
    # ── Comparison ──
    stats_a = r_a.get("stats", {})
    stats_b = r_b.get("stats", {})
    
    print("\n" + "=" * 50)
    print("RESULTS COMPARISON")
    print("=" * 50)
    print(f"{'Metric':<25} {'A (1-pass)':>15} {'B (2-pass)':>15} {'Delta':>10}")
    print("-" * 65)
    
    for metric in ["chars", "formulas", "display_math", "table_rows"]:
        va = stats_a.get(metric, 0)
        vb = stats_b.get(metric, 0)
        delta = vb - va
        print(f"{metric:<25} {va:>15} {vb:>15} {delta:>+10}")
    
    print(f"{'time (s)':<25} {t_a:>15.1f} {t_b:>15.1f} {t_b - t_a:>+10.1f}")
    
    # Save comparison
    result = {
        "timestamp": datetime.now().isoformat(),
        "test": "model_formulation_refinement",
        "baseline": {"config": "passes=1", "stats": stats_a, "time_s": t_a},
        "variant": {"config": "passes=2", "stats": stats_b, "time_s": t_b},
    }
    out = repo / "tests" / "results" / "ab_test.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf-8")
    print(f"\nSaved to: {out}")
    
    fp.unlink(missing_ok=True)
    return result


def run_ab_test_evaluation():
    """A/B: draft_evaluation_only 精炼 1-pass vs 2-pass"""
    fp = init_draft(2025, "AB_Eval")
    
    print("\n" + "=" * 50)
    print("A/B Test: Model Evaluation (refinement_passes=1 vs 2)")
    print("=" * 50)
    
    results_data = {"algorithms_used": ["intlinprog"], "key_metrics": {"profit": 80}}
    
    print("\n--- Baseline (A): 1-pass ---")
    t0 = time.time()
    r_a = draft_evaluation_only(fp, results_data=results_data,
        model_info=PROBLEM["model_info"], topic=PROBLEM["topic"],
        domain=PROBLEM["domain"], refinement_passes=1)
    t_a = time.time() - t0
    
    print("\n--- Variant (B): 2-pass refinement ---")
    t0 = time.time()
    r_b = draft_evaluation_only(fp, results_data=results_data,
        model_info=PROBLEM["model_info"], topic=PROBLEM["topic"],
        domain=PROBLEM["domain"], refinement_passes=2)
    t_b = time.time() - t0
    
    stats_a = r_a.get("stats", {})
    stats_b = r_b.get("stats", {})
    
    print("\n" + "=" * 50)
    print("RESULTS COMPARISON")
    print("=" * 50)
    print(f"{'Metric':<25} {'A (1-pass)':>15} {'B (2-pass)':>15} {'Delta':>10}")
    print("-" * 65)
    for metric in ["chars", "formulas", "display_math", "table_rows"]:
        va = stats_a.get(metric, 0)
        vb = stats_b.get(metric, 0)
        delta = vb - va
        print(f"{metric:<25} {va:>15} {vb:>15} {delta:>+10}")
    print(f"{'time (s)':<25} {t_a:>15.1f} {t_b:>15.1f} {t_b - t_a:>+10.1f}")
    
    fp.unlink(missing_ok=True)


def run_ab_test_hybrid_search():
    """A/B: search_methods with vs without keyword hybrid scoring"""
    from agent2 import search_methods as search_original
    print("\n" + "=" * 50)
    print("A/B Test: Hybrid Search (keyword scoring ON)")
    print("=" * 50)
    
    # Import and test
    try:
        results = search_original(PROBLEM["topic"], n=5)
        print(f"Retrieved {len(results)} chunks with hybrid scoring")
        for i, c in enumerate(results[:3], 1):
            kw = c.get("_kw_score", "?")
            hy = c.get("_hybrid_score", "?")
            print(f"  [{i}] vec={c.get('score',0):.3f} kw={kw} hybrid={hy}")
        return True
    except Exception as e:
        print(f"  Search failed: {e}")
        return False


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--full" in args:
        print("Full A/B pipeline not yet implemented. Use individual tests:")
    
    run_ab_test_hybrid_search()
    run_ab_test_model_section()
    run_ab_test_evaluation()
    
    print("\nAll A/B tests complete")
