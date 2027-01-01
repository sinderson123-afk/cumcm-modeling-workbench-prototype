"""
mine_paper_insights.py — 竞赛论文全量数据挖掘与量化基准提取引擎
========================================================================
分析 Database/CUMCM 与 Database/MCMICM 下的全部 1,032 篇中英文 Markdown 论文：
  1. 宏观解剖学指标（篇幅字符数、公式密度、图表数、表格行数、章节深度）
  2. 题型 ⇄ 算法 ⇄ MATLAB 求解器三元共现矩阵（A/B/C/D/E 题破局选型）
  3. 黄金假设模式库抽取与分类
  4. 灵敏度分析扰动手法与鲁棒性检验范式提炼
  5. 生成结构化基准文件 workspace/methods_and_benchmarks.json
"""

from __future__ import annotations

import os
import re
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_DIR = BASE_DIR / "Database"
CUMCM_DIR = DB_DIR / "CUMCM"
MCMICM_DIR = DB_DIR / "MCMICM"
GRAPH_JSON = BASE_DIR / "Yearly_Mapped_Graph.json"
WORKSPACE_DIR = BASE_DIR / "workspace"
OUTPUT_JSON = WORKSPACE_DIR / "methods_and_benchmarks.json"
ROOT_OUTPUT_JSON = BASE_DIR / "methods_and_benchmarks.json"


# ═══════════════════════════════════════════════════════════════════════════
# 1. 算法与模型词库 (按数学建模方法论体系分类)
# ═══════════════════════════════════════════════════════════════════════════

ALGORITHM_TAXONOMY = {
    "optimization": [
        "线性规划", "整数规划", "非线性规划", "混合整数", "0-1规划", "动态规划",
        "多目标规划", "目标规划", "二次规划", "凸优化", "双层规划", "排队论",
        "网络流", "最大流", "最小费用最大流", "旅行商", "车辆路径", "VRP", "TSP",
        "运筹优化", "Pareto", "帕累托", "分支定界", "割平面", "内点法", "单纯形法",
        "linear programming", "integer programming", "MILP", "nonlinear programming",
        "dynamic programming", "multi-objective", "bilevel", "convex optimization"
    ],
    "differential_and_physics": [
        "常微分方程", "偏微分方程", "差分方程", "微分方程", "动力系统", "动力学",
        "有限差分", "有限元", "元胞自动机", "热传导", "流体力学", "传染病模型",
        "SIR", "SEIR", "SIS", "动力学模型", "状态转移", "牛顿冷却", "传热学",
        "运动学", "轨道计算", "守恒定律", "连续系统", "微分几何",
        "differential equation", "ODE", "PDE", "finite difference", "cellular automata",
        "epidemic model", "dynamical system", "heat transfer"
    ],
    "machine_learning_and_statistics": [
        "多元线性回归", "回归分析", "逐步回归", "Logistic回归", "逻辑回归", "岭回归", "Lasso",
        "随机森林", "决策树", "梯度提升", "XGBoost", "LightGBM", "CatBoost", "GBDT", "AdaBoost",
        "支持向量机", "SVM", "SVR", "BP神经网络", "人工神经网络", "深度学习", "卷积神经网络",
        "CNN", "循环神经网络", "RNN", "LSTM", "Transformer", "注意力机制",
        "主成分分析", "PCA", "因子分析", "聚类分析", "K-Means", "K均值", "层次聚类",
        "DBSCAN", "高斯混合模型", "GMM", "朴素贝叶斯", "贝叶斯网络", "判别分析", "关联规则",
        "linear regression", "logistic regression", "random forest", "decision tree",
        "xgboost", "support vector machine", "neural network", "deep learning", "pca", "clustering"
    ],
    "time_series_and_forecasting": [
        "时间序列", "时序分析", "ARIMA", "SARIMA", "ARMA", "自回归", "指数平滑",
        "Holt-Winters", "灰色预测", "GM(1,1)", "GM(2,1)", "马尔可夫链", "马氏链",
        "Markov", "卡尔曼滤波", "粒子滤波", "长短期记忆", "Prophet", "趋势外推",
        "time series", "arima", "grey prediction", "markov chain", "kalman filter"
    ],
    "heuristics_and_intelligence": [
        "遗传算法", "GA", "模拟退火", "SA", "粒子群", "PSO", "蚁群算法", "ACO",
        "人工蜂群", "禁忌搜索", "免疫算法", "差分进化", "DE", "启发式算法", "超启发式",
        "蒙特卡洛", "Monte Carlo", "MCMC", "随机模拟",
        "genetic algorithm", "simulated annealing", "particle swarm", "ant colony", "heuristic"
    ],
    "comprehensive_evaluation": [
        "层次分析法", "AHP", "熵权法", "TOPSIS", "优劣解距离", "灰色关联", "GRA",
        "秩和比", "RSR", "数据包络分析", "DEA", "模糊综合评价", "变异系数法", "CRITIC",
        "主观赋权", "客观赋权", "组合赋权", "模糊评价",
        "analytic hierarchy process", "entropy weight", "topsis", "grey relational", "dea"
    ],
    "graph_and_network": [
        "图论", "最短路", "Dijkstra", "Floyd", "最小生成树", "Kruskal", "Prim",
        "复杂网络", "度分布", "聚类系数", "介数中心性", "拓扑网络", "网络拓扑", "社区发现",
        "graph theory", "shortest path", "minimum spanning tree", "complex network"
    ]
}

# MATLAB 高频内置求解器与工具箱函数
MATLAB_FUNCTIONS = [
    "linprog", "intlinprog", "fmincon", "fminunc", "fsolve", "lsqnonlin", "lsqcurvefit",
    "quadprog", "gamultiobj", "ga", "particleswarm", "simulannealbnd", "paretosearch",
    "ode45", "ode15s", "ode23", "pdepe", "bvp4c", "dde23",
    "fitlm", "fitglm", "fitcsvm", "fitcensemble", "TreeBagger", "fitclinear",
    "pca", "kmeans", "kmedoids", "clusterdata", "arima", "estimate", "forecast",
    "corrcoef", "regress", "interp1", "interp2", "spline", "meshgrid",
    "surf", "mesh", "scatter", "boxplot", "heatmap", "histogram", "plot",
    "normpdf", "normcdf", "chi2gof", "kstest", "anova1", "copulafit"
]


# ═══════════════════════════════════════════════════════════════════════════
# 2. 单篇论文分析器
# ═══════════════════════════════════════════════════════════════════════════

def parse_paper_profile(file_path: Path, problem_label: str = "Unknown", year: str = "") -> dict:
    """提取单篇论文的量化指标、算法引用、MATLAB 函数、假设及灵敏度范式。"""
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        return {}

    total_chars = len(text)
    if total_chars < 500:
        return {}  # 过滤非正文或损坏空文档

    # 1. 结构与公式指标
    display_math = len(re.findall(r'\$\$[\s\S]*?\$\$', text))
    text_no_display = re.sub(r'\$\$[\s\S]*?\$\$', '', text)
    inline_math = len(re.findall(r'(?<!\$)\$(?!\$)[\s\S]*?(?<!\$)\$(?!\$)', text_no_display))
    
    # 图表统计：兼容 ![] 标签、图题行（**图1** / Figure 1）以及正文中出现的独立图编号集合
    fig_tags = len(re.findall(r'!\[.*?\]\(.*?\)', text))
    fig_captions = len(re.findall(r'(?m)^\s*(?:\*\*)?(?:图\s*\d+|Figure\s*\d+)', text))
    distinct_figs = len(set(re.findall(r'(?:图|Figure)\s*(\d+)', text, re.IGNORECASE)))
    figures = max(fig_tags, fig_captions, distinct_figs)
    
    table_rows = len(re.findall(r'(?m)^\|.*?\|$', text))
    h2_count = len(re.findall(r'(?m)^##\s+', text))
    h3_count = len(re.findall(r'(?m)^###\s+', text))

    # 子问题识别 (问题一、Q1、Question 1)
    subproblem_matches = re.findall(r'(?m)^#{2,4}\s*(?:问题\s*([一二三四五六七八九十\d]+)|第\s*([一二三四五六七八九十\d]+)\s*问|Q(\d+)|Question\s*(\d+))', text, re.IGNORECASE)
    subproblem_count = len(subproblem_matches) if subproblem_matches else 1

    # 摘要提取与长度
    abstract_len = 0
    abstract_match = re.search(r'(?m)^#+\s*摘要[\s\S]*?(?=^#+\s*一、|^#+\s*1\.|^#+\s*问题重述|\Z)', text)
    if abstract_match:
        abstract_len = len(abstract_match.group(0))

    # 2. 算法关键词匹配 (针对中英文区分边界匹配)
    matched_algorithms = defaultdict(list)
    for category, keywords in ALGORITHM_TAXONOMY.items():
        for kw in keywords:
            # 如果是纯英文缩写 (<=4字母)，强制使用单词边界匹配，避免如 DE 匹配到 order/model
            if re.fullmatch(r'[A-Za-z0-9_-]{1,4}', kw):
                if re.search(r'\b' + re.escape(kw) + r'\b', text):
                    matched_algorithms[category].append(kw)
            elif re.search(r'[A-Za-z]', kw):
                if re.search(r'\b' + re.escape(kw) + r'\b', text, re.IGNORECASE):
                    matched_algorithms[category].append(kw)
            else:
                if kw in text:
                    matched_algorithms[category].append(kw)

    # 3. MATLAB 求解器识别
    matched_matlab = []
    for fn in MATLAB_FUNCTIONS:
        # 匹配函数调用格式，例如 linprog(...) 或 mentions of function
        if re.search(r'\b' + re.escape(fn) + r'\b', text):
            matched_matlab.append(fn)

    # 4. 模型假设抽取
    assumptions = []
    assumption_sec = re.search(r'(?m)^#{2,3}\s*(?:模型假设|基本假设|合理假设|Assumptions)[\s\S]*?(?=^#{2,3}\s*|\Z)', text)
    if assumption_sec:
        sec_content = assumption_sec.group(0)
        # 匹配列表项：1. ... 或 (1) ... 或 一、 ...
        items = re.findall(r'(?m)^\s*(?:\d+[\.、]|\(\d+\)|[一二三四五六七八九十][\.、])\s*(.*?)$', sec_content)
        for item in items[:8]:
            clean_item = item.strip().strip('*').strip()
            if len(clean_item) >= 8 and len(clean_item) <= 200:
                assumptions.append(clean_item)

    # 5. 灵敏度与稳健性分析抽取
    sensitivities = []
    sensitivity_sec = re.search(r'(?m)^#{2,3}\s*(?:灵敏度分析|稳健性检验|鲁棒性检验|误差分析|Sensitivity)[\s\S]*?(?=^#{2,3}\s*|\Z)', text)
    if sensitivity_sec:
        s_content = sensitivity_sec.group(0)
        # 提取扰动幅度与关键句
        perturbations = re.findall(r'(?:[±+-]?\s*\d+(?:\.\d+)?%|[±+-]\s*\d+)', s_content)
        methods = []
        if "蒙特卡洛" in s_content or "Monte Carlo" in s_content:
            methods.append("Monte Carlo 随机扰动")
        if "步长" in s_content or "逐步" in s_content:
            methods.append("参数逐步微扰扫描")
        if "极端" in s_content or "边界" in s_content:
            methods.append("极端边界条件测试")
        if "置信" in s_content or "方差" in s_content:
            methods.append("置信区间稳健性分析")

        sensitivities = {
            "perturbations": list(dict.fromkeys(perturbations[:10])),
            "methods": list(dict.fromkeys(methods)),
            "has_figure": "![" in s_content,
            "has_table": "|" in s_content,
            "section_len": len(s_content)
        }

    return {
        "file": file_path.name,
        "path": str(file_path.relative_to(BASE_DIR)),
        "year": year,
        "problem_label": problem_label,
        "total_chars": total_chars,
        "abstract_len": abstract_len,
        "inline_math": inline_math,
        "display_math": display_math,
        "figures": figures,
        "table_rows": table_rows,
        "h2_count": h2_count,
        "h3_count": h3_count,
        "subproblem_count": subproblem_count,
        "algorithms": dict(matched_algorithms),
        "matlab_functions": matched_matlab,
        "assumptions": assumptions,
        "sensitivity": sensitivities
    }


# ═══════════════════════════════════════════════════════════════════════════
# 3. 全局扫描与聚合引擎
# ═══════════════════════════════════════════════════════════════════════════

def run_data_mining() -> dict:
    WORKSPACE_DIR.mkdir(exist_ok=True)
    print("=" * 65)
    print(" 🚀 国赛/美赛数模全量论文深度数据挖掘引擎启动中...")
    print("=" * 65)

    # 读取题号映射图谱
    paper_to_label = {}
    if GRAPH_JSON.exists():
        try:
            graph_data = json.loads(GRAPH_JSON.read_text("utf-8"))
            for y, problems in graph_data.items():
                if isinstance(problems, dict):
                    for label, info in problems.items():
                        if isinstance(info, dict) and "papers" in info:
                            for p in info["papers"]:
                                clean_p = p.replace(".md", "")
                                paper_to_label[clean_p] = (label.upper(), str(y))
        except Exception as e:
            print(f"⚠️ 读取图谱异常: {e}")

    # 收集全部文件
    cumcm_files = list(CUMCM_DIR.rglob("*.md"))
    mcmicm_files = list(MCMICM_DIR.rglob("*.md"))

    print(f"📂 语料发现: CUMCM {len(cumcm_files)} 篇, MCM/ICM {len(mcmicm_files)} 篇, 合计 {len(cumcm_files) + len(mcmicm_files)} 篇")

    cumcm_profiles = []
    mcmicm_profiles = []

    # 1. 扫描 CUMCM
    print("\n🔍 正在深度挖掘 CUMCM 国赛论文...")
    for f in cumcm_files:
        if f.name.endswith(("_赛题.md", "_问题.md", "_题.md", "赛题.md")) or re.search(r'_\d{4}_[A-E]_题\.md$', f.name):
            continue
        # 解析年份与题号
        stem = f.stem
        label = "Unknown"
        year = ""
        # 尝试从路径或名称解析
        m_year = re.search(r'(199\d|200\d|201\d|202\d)', str(f))
        if m_year:
            year = m_year.group(1)
        m_label = re.search(r'_([ABCDE])(?:_|$)', stem, re.IGNORECASE)
        if m_label:
            label = m_label.group(1).upper()
        elif stem in paper_to_label:
            label, y_from_g = paper_to_label[stem]
            if not year:
                year = y_from_g

        profile = parse_paper_profile(f, problem_label=label, year=year)
        if profile:
            profile["competition"] = "CUMCM"
            cumcm_profiles.append(profile)

    # 2. 扫描 MCM/ICM
    print("🔍 正在深度挖掘 MCM/ICM 美赛论文...")
    for f in mcmicm_files:
        if "非论文" in f.name or f.name == "SUMMARY.md":
            continue
        stem = f.stem
        label = "Unknown"
        year = ""
        m_year = re.search(r'(199\d|200\d|201\d|202\d)', str(f))
        if m_year:
            year = m_year.group(1)
        m_label = re.search(r'([ABCDEF])-\d+', stem)
        if m_label:
            label = m_label.group(1).upper()

        profile = parse_paper_profile(f, problem_label=label, year=year)
        if profile:
            profile["competition"] = "MCMICM"
            mcmicm_profiles.append(profile)

    all_profiles = cumcm_profiles + mcmicm_profiles
    print(f"✅ 成功解析有效论文正文: CUMCM {len(cumcm_profiles)} 篇, MCM/ICM {len(mcmicm_profiles)} 篇, 总计 {len(all_profiles)} 篇")

    # ═══════════════════════════════════════════════════════════════════════════
    # 4. 统计与特征提炼
    # ═══════════════════════════════════════════════════════════════════════════

    def _calc_stats(numbers: list[int | float]) -> dict:
        if not numbers:
            return {"median": 0, "mean": 0, "min": 0, "max": 0, "p25": 0, "p75": 0}
        nums = sorted(numbers)
        n = len(nums)
        return {
            "median": round(statistics.median(nums), 1),
            "mean": round(statistics.mean(nums), 1),
            "min": nums[0],
            "max": nums[-1],
            "p25": round(nums[int(n * 0.25)], 1),
            "p75": round(nums[int(n * 0.75)], 1),
        }

    # 按题型分类 (A / B / C / D / E)
    by_problem = defaultdict(list)
    for p in cumcm_profiles:
        if p["problem_label"] in ("A", "B", "C", "D", "E"):
            by_problem[p["problem_label"]].append(p)

    problem_benchmarks = {}
    for label in sorted(by_problem.keys()):
        papers = by_problem[label]
        problem_benchmarks[label] = {
            "sample_size": len(papers),
            "chars": _calc_stats([p["total_chars"] for p in papers]),
            "figures": _calc_stats([p["figures"] for p in papers]),
            "display_math": _calc_stats([p["display_math"] for p in papers]),
            "inline_math": _calc_stats([p["inline_math"] for p in papers]),
            "table_rows": _calc_stats([p["table_rows"] for p in papers]),
            "abstract_len": _calc_stats([p["abstract_len"] for p in papers if p["abstract_len"] > 0]),
            "h2_sections": _calc_stats([p["h2_count"] for p in papers]),
            "h3_sections": _calc_stats([p["h3_count"] for p in papers]),
            "top_algorithms": Counter(
                algo
                for p in papers
                for cat, algos in p["algorithms"].items()
                for algo in algos
            ).most_common(15),
            "top_matlab_functions": Counter(
                fn for p in papers for fn in p["matlab_functions"]
            ).most_common(12)
        }

    # 全局 CUMCM 宏观基准
    global_cumcm_benchmark = {
        "sample_size": len(cumcm_profiles),
        "chars": _calc_stats([p["total_chars"] for p in cumcm_profiles]),
        "figures": _calc_stats([p["figures"] for p in cumcm_profiles]),
        "display_math": _calc_stats([p["display_math"] for p in cumcm_profiles]),
        "inline_math": _calc_stats([p["inline_math"] for p in cumcm_profiles]),
        "table_rows": _calc_stats([p["table_rows"] for p in cumcm_profiles]),
        "top_algorithms": Counter(
            algo
            for p in cumcm_profiles
            for cat, algos in p["algorithms"].items()
            for algo in algos
        ).most_common(20),
        "top_matlab_functions": Counter(
            fn for p in cumcm_profiles for fn in p["matlab_functions"]
        ).most_common(15)
    }

    # 算法大类共现排名
    category_counts = Counter(
        cat
        for p in cumcm_profiles
        for cat, algos in p["algorithms"].items()
        if algos
    )

    # 假设高频抽取
    all_assumptions = [
        asm for p in cumcm_profiles for asm in p["assumptions"]
    ]
    # 灵敏度方法统计
    sensitivity_methods = Counter(
        m
        for p in cumcm_profiles
        if p.get("sensitivity")
        for m in p["sensitivity"].get("methods", [])
    )
    perturbation_values = Counter(
        v
        for p in cumcm_profiles
        if p.get("sensitivity")
        for v in p["sensitivity"].get("perturbations", [])
    ).most_common(15)

    result_bundle = {
        "metadata": {
            "total_papers_analyzed": len(all_profiles),
            "cumcm_count": len(cumcm_profiles),
            "mcmicm_count": len(mcmicm_profiles),
            "extraction_timestamp": "2026-09-09",
        },
        "global_cumcm_benchmark": global_cumcm_benchmark,
        "problem_benchmarks": problem_benchmarks,
        "method_family_distribution": dict(category_counts),
        "top_assumptions_sampled": all_assumptions[:40],
        "sensitivity_practices": {
            "common_methods": dict(sensitivity_methods),
            "top_perturbation_ranges": perturbation_values,
        }
    }

    OUTPUT_JSON.write_text(json.dumps(result_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    ROOT_OUTPUT_JSON.write_text(json.dumps(result_bundle, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n💾 结构化基准已成功导出: {OUTPUT_JSON} 与 {ROOT_OUTPUT_JSON} ({len(json.dumps(result_bundle))} bytes)")

    # 打印前台可视化摘要
    print("\n" + "=" * 65)
    print(" 📊 国赛高频特征挖掘成果一览 (CUMCM Benchmark)")
    print("=" * 65)
    print(f"• 国赛篇幅中位数: {global_cumcm_benchmark['chars']['median']} 字符 (四分位区间: {global_cumcm_benchmark['chars']['p25']} ~ {global_cumcm_benchmark['chars']['p75']})")
    print(f"• 插图数量中位数: {global_cumcm_benchmark['figures']['median']} 张 (建议黄金配比: 6 ~ 10 张)")
    print(f"• 独立公式中位数: {global_cumcm_benchmark['display_math']['median']} 个, 行内公式中位数: {global_cumcm_benchmark['inline_math']['median']} 个")
    print(f"• 表格行数中位数: {global_cumcm_benchmark['table_rows']['median']} 行")
    print("\n🏆 Top 10 国赛高频核心算法:")
    for algo, cnt in global_cumcm_benchmark["top_algorithms"][:10]:
        print(f"   - {algo:<16} (出现于 {cnt} 篇论文, 渗透率 {cnt/len(cumcm_profiles):.1%})")

    print("\n💻 Top 10 国赛高频 MATLAB 求解器与核心函数:")
    for fn, cnt in global_cumcm_benchmark["top_matlab_functions"][:10]:
        print(f"   - {fn:<16} (出现于 {cnt} 篇论文)")

    print("\n🎯 各题型专属选型特征:")
    for label in ["A", "B", "C"]:
        if label in problem_benchmarks:
            bm = problem_benchmarks[label]
            algos_str = ", ".join(f"{a}({c})" for a, c in bm["top_algorithms"][:4])
            matlab_str = ", ".join(f"{f}({c})" for f, c in bm["top_matlab_functions"][:3])
            print(f"   【{label} 题】(样本 {bm['sample_size']} 篇) 字数中位: {bm['chars']['median']} | 图: {bm['figures']['median']} | 式: {bm['display_math']['median']}")
            print(f"      主流算法: {algos_str}")
            print(f"      求解工具: {matlab_str}")

    print("=" * 65)
    return result_bundle


if __name__ == "__main__":
    run_data_mining()
