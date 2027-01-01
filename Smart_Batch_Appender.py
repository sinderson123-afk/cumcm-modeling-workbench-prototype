#!/usr/bin/env python3
"""
智能增量追加器 v2 — 使用增强 PipelineEngine + DeepSeek 判定
"""
import re, json, shutil, dashscope
from pathlib import Path
from datetime import datetime
from dashscope import Generation

from config import BASE_DIR, INBOX_DIR, DB_DIR, GRAPH_JSON, DASHSCOPE_KEY
from graph_io import load_graph, save_graph, GraphCorruptError
from Grand_Unified_Pipeline import PipelineEngine, deepseek
from Incremental_Anchor_Mapper import match_anchor_to_cluster

dashscope.api_key = DASHSCOPE_KEY

LOG_FILE = BASE_DIR / "append_log.txt"
SUPPORTED_EXTS = {'.doc', '.docx', '.pdf', '.md'}


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def collect_inbox_files():
    files = []
    for ext in SUPPORTED_EXTS:
        files.extend(INBOX_DIR.glob(f"*{ext}"))
    return files


def adsorb_paper_to_graph(year, paper_title, graph):
    """论文吸附逻辑，使用 DeepSeek 做精准判定"""
    if year not in graph:
        graph[year] = {}
    clusters = graph[year]

    for data in clusters.values():
        if paper_title in data.get("papers", []):
            log(f"    ⏭  已存在，跳过")
            return False

    if not clusters:
        graph[year]["Unmapped_Cluster_1"] = {
            "theme": "新入库待归纳主题",
            "papers": [paper_title]
        }
        log(f"    ✨ 创建 Unmapped_Cluster_1")
        return True

    # 构建选项供 LLM 选择
    index_to_key = {}
    cluster_info = ""
    for idx, (label, data) in enumerate(clusters.items(), 1):
        index_to_key[str(idx)] = label
        theme = data.get("theme", "未知")
        samples = " | ".join(data.get("papers", [])[:2])
        cluster_info += f"[{idx}] {label} | {theme}\n{samples}\n\n"

    prompt = f"""判断这篇论文属于哪个簇。输出数字编号(1-{len(clusters)})，全新主题输出 0，只输出数字。

论文: {paper_title}

{cluster_info}"""
    resp = deepseek(prompt, 10)
    if not resp:
        return False

    choice = re.search(r'\d+', resp)
    if not choice:
        return False

    choice = choice.group()
    if choice == '0':
        new_label = f"Unmapped_Cluster_{len(clusters) + 1}"
        graph[year][new_label] = {
            "theme": "新增独立赛题 (待人工核实)",
            "papers": [paper_title]
        }
        log(f"    ✨ 新簇 {new_label}")
        return True
    elif choice in index_to_key:
        target = index_to_key[choice]
        graph[year][target]["papers"].append(paper_title)
        log(f"    🧲 → {target}")
        return True

    return False


def process_new_files():
    log("===== 智能增量追加 v2 =====")

    files = collect_inbox_files()
    if not files:
        log("Inbox 为空。")
        return

    log(f"发现 {len(files)} 个文件。")

    # 阶段1-3: 使用增强引擎
    engine = PipelineEngine()
    engine.convert_docs_to_pdfs()
    engine.convert_pdfs_to_mds()
    engine.clean_and_ingest()

    if not engine.csv_records:
        log("无新文件入库。")
        return

    # 加载图谱
    try:
        graph = load_graph()
    except GraphCorruptError as e:
        log(f"❌ {e}")
        return

    year_new_papers = {}
    year_new_problems = {}

    for rec in engine.csv_records:
        year = rec["年份"]
        title = rec["标题"]
        ftype = rec.get("类型", "paper")
        prob_label = rec.get("题号", "")
        rel_path = Path(rec["物理路径"])
        abs_path = DB_DIR / rel_path

        if ftype == "problem_statement" and prob_label:
            try:
                with open(abs_path, 'r', encoding='utf-8', errors='ignore') as f:
                    ptext = f.read()[:800].replace('\n', ' ')
            except Exception:
                continue
            if year not in year_new_problems:
                year_new_problems[year] = {}
            year_new_problems[year][prob_label] = ptext
        else:
            if year not in year_new_papers:
                year_new_papers[year] = []
            year_new_papers[year].append(title)

    changed = False

    # 吸附论文
    if year_new_papers:
        log(f"\n📥 吸附论文 ({sum(len(v) for v in year_new_papers.values())} 篇)")
        for year, titles in year_new_papers.items():
            if year not in graph:
                graph[year] = {}
            for t in titles:
                if adsorb_paper_to_graph(year, t, graph):
                    changed = True

    # 匹配赛题
    if year_new_problems:
        log(f"\n🔗 匹配赛题 ({sum(len(v) for v in year_new_problems.values())} 题)")
        for year, probs in year_new_problems.items():
            if year not in graph or not graph[year]:
                continue
            unmapped = {k: v for k, v in graph[year].items() if "Unmapped" in k}
            if not unmapped:
                continue
            for prob_label, prob_text in probs.items():
                if prob_label in graph[year]:
                    continue
                matched = match_anchor_to_cluster(prob_label, prob_text, unmapped)
                if matched:
                    graph[year][prob_label] = graph[year].pop(matched)
                    log(f"    🔗 {prob_label}题 ← {matched}")
                    changed = True
                    del unmapped[matched]

    # 保存
    if changed:
        save_graph(graph)
        log("✅ 图谱已更新。")

    # 阶段5: 自检
    engine.self_check_and_fix()

    # 阶段6: 仅对新入库年份做增量去重
    affected = set(list(year_new_papers.keys()) + list(year_new_problems.keys()))
    affected.discard("UnknownYear")
    if affected:
        import subprocess, sys as _sys
        years_arg = ",".join(sorted(affected))
        log(f"🧹 对受影响年份运行增量去重: {years_arg}")
        subprocess.run(
            [_sys.executable, str(BASE_DIR / "fuzzy_deduplicator.py"), "--year", years_arg],
            cwd=str(BASE_DIR)
        )

    log("===== 完成 =====\n")


if __name__ == "__main__":
    process_new_files()
