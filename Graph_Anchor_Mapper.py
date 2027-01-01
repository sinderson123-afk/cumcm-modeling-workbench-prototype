import os
import json
import dashscope
from pathlib import Path

# ==================== 配置区 ====================
from config import CLUSTER_JSON as CLUSTER_JSON_PATH, GRAPH_JSON as MAPPED_JSON_PATH, DB_DIR as LEGACY_DATA_DIR, DASHSCOPE_KEY

dashscope.api_key = DASHSCOPE_KEY

LEGACY_DATA_DIR = str(LEGACY_DATA_DIR)


# ====================================================

def harvest_problem_anchors():
    """扫描目录，直接从规范文件名中收集赛题锚点"""
    print("====== 🔍 启动锚点扫描雷达 ======")
    anchors = {}
    legacy_path = Path(LEGACY_DATA_DIR)

    for md_path in legacy_path.rglob("*.md"):
        if "赛题" in md_path.name:
            # 直接解析文件名，例如：2025_B_赛题.md
            stem_parts = md_path.stem.split('_')
            if len(stem_parts) >= 3 and stem_parts[2] == "赛题":
                year = stem_parts[0]
                prob = stem_parts[1].upper()

                with open(md_path, "r", encoding="utf-8") as f:
                    content = f.read()[:800].replace("\n", " ")

                if year not in anchors:
                    anchors[year] = {}
                anchors[year][prob] = content
                print(f"  ⚓ 成功捕获标准赛题锚点: {year}年 {prob}题")
    return anchors


def match_anchor_to_cluster(prob_label, prob_text, clusters_dict):
    """大模型红娘：将赛题文本与最匹配的主题簇连线"""

    # 构造可供选择的簇信息
    cluster_info = ""
    for idx, (theme, papers) in enumerate(clusters_dict.items(), 1):
        # 挑前三篇论文作为这个簇的代表
        sample_papers = " | ".join(papers[:3])
        cluster_info += f"【选项 {idx}】簇名称：'{theme}'\n包含论文示例：{sample_papers}\n\n"

    system_prompt = (
        "你是一个数学建模竞赛的资深裁判。我将提供一段【赛题背景】和几个【候选论文簇】。\n"
        "任务：请判断这道赛题对应的是哪一个簇，并利用你的学术常识弥补语义鸿沟。\n"
        "要求：\n"
        "1. 严格输出最匹配的【簇名称】原文，不要加任何标点、多余文字或选项序号。\n"
        "2. 如果你认为没有任何一个簇能匹配，请输出 'None'。"
    )

    try:
        response = dashscope.Generation.call(
            model='qwen-plus',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user',
                 'content': f"【赛题背景】（{prob_label}题）：\n{prob_text}\n\n【候选论文簇】：\n{cluster_info}"}
            ],
            result_format='message'
        )
        if response.status_code == 200:
            result = response.output.choices[0]['message']['content'].strip()
            # 校验 AI 输出的是否真的是我们提供的簇名称
            for theme in clusters_dict.keys():
                if theme in result:
                    return theme
        return None
    except Exception as e:
        print(f"⚠️ 连线失败: {e}")
        return None


def main():
    # 1. 提取所有赛题锚点
    anchors = harvest_problem_anchors()
    if not anchors: return

    # 2. 加载之前生成的无监督聚类 JSON
    try:
        with open(CLUSTER_JSON_PATH, "r", encoding="utf-8") as f:
            unmapped_graph = json.load(f)
    except FileNotFoundError:
        print(f"❌ 找不到初始聚类文件: {CLUSTER_JSON_PATH}")
        return

    mapped_graph = {}

    print("\n====== 🕸️ 启动大模型图谱连线 (Anchor Mapping) ======")

    for year, clusters in unmapped_graph.items():
        print(f"\n📅 正在处理 {year} 年的图谱...")
        mapped_graph[year] = {}

        # 复制一份未匹配的簇列表，用于“排除法”
        remaining_clusters = dict(clusters)

        # 如果这一年我们有赛题锚点
        if year in anchors:
            year_anchors = anchors[year]

            for prob_label, prob_text in year_anchors.items():
                if not remaining_clusters: break  # 已经全部分配完了

                print(f"  🔍 正在为 {prob_label} 题寻找归属簇...")
                matched_theme = match_anchor_to_cluster(prob_label, prob_text, remaining_clusters)

                if matched_theme:
                    print(f"    🔗 匹配成功: [{prob_label} 题] 绑定到了 '{matched_theme}'")
                    # 重新组织数据结构：把题号作为主键
                    mapped_graph[year][prob_label] = {
                        "theme": matched_theme,
                        "papers": remaining_clusters[matched_theme]
                    }
                    # 从候选池中移除该簇
                    del remaining_clusters[matched_theme]
                else:
                    print(f"    ⚠️ 未找到 {prob_label} 题的匹配簇。")

        # 💡 排除法收尾 (Process of Elimination)
        # 如果这一年本科组只有 A、B 两道题，我们又刚好匹配了 A 和 B，剩下的簇怎么办？
        # 它大概率是缺失了赛题锚点的 C、D 或 E。
        if remaining_clusters:
            print(f"  🧹 触发排除法机制：该年还有 {len(remaining_clusters)} 个簇未打上题号。")
            counter = 1
            for theme, papers in remaining_clusters.items():
                # 暂时打上 Unmapped 标签，等待未来赛题补齐
                temp_label = f"Unmapped_Cluster_{counter}"
                mapped_graph[year][temp_label] = {
                    "theme": theme,
                    "papers": papers
                }
                counter += 1
                print(f"    🏷️ 标记待定簇: [{temp_label}] -> '{theme}'")
        else:
            print(f"  ✨ {year} 年所有簇已完美映射，没有遗漏！")

    # 3. 保存带有明确题号属性的新图谱
    print("\n====== 💾 正在保存高维结构化图谱 ======")
    with open(MAPPED_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(mapped_graph, f, ensure_ascii=False, indent=4)

    print(f"🎉 映射完成！最终图谱已生成: {MAPPED_JSON_PATH}")


if __name__ == '__main__':
    main()