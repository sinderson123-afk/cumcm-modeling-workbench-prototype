import os
import re
import json
import dashscope
from pathlib import Path

# ==================== 配置区 ====================
from config import DB_DIR as DATABASE_DIR, GRAPH_JSON as JSON_PATH, DASHSCOPE_KEY

dashscope.api_key = DASHSCOPE_KEY

DATABASE_DIR = str(DATABASE_DIR)


# ====================================================

def harvest_single_year_anchors(year_target):
    """只扫描指定年份的赛题锚点"""
    print(f"====== 🔍 启动 {year_target} 年定向扫描雷达 ======")
    anchors = {}
    db_path = Path(DATABASE_DIR) / year_target

    if not db_path.exists():
        print(f"❌ 找不到 {year_target} 年的数据库目录: {db_path}")
        return anchors

    for md_path in db_path.glob("*_赛题.md"):
        # 此时文件名应该是标准的，如 2004_A_赛题.md
        stem_parts = md_path.stem.split('_')
        if len(stem_parts) >= 3:
            year = stem_parts[0]
            prob = stem_parts[1].upper()

            with open(md_path, "r", encoding="utf-8") as f:
                content = f.read()[:800].replace("\n", " ")

            anchors[prob] = content
            print(f"  ⚓ 成功捕获标准赛题锚点: {year}年 {prob}题")

    return anchors


import re


def match_anchor_to_cluster(prob_label, prob_text, clusters_dict):
    """大模型红娘（防爆破版）：纯数字投票映射，屏蔽不可控的长字符串输出"""

    # 1. 建立隐式映射表：将选项数字映射回真实的内部 Key (如 '1' -> 'Unmapped_Cluster_1')
    index_to_key = {}
    cluster_info = ""

    for idx, (cluster_key, data) in enumerate(clusters_dict.items(), 1):
        index_to_key[str(idx)] = cluster_key
        # 根据不同脚本传入的数据结构进行兼容
        theme = data.get('theme', '未知主题') if isinstance(data, dict) else cluster_key
        papers = data.get("papers", []) if isinstance(data, dict) else data

        sample_papers = " | ".join(papers[:3])
        cluster_info += f"【选项 {idx}】主题：{theme}\n包含论文示例：{sample_papers}\n\n"

    system_prompt = (
        "你是一个数学建模竞赛的资深裁判。我将提供一段【赛题背景】和几个【候选论文簇】。\n"
        "任务：请判断这道赛题对应的是哪一个簇，并利用你的学术常识弥补语义鸿沟。\n"
        "要求：\n"
        "1. 严格输出最匹配的【选项编号】（仅输出一个阿拉伯数字，如 1、2、3），绝对不要输出其他任何文字、标点、字母或解释！\n"
        "2. 如果你认为没有任何一个簇能匹配，请输出数字 0。"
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

            # 2. 正则兜底：即便大模型又开始废话（如 "匹配选项 2"），直接暴力抓取第一个数字
            match = re.search(r'\d+', result)
            if match:
                choice = match.group()

                if choice == '0':
                    return None  # AI 认为无匹配项

                if choice in index_to_key:
                    return index_to_key[choice]  # 完美转译回内部 Key

        return None
    except Exception as e:
        print(f"⚠️ API 调用失败: {e}")
        return None


def main():
    print("====== ⚡ 启动增量映射引擎 (Incremental Update) ======")

    # 交互式询问用户要处理哪一年
    year_target = input("👉 请输入需要增量映射的年份 (如 2004): ").strip()

    if not year_target.isdigit() or len(year_target) != 4:
        print("❌ 年份格式错误。")
        return

    # 1. 提取该年份赛题锚点
    year_anchors = harvest_single_year_anchors(year_target)
    if not year_anchors:
        print(
            f"⚠️ 未在 {year_target} 年目录下发现赛题文件。请确保文件名如 2004_A_赛题.md 并存放在 Database/{year_target}/ 中。")
        return

    # 2. 加载大图谱
    try:
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            graph_data = json.load(f)
    except FileNotFoundError:
        print(f"❌ 找不到图谱文件: {JSON_PATH}")
        return

    if year_target not in graph_data:
        print(f"❌ 图谱中没有 {year_target} 年的聚类数据！")
        return

    print(f"\n====== 🕸️ 启动大模型定点映射 ======")

    year_clusters = graph_data[year_target]

    # 筛选出尚未映射或疑似需要重新映射的簇
    unmapped_clusters = {k: v for k, v in year_clusters.items() if "Unmapped" in k}

    if not unmapped_clusters:
        print(f"✅ {year_target} 年的所有簇似乎都已经映射成功，没有发现需要处理的 Unmapped 簇。")
        # 可选：如果你想强制重新映射已有的 A/B/C 簇，可以将 unmapped_clusters 设为 year_clusters，这里为了安全默认只处理未映射的
        return

    has_changes = False

    for prob_label, prob_text in year_anchors.items():
        if prob_label in year_clusters and "Unmapped" not in prob_label:
            print(f"  ⏭️ {prob_label} 题似乎已经存在且映射完成，跳过。")
            continue

        if not unmapped_clusters:
            break

        print(f"  🔍 正在为 {prob_label} 题寻找归属簇...")
        matched_label = match_anchor_to_cluster(prob_label, prob_text, unmapped_clusters)

        if matched_label:
            print(f"    🔗 匹配成功: [{prob_label} 题] 收编了原本的 '{matched_label}'")

            # 更新图谱结构：用真实的题号替换原来的 Unmapped 标签
            graph_data[year_target][prob_label] = graph_data[year_target].pop(matched_label)

            # 从待处理列表中移除
            del unmapped_clusters[matched_label]
            has_changes = True
        else:
            print(f"    ⚠️ 未找到 {prob_label} 题的匹配簇。")

    # 3. 保存更新
    if has_changes:
        print("\n====== 💾 正在保存增量更新后的图谱 ======")
        with open(JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(graph_data, f, ensure_ascii=False, indent=4)
        print(f"🎉 增量映射完成！数据已安全固化至: {JSON_PATH}")
    else:
        print("\nℹ️ 图谱结构未发生改变，无需保存。")


if __name__ == '__main__':
    main()