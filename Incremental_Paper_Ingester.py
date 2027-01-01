import re
import json
import dashscope

# ==================== 配置区 ====================
from config import GRAPH_JSON as JSON_PATH, DASHSCOPE_KEY

dashscope.api_key = DASHSCOPE_KEY


# ====================================================

def absorb_new_paper(year, new_paper_title):
    """
    增量论文吸附引擎：将单篇新论文精准归类到已有图谱中
    """
    # 1. 加载已有图谱
    try:
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            graph_data = json.load(f)
    except FileNotFoundError:
        print("❌ 找不到图谱文件。")
        return False

    if year not in graph_data or not graph_data[year]:
        print(f"⚠️ {year} 年的图谱完全为空，这篇新论文将作为该年的第一颗种子。")
        # 直接新建一个未映射簇
        graph_data[year] = {
            "Unmapped_Cluster_1": {
                "theme": "新入库待归纳主题",
                "papers": [new_paper_title]
            }
        }
        _save_graph(graph_data)
        return True

    year_clusters = graph_data[year]

    # 2. 检查去重（防止同一篇论文被反复投喂）
    for data in year_clusters.values():
        if new_paper_title in data.get("papers", []):
            print(f"⏭️ 论文《{new_paper_title}》已存在于 {year} 年图谱中，自动跳过。")
            return True

    # 3. 构建“簇画像”供大模型选择
    index_to_key = {}
    cluster_info = ""

    for idx, (label, data) in enumerate(year_clusters.items(), 1):
        index_to_key[str(idx)] = label
        theme = data.get("theme", "未知")
        sample_papers = " | ".join(data.get("papers", [])[:2])  # 抽取两篇代表作

        cluster_info += f"【选项 {idx}】题号标签：{label} | 核心主题：{theme}\n同类论文参考：{sample_papers}\n\n"

    # 4. 采用“防弹版数字投票” Prompt
    system_prompt = (
        "你是一个极其精准的文本分类引擎。我将给你一篇【新论文标题】和几个该年已有的【主题簇选项】。\n"
        "任务：请判断这篇新论文最应该被归类到哪一个主题簇中。\n"
        "要求：\n"
        "1. 严格输出最匹配的【选项编号】（仅输出一个阿拉伯数字，如 1、2、3），绝对不要输出其他任何文字！\n"
        "2. 如果你认为这篇新论文研究的内容与所有选项都截然不同（属于一个全新的题目），请输出数字 0。"
    )

    print(f"\n🧠 正在为新论文《{new_paper_title}》寻找归属簇...")

    try:
        response = dashscope.Generation.call(
            model='qwen-plus',
            messages=[
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': f"【新论文标题】：{new_paper_title}\n\n【已有主题簇选项】：\n{cluster_info}"}
            ],
            result_format='message'
        )

        if response.status_code == 200:
            result = response.output.choices[0]['message']['content'].strip()
            match = re.search(r'\d+', result)

            if match:
                choice = match.group()

                # 情景 A：独立开荒（创建新簇）
                if choice == '0':
                    new_cluster_name = f"Unmapped_Cluster_{len(year_clusters) + 1}"
                    print(f"  ✨ AI 判定其为独立新赛道，已创建新簇 [{new_cluster_name}]")
                    graph_data[year][new_cluster_name] = {
                        "theme": "新增独立赛题 (待人工核实)",
                        "papers": [new_paper_title]
                    }
                    _save_graph(graph_data)
                    return True

                # 情景 B：完美吸附（加入已有簇）
                if choice in index_to_key:
                    target_label = index_to_key[choice]
                    print(
                        f"  🧲 吸附成功！论文被精准归入: 【{target_label}】 (主题: {year_clusters[target_label]['theme']})")
                    graph_data[year][target_label]["papers"].append(new_paper_title)
                    _save_graph(graph_data)
                    return True

        print("⚠️ 大模型未能返回有效的数字选项。")
        return False

    except Exception as e:
        print(f"❌ 动态吸附失败: {e}")
        return False


def _save_graph(graph_data):
    """安全保存 JSON 数据的私有方法"""
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(graph_data, f, ensure_ascii=False, indent=4)
    print("  💾 图谱状态已安全更新。")


# --- 测试用例 ---
if __name__ == '__main__':
    test_year = "2024"
    test_title = "基于元胞自动机的十字路口红绿灯时序优化研究"
    absorb_new_paper(test_year, test_title)