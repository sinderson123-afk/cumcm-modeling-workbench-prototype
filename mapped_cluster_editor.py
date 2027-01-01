import streamlit as st
import json
import os

# ==================== 配置区 ====================
from config import GRAPH_JSON as JSON_PATH
# ====================================================

st.set_page_config(page_title="高维图谱编辑器", layout="wide", page_icon="🕸️")

st.title("🕸️ 国赛论文映射图谱编辑器 (Mapped Graph)")
st.markdown("在这里管理聚类簇。你可以新建空白簇、移动/删除论文，或手动将 `Unmapped` 簇重命名为真实的题号。")


# 1. 读取和状态管理
@st.cache_data
def load_data():
    if os.path.exists(JSON_PATH):
        with open(JSON_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


# 初始化各类 session_state
if 'graph_data' not in st.session_state:
    st.session_state.graph_data = load_data()
if 'reset_counter' not in st.session_state:
    st.session_state.reset_counter = 0  # 用于强制重置组件状态的计数器
if 'unsaved_changes' not in st.session_state:
    st.session_state.unsaved_changes = False  # 脏数据标记


def mark_dirty():
    """统一处理数据变更：标记未保存，并让计数器+1以重置UI组件状态"""
    st.session_state.unsaved_changes = True
    st.session_state.reset_counter += 1


data = st.session_state.graph_data

if not data:
    st.warning(f"⚠️ 未找到图谱数据！请确保 {JSON_PATH} 存在且已运行图谱映射脚本。")
    st.stop()

# 2. 侧边栏：年份选择与保存按钮
# 2. 侧边栏：年份选择与保存按钮
with st.sidebar:
    st.header("⚙️ 控制面板")
    years = sorted(list(data.keys()), reverse=True)
    selected_year = st.selectbox("📅 选择要编辑的年份", years)

    st.divider()

    # 🌟 优化：未保存变更提示
    if st.session_state.unsaved_changes:
        st.warning("⚠️ 发现未保存的修改，请记得保存！")

    if st.button("💾 保存所有修改到硬盘", type="primary", use_container_width=True):
        try:
            with open(JSON_PATH, "w", encoding="utf-8") as f:
                json.dump(st.session_state.graph_data, f, ensure_ascii=False, indent=4)
            st.session_state.unsaved_changes = False
            st.success("✅ 修改已成功写入硬盘！")
        except Exception as e:
            st.error(f"❌ 保存失败: {e}")

    st.write("")  # 增加一点空隙

    # 🌟 新增：热重载按钮 (强制从硬盘读取最新图谱)
    if st.button("🔄 重新从硬盘加载图谱", use_container_width=True):
        if st.session_state.unsaved_changes:
            st.error("请先保存当前修改，或刷新整个网页以强制丢弃修改。")
        else:
            # 清除 Streamlit 的底层缓存
            load_data.clear()
            # 重新覆盖会话状态
            st.session_state.graph_data = load_data()
            st.session_state.reset_counter += 1
            st.toast("🔄 图谱已与硬盘同步！", icon="✅")
            st.rerun()

# 3. 主界面：当前年份的数据展示与编辑
st.subheader(f"📍 {selected_year} 年的映射簇")

clusters = data.get(selected_year, {})

# ==================== 新建空白簇面板 ====================
with st.expander("➕ 新建空白簇 (用于接收被移出的论文)", expanded=False):
    c_new1, c_new2, c_new3 = st.columns([3, 4, 2])
    with c_new1:
        new_c_label = st.text_input("设定题号/标识 (如 D, E, 或 杂项分类)", key=f"add_lbl_{selected_year}")
    with c_new2:
        new_c_theme = st.text_input("设定主题名称", key=f"add_thm_{selected_year}")
    with c_new3:
        st.write("")
        st.write("")
        if st.button("➕ 立即创建", type="secondary", use_container_width=True):
            if not new_c_label.strip():
                st.error("标识不能为空！")
            elif new_c_label in clusters:
                st.error("❌ 该标识已存在！")
            else:
                st.session_state.graph_data[selected_year][new_c_label] = {
                    "theme": new_c_theme,
                    "papers": []
                }
                mark_dirty()
                st.toast(f"🎉 成功创建空簇：【{new_c_label} 题】", icon="✅")  # 🌟 优化：Toast轻提示
                st.rerun()
st.divider()
# =================================================================

if not clusters:
    st.info("这一年没有数据。")
else:
    # 遍历该年份下的所有簇（使用 list 包装以便在循环中安全删除）
    for prob_label, cluster_info in list(clusters.items()):
        theme = cluster_info.get("theme", "未知主题")
        papers = cluster_info.get("papers", [])

        icon = "✅" if "Unmapped" not in prob_label else "⚠️"
        expander_title = f"{icon} 【{prob_label} 题】 | 主题: {theme} ({len(papers)} 篇)"

        with st.expander(expander_title, expanded=True):

            # --- ⚙️ 簇属性设置与删除 ---
            st.markdown("##### ⚙️ 簇属性设置")
            c1, c2, c3, c4 = st.columns([3, 3, 2, 2])
            with c1:
                new_label = st.text_input("重命名题号", value=prob_label,
                                          key=f"lbl_{selected_year}_{prob_label}_{st.session_state.reset_counter}")
            with c2:
                new_theme = st.text_input("微调主题名称", value=theme,
                                          key=f"thm_{selected_year}_{prob_label}_{st.session_state.reset_counter}")
            with c3:
                st.write("")
                st.write("")
                if new_label != prob_label or new_theme != theme:
                    if st.button("🔄 应用修改", key=f"apply_{selected_year}_{prob_label}", type="primary"):
                        if new_label != prob_label:
                            if new_label in st.session_state.graph_data[selected_year]:
                                st.error("❌ 题号冲突！该题号已存在。")
                            else:
                                st.session_state.graph_data[selected_year][new_label] = st.session_state.graph_data[
                                    selected_year].pop(prob_label)
                                st.session_state.graph_data[selected_year][new_label]["theme"] = new_theme
                                mark_dirty()
                                st.rerun()
                        else:
                            st.session_state.graph_data[selected_year][prob_label]["theme"] = new_theme
                            mark_dirty()
                            st.rerun()
            with c4:
                st.write("")
                st.write("")
                # 🌟 优化：删除空簇功能
                if len(papers) == 0:
                    if st.button("🗑️ 删除此空簇", key=f"del_cluster_{selected_year}_{prob_label}",
                                 use_container_width=True):
                        del st.session_state.graph_data[selected_year][prob_label]
                        mark_dirty()
                        st.toast(f"🗑️ 已删除簇：【{prob_label} 题】")
                        st.rerun()

            st.divider()

            # --- 📄 论文列表与操作区 ---
            if not papers:
                st.caption("该簇内目前没有论文。你可以将其他论文移动到这里，或者点击上方按钮删除它。")
            else:
                for i, paper_title in enumerate(papers):
                    col1, col2, col3 = st.columns([6, 3, 1])

                    with col1:
                        st.markdown(f"- {paper_title}")

                    with col2:
                        other_labels = [l for l in clusters.keys() if l != prob_label]
                        if other_labels:
                            # 🌟 修复：加入 reset_counter 防止选项残留
                            target_label = st.selectbox(
                                "移动至...",
                                other_labels,
                                format_func=lambda x: f"【{x}题】",
                                key=f"select_{selected_year}_{prob_label}_{i}_{st.session_state.reset_counter}",
                                label_visibility="collapsed"
                            )
                            # 🌟 修复：加入 reset_counter 防止按钮 key 冲突
                            if st.button("移动 ↗️",
                                         key=f"move_{selected_year}_{prob_label}_{i}_{st.session_state.reset_counter}"):
                                st.session_state.graph_data[selected_year][prob_label]["papers"].remove(paper_title)
                                st.session_state.graph_data[selected_year][target_label]["papers"].append(paper_title)
                                mark_dirty()
                                st.rerun()

                    with col3:
                        if st.button("🗑️ 删除", type="primary",
                                     key=f"del_{selected_year}_{prob_label}_{i}_{st.session_state.reset_counter}"):
                            st.session_state.graph_data[selected_year][prob_label]["papers"].remove(paper_title)
                            mark_dirty()
                            st.rerun()