import os
import json
import subprocess
from pathlib import Path
from datetime import datetime
import signal
import psutil
import zipfile
import re
import tempfile  # 新增：用于创建阅后即焚的临时文件夹
import shutil    # 新增：用于移动文件
import sys
import urllib.request
import time
import webbrowser
sys.stdout.reconfigure(encoding='utf-8')
try:
    import py7zr
    PY7ZR_AVAILABLE = True
except ImportError:
    PY7ZR_AVAILABLE = False


# ==================== 配置区 ====================
from config import BASE_DIR, BACKUP_DIR, INBOX_DIR, DB_DIR, GRAPH_JSON, LOG_FILE
from graph_io import load_graph, save_graph, GraphCorruptError
BACKUP_DIR_DATA = Path(os.environ.get("BACKUP_DATA_DIR", str(BACKUP_DIR / "data_source")))  # 赛题打捞用可选本地备份目录
from checkpoint import create_snapshot as snapshot
import os

# 动态查找脚本
def find_script(filename):
    path = BASE_DIR / filename
    return str(path) if path.exists() else None

PIPELINE_SCRIPT = find_script("Grand_Unified_Pipeline.py")
FULL_MAPPER_SCRIPT = find_script("Graph_Anchor_Mapper.py")
INCREMENTAL_MAPPER_SCRIPT = find_script("Incremental_Anchor_Mapper.py")
EDITOR_SCRIPT = find_script("mapped_cluster_editor.py")
INGESTER_SCRIPT = find_script("Incremental_Paper_Ingester.py")
DEDUP_SCRIPT = find_script("fuzzy_deduplicator.py")

EDITOR_PID_FILE = BASE_DIR / ".editor_pid"

# 尝试导入 GUI 支持
try:
    import tkinter as tk
    from tkinter import filedialog
    GUI_AVAILABLE = True
except ImportError:
    GUI_AVAILABLE = False

# ==================== 编辑器后台管理 ====================
def start_editor():
    """后台启动 Streamlit 编辑器，带智能轮询等待机制"""
    if not EDITOR_SCRIPT:
        print("❌ 找不到可视化编辑器脚本 mapped_cluster_editor.py")
        return False

    if EDITOR_PID_FILE.exists():
        with open(EDITOR_PID_FILE, "r") as f:
            pid = int(f.read().strip())
        if psutil.pid_exists(pid):
            print(f"⚠️ 编辑器已在运行中 (PID: {pid})，请先关闭后再启动。")
            return False
        else:
            EDITOR_PID_FILE.unlink()

    print("🌐 正在后台启动 Streamlit 引擎...")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "streamlit", "run", EDITOR_SCRIPT],
            cwd=BASE_DIR,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        )
        with open(EDITOR_PID_FILE, "w") as f:
            f.write(str(proc.pid))

        print("⏳ 正在等待端口开放，请稍候...")
        # 智能轮询：最多等待 15 秒
        for _ in range(15):
            try:
                # 探测 Streamlit 的底层健康接口
                urllib.request.urlopen("http://localhost:8501/_stcore/health", timeout=1)
                webbrowser.open("http://localhost:8501")
                print(f"✅ 编辑器已就绪 (PID: {proc.pid})，浏览器已自动拉起！")
                return True
            except:
                time.sleep(1)

        print("⚠️ 启动似乎有些缓慢，请稍后手动在浏览器中打开: http://localhost:8501")
        return True
    except Exception as e:
        print(f"❌ 启动编辑器失败: {e}")
        return False

def stop_editor():
    if not EDITOR_PID_FILE.exists():
        print("ℹ️ 当前没有运行中的编辑器。")
        return False

    with open(EDITOR_PID_FILE, "r") as f:
        pid = int(f.read().strip())

    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            os.kill(pid, signal.SIGTERM)
        print(f"✅ 编辑器进程 (PID: {pid}) 已关闭。")
        EDITOR_PID_FILE.unlink()
        return True
    except Exception as e:
        print(f"⚠️ 关闭编辑器失败: {e}")
        if EDITOR_PID_FILE.exists():
            EDITOR_PID_FILE.unlink()
        return False

# ==================== 辅助函数 ====================
def log(msg):
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{timestamp}] {msg}"
    print(line)
    try:
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except:
        pass

def run_script(script_path, desc):
    if not script_path or not os.path.exists(script_path):
        log(f"❌ 找不到脚本: {desc}")
        return False
    log(f"⚙️ 正在执行: {desc}...")
    result = subprocess.run([sys.executable, script_path], cwd=BASE_DIR)
    if result.returncode != 0:
        log(f"❌ {desc} 执行失败（返回码 {result.returncode}）")
        return False
    log(f"✅ {desc} 执行完毕。")
    return True

def run_interactive_script(script_path, desc):
    if not script_path or not os.path.exists(script_path):
        log(f"❌ 找不到脚本: {desc}")
        return False
    log(f"⚙️ 正在启动交互式脚本: {desc}...")
    result = subprocess.run([sys.executable, script_path], cwd=BASE_DIR,
                            stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
    if result.returncode != 0:
        log(f"⚠️ {desc} 执行异常退出（返回码 {result.returncode}）")
        return False
    return True

# ==================== 环境自检 ====================
def check_environment():
    print("\n===== 环境自检 =====")
    scripts = {
        "大一统引擎": PIPELINE_SCRIPT,
        "全量图谱映射器": FULL_MAPPER_SCRIPT,
        "增量映射器": INCREMENTAL_MAPPER_SCRIPT,
        "可视化编辑器": EDITOR_SCRIPT,
        "增量吸附器": INGESTER_SCRIPT,
        "模糊去重器": DEDUP_SCRIPT
    }
    all_ok = True
    for name, path in scripts.items():
        if path and os.path.exists(path):
            print(f"  ✅ {name}: {path}")
        else:
            print(f"  ❌ {name}: 缺失!")
            all_ok = False

    for d in [INBOX_DIR, DB_DIR]:
        if not d.exists():
            d.mkdir(parents=True, exist_ok=True)
            print(f"  📁 已创建目录: {d}")

    if GRAPH_JSON.exists():
        print("  📊 图谱文件: 已存在")
    else:
        print("  📊 图谱文件: 尚未生成（首次运行将自动创建）")
    return all_ok

# ===健康检查===
def check_database_status():
    """升级版健康检查：双向对齐与智能自愈"""
    if not GRAPH_JSON.exists():
        print("❌ 找不到图谱文件，请先运行一次完整流水线。")
        return

    try:
        graph = load_graph()
    except GraphCorruptError as e:
        print(f"❌ {e}")
        return

    ghost_records = []  # 图谱有，但硬盘没有
    orphan_files = []  # 硬盘有，但图谱没有

    print("\n====== 📊 数据库双向健康度体检 ======")

    # ========== 第一部分：结构化缺失数据报告 ==========
    print("\n" + "—" * 50)
    print("  📋 缺失数据报告")
    print("—" * 50)

    standard_labels = {'A', 'B', 'C', 'D', 'E'}
    has_any_missing = False

    for year in sorted(graph.keys()):
        year_dir = DB_DIR / year
        clusters = graph[year]

        year_labels = [l for l in clusters.keys()
                       if l in standard_labels and isinstance(clusters[l], dict)]

        missing_problems = []
        zero_paper_labels = []

        for label in sorted(year_labels):
            data = clusters[label]
            prob_file = year_dir / f"{year}_{label}_赛题.md"
            if not prob_file.exists():
                missing_problems.append(label)

            paper_count = len(data.get("papers", []))
            if paper_count == 0:
                zero_paper_labels.append(label)

        if missing_problems or zero_paper_labels:
            has_any_missing = True
            print(f"\n  📅 {year}年:")
            if missing_problems:
                print(f"     ❌ 缺失赛题文件: {', '.join(missing_problems)}")
            if zero_paper_labels:
                print(f"     ⚠️  缺乏论文样本（论文数为0）: {', '.join(zero_paper_labels)}")

    if not has_any_missing:
        print("\n  ✅ 所有年份赛题与论文样本完整，无缺失项！")

    print("\n" + "—" * 50)
    print("  双向对齐扫描（图谱 ↔ 物理文件）")
    print("—" * 50)

    # 1. 正向扫描：图谱 -> 硬盘 (寻找幽灵记录)
    for year in sorted(graph.keys(), reverse=True):
        clusters = graph[year]
        year_dir = DB_DIR / year

        for label, data in clusters.items():
            # 查赛题幽灵
            if len(label) == 1 and label.isalpha():
                prob_file = year_dir / f"{year}_{label.upper()}_赛题.md"
                if not prob_file.exists():
                    ghost_records.append({"type": "赛题", "year": year, "label": label})

            # 查论文幽灵
            for paper_title in data.get("papers", []):
                clean_title = "".join(c for c in paper_title if c.isalnum())
                found = False
                if year_dir.exists():
                    for md in year_dir.glob("*.md"):
                        clean_md = "".join(c for c in md.stem if c.isalnum())
                        if clean_title in clean_md or clean_md in clean_title:
                            found = True
                            break
                if not found:
                    ghost_records.append({"type": "论文", "year": year, "label": label, "title": paper_title})

    # 2. 反向扫描：硬盘 -> 图谱 (寻找黑户文件)
    for year_dir in DB_DIR.iterdir():
        if not year_dir.is_dir() or not year_dir.name.isdigit(): continue
        year = year_dir.name

        # 收集图谱中该年所有的安全论文标题
        graph_papers_clean = []
        if year in graph:
            for data in graph[year].values():
                graph_papers_clean.extend(["".join(c for c in p if c.isalnum()) for p in data.get("papers", [])])

        for md in year_dir.glob("*.md"):
            if "赛题" in md.name: continue  # 赛题在正向扫描里处理了
            clean_md = "".join(c for c in md.stem if c.isalnum())
            is_registered = any(clean_md in gp or gp in clean_md for gp in graph_papers_clean)
            if not is_registered:
                orphan_files.append({"year": year, "file": md})

    # 3. 打印体检报告
    if not ghost_records and not orphan_files:
        print("🌟 完美！图谱账本与底层物理仓库 100% 对齐，极其健康！")
        return

    print("⚠️ 警告：检测到图谱状态与物理硬盘脱节！\n")
    if ghost_records:
        print(f"👻 发现 {len(ghost_records)} 条幽灵记录 (图谱里有，但硬盘文件已丢失):")
        for g in ghost_records[:5]:  # 只打前5个防止刷屏
            print(f"   - [{g['year']}年] {g['type']}: {g.get('title', g['label'] + '题')}")
        if len(ghost_records) > 5: print("   ... (剩余省略)")

    if orphan_files:
        print(f"\n📦 发现 {len(orphan_files)} 份黑户文件 (硬盘里有，但未登记在图谱中):")
        for o in orphan_files[:5]:
            print(f"   - [{o['year']}年] 论文: {o['file'].name}")
        if len(orphan_files) > 5: print("   ... (剩余省略)")

    # 4. 触发智能自愈检查点
    print("\n" + "-" * 50)
    choice = input("👉 是否授权系统执行【自动修正图谱】以匹配底层硬盘？(y/n): ").strip().lower()

    if choice == 'y':
        changes_made = False

        # 修复幽灵记录 (从图谱剔除)
        for g in ghost_records:
            if g['type'] == '论文':
                graph[g['year']][g['label']]['papers'].remove(g['title'])
                changes_made = True
            elif g['type'] == '赛题':
                # 如果赛题丢了，把这个簇变回 Unmapped 状态
                old_data = graph[g['year']].pop(g['label'])
                graph[g['year']][f"Unmapped_Recovery_{g['label']}"] = old_data
                changes_made = True

        # 修复黑户文件 (强制吸纳入图谱的回收站)
        for o in orphan_files:
            year = o['year']
            title = o['file'].stem.split('_', 1)[-1]  # 提取标题
            if year not in graph:
                graph[year] = {}
            if "System_Recovered" not in graph[year]:
                graph[year]["System_Recovered"] = {"theme": "系统自愈找回的未分类论文", "papers": []}
            graph[year]["System_Recovered"]["papers"].append(title)
            changes_made = True

        if changes_made:
            save_graph(graph)
            print(
                "✅ 自愈完成！图谱已重新洗牌并与硬盘对齐。未分类的论文已放入 'System_Recovered' 簇中，你可以去 Web 编辑器手动归类。")
    else:
        print("🚫 已取消修复。请注意，脱节状态可能会导致 Web 编辑器出现异常报错。")

# ==================== 一键导入流水线 ====================
def one_click_ingest():
    files_to_process = []

    if GUI_AVAILABLE:
        root = tk.Tk()
        root.withdraw()
        files = filedialog.askopenfilenames(
            title="选择要导入的论文/赛题文件",
            filetypes=[("文档", "*.doc *.docx *.pdf *.md")]
        )
        if files:
            for fp in files:
                source_path = Path(fp).resolve()
                dest_path = (INBOX_DIR / Path(fp).name).resolve()

                # 🛡️ 核心防御：如果源文件和目标文件是同一个，直接跳过复制操作！
                if source_path != dest_path:
                    try:
                        shutil.copy2(fp, dest_path)
                    except PermissionError:
                        print(f"  ❌ 警告: 文件被占用，无法复制: {Path(fp).name} (请关闭可能占用该文件的软件)")
                        continue

                files_to_process.append(dest_path.name)
            print(f"已准备好 {len(files_to_process)} 个文件。")
    else:
        print("🖥️ GUI 不可用。请手动将文件复制到以下路径：")
        print(f"   {INBOX_DIR}")
        input("\n放入文件后按 Enter 继续...")
        for ext in ['.doc', '.docx', '.pdf', '.md']:
            for f in INBOX_DIR.glob(f"*{ext}"):
                files_to_process.append(f.name)

    if not files_to_process:
        print("❌ Inbox 中未发现任何支持的文件，取消操作。")
        return

    print(f"\n即将处理 {len(set(files_to_process))} 个文件。")
    if run_script(PIPELINE_SCRIPT, "大一统引擎"):
        if run_script(FULL_MAPPER_SCRIPT, "全量图谱映射器"):
            print("\n🎉 流水线执行完成！")
            cleanup = input("是否清空 Inbox 文件夹？(y/n): ").strip().lower()
            if cleanup == 'y':
                exts = {'.doc', '.docx', '.pdf', '.md'}
                for f in INBOX_DIR.iterdir():
                    if f.suffix.lower() in exts:
                        f.unlink()
                print("🧹 Inbox 已清空。")
            else:
                print("📂 Inbox 文件保留，请手动管理。")
        else:
            print("❌ 全量映射器执行失败，流水线中断。")
    else:
        print("❌ 大一统引擎执行失败，流水线中断。")

# ==================== 增量吸附单篇论文 ====================
def adsorb_paper_interactive():
    print("\n📥 增量吸附单篇论文")
    year = input("请输入年份（如 2025）: ").strip()
    title = input("请输入论文完整标题: ").strip()
    if not year or not title:
        print("❌ 年份或标题不能为空。")
        return

    # 尝试从 Incremental_Paper_Ingester 导入函数（如果文件存在）
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("Incremental_Paper_Ingester", INGESTER_SCRIPT)
        ingester = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ingester)
        ingester.absorb_new_paper(year, title)
    except Exception as e:
        print(f"❌ 加载增量吸附模块失败: {e}")

# == 删除文件 ==
def garbage_collection():
    """🗑️ 垃圾回收器：物理删除 JSON 账本外所有的孤儿文件"""
    print("\n====== 🗑️ 启动底层物理垃圾回收 (Garbage Collection) ======")

    if not GRAPH_JSON.exists():
        print("❌ 找不到图谱文件，无法进行比对！")
        return

    try:
        graph = load_graph()
    except GraphCorruptError as e:
        print(f"❌ {e}")
        return

    deleted_count = 0

    # 遍历 Database 里的每一个年份文件夹
    for year_dir in DB_DIR.iterdir():
        if not year_dir.is_dir(): continue

        year = year_dir.name
        if year not in graph:
            continue

        # 1. 收集这一年 JSON 账本里所有合法的“论文标题”和“赛题题号”
        valid_papers = set()
        valid_probs = set()
        for label, data in graph[year].items():
            if "Unmapped" not in label:
                valid_probs.add(label)  # 记录合法的题号 (如 A, B, C)
            valid_papers.update(data.get("papers", []))

        # 2. 巡查物理硬盘里的每一个文件
        for md_file in year_dir.glob("*.md"):
            # 赛题校验
            if "赛题" in md_file.name:
                # 文件名例如：2004_A_赛题.md，提取出 'A'
                prob_match = md_file.stem.split('_')
                if len(prob_match) >= 2 and prob_match[1] not in valid_probs:
                    print(f"  🔥 发现孤儿赛题，执行销毁: {md_file.name}")
                    md_file.unlink()
                    deleted_count += 1
                continue

            # 论文校验：检查合法的标题是否包含在文件名中
            # 因为入库时文件名是 sanitize_name 过的，所以做子串匹配最稳妥
            is_valid = False
            for safe_title in valid_papers:
                # 简单去除非法字符做模糊匹配比对
                clean_title = "".join(c for c in safe_title if c.isalnum())
                clean_filename = "".join(c for c in md_file.stem if c.isalnum())
                if clean_title in clean_filename or clean_filename in clean_title:
                    is_valid = True
                    break

            if not is_valid:
                print(f"  🔥 发现孤儿论文，执行销毁: {md_file.name}")
                md_file.unlink()
                deleted_count += 1

    print(f"\n✅ 垃圾回收完成！共物理删除了 {deleted_count} 个未登记的孤儿文件。")

# == 补全赛题 ==
def auto_fetch_missing_problems():
    """🚁 全自动打捞无人机：扫描备份库，提取缺失的赛题并丢入 Inbox"""
    print("\n====== 🚁 启动无人机：全自动打捞缺失赛题 ======")

    if not BACKUP_DIR_DATA.exists():
        print(f"❌ 找不到备份目录: {BACKUP_DIR_DATA}，请检查路径。")
        return

    if not PY7ZR_AVAILABLE:
        print("⚠️ 警告: 未安装 py7zr 库，系统将跳过 .7z 文件的打捞。请执行: pip install py7zr")

    extracted_count = 0

    for archive_path in BACKUP_DIR_DATA.glob("*.*"):
        ext_lower = archive_path.suffix.lower()
        if ext_lower not in ['.zip', '.7z']:
            continue

        name_lower = archive_path.stem.lower()

        # 1. 提取年份
        year_match = re.search(r'(19\d{2}|20\d{2})', name_lower)
        if not year_match: continue
        year = year_match.group(1)

        # 2. 提取题号
        clean_name = re.sub(rf'cumcm|{year}', '', name_lower)
        prob_match = re.search(r'([a-e])', clean_name)
        if not prob_match: continue
        prob = prob_match.group(1).upper()

        # 3. 查档校验
        expected_md = DB_DIR / year / f"{year}_{prob}_赛题.md"
        if expected_md.exists() and expected_md.stat().st_size > 0:
            continue

        print(f"  🔍 锁定目标压缩包: {archive_path.name} -> 内含 {year}年 {prob}题")

        target_exts = ['.doc', '.docx', '.pdf']
        dest_path = None

        try:
            if ext_lower == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as z:
                    for file_info in z.infolist():
                        if "__MACOSX" in file_info.filename or file_info.is_dir(): continue
                        file_ext = Path(file_info.filename).suffix.lower()
                        if file_ext in target_exts:
                            source_file = z.open(file_info)
                            dest_path = INBOX_DIR / f"{year}_{prob}_赛题{file_ext}"
                            with open(dest_path, "wb") as f_out:
                                f_out.write(source_file.read())
                            break

            elif ext_lower == '.7z' and PY7ZR_AVAILABLE:
                with py7zr.SevenZipFile(archive_path, mode='r') as z:
                    # 1. 先获取 7z 压缩包内的文件目录清单
                    all_names = z.getnames()
                    target_file_inside = None

                    # 2. 寻找我们需要的文档
                    for name in all_names:
                        if "__MACOSX" in name or name.endswith('/'): continue
                        if Path(name).suffix.lower() in target_exts:
                            target_file_inside = name
                            break

                    if target_file_inside:
                        file_ext = Path(target_file_inside).suffix.lower()
                        dest_path = INBOX_DIR / f"{year}_{prob}_赛题{file_ext}"

                        # 3. 创建临时安全屋 (代码运行完毕自动销毁)
                        with tempfile.TemporaryDirectory() as temp_dir:
                            # 仅提取锁定的那一个文件到临时文件夹
                            z.extract(targets=[target_file_inside], path=temp_dir)

                            # 获取解压后的物理路径 (处理原压缩包可能包含的嵌套文件夹)
                            extracted_physical_path = Path(temp_dir) / target_file_inside

                            # 4. 暴力提取、改名并移交 Inbox
                            shutil.move(str(extracted_physical_path), str(dest_path))

            if dest_path and dest_path.exists():
                print(f"    ✅ 成功打捞！已强制重命名为 '{dest_path.name}' 并投递至 Inbox。")
                extracted_count += 1

        except Exception as e:
            print(f"    ❌ 打捞 {archive_path.name} 失败: {e}")

    if extracted_count > 0:
        print(f"\n🎉 满载而归！共打捞出 {extracted_count} 份急需的赛题文档。")
        choice = input("👉 是否立即挂载 [9] 智能增量追加器，将它们融入图谱？(y/n): ").strip().lower()
        if choice == 'y':
            script_path = find_script("Smart_Batch_Appender.py")
            run_script(script_path, "智能增量追加器")
    else:
        print("\n🤷 备份库中没有发现图谱缺失的赛题压缩包。")

    # 6. 打捞完成后的交接仪式
    if extracted_count > 0:
        print(f"\n🎉 满载而归！共打捞出 {extracted_count} 份急需的赛题文档。")
        choice = input("👉 是否立即挂载 [9] 智能增量追加器，将它们融入图谱？(y/n): ").strip().lower()
        if choice == 'y':
            script_path = find_script("Smart_Batch_Appender.py")
            run_script(script_path, "智能增量追加器")
    else:
        print("\n🤷 备份库中没有发现图谱缺失的赛题压缩包。")

# ==================== 全局论文命名规范化 ====================
def sanitize_filename(name):
    return re.sub(r'[\\/:*?"<>|]', '', name)

def clean_title_for_rename(raw_title):
    t = raw_title.strip()
    t = re.sub(r'^\d{4}(?:_\d{4}_[A-Z])?_', '', t)
    t = re.sub(r'^[A-Z]题[_\-：:\s]*', '', t)
    t = re.sub(r'^\[[A-Z]题\][_\-：:\s]*', '', t)
    t = re.sub(r'^\([A-Z]题\)[_\-：:\s]*', '', t)
    t = re.sub(r'^[A-Z][\-_]\s*', '', t)
    t = re.sub(r'^题目[：:]\s*', '', t)
    t = t.strip().lstrip('——-_－—')
    fallback = t.strip()
    if not fallback:
        fallback = re.sub(r'^\d{4}(?:_\d{4}_[A-Z])?_', '', raw_title.strip()).strip()
    return fallback or raw_title.strip()

def rename_all_papers():
    print("\n====== 🏷️ 全局论文命名规范化 =====")
    print("目标格式: 年份_标题.md（剥离伪造题号前缀）")

    if not GRAPH_JSON.exists():
        print("❌ 找不到图谱文件")
        return

    try:
        graph = load_graph()
    except GraphCorruptError as e:
        print(f"❌ {e}")
        return

    file_to_json = {}

    for year in sorted(graph.keys()):
        year_dir = DB_DIR / year
        if not year_dir.exists():
            continue
        clusters = graph[year]
        for label, data in clusters.items():
            if not isinstance(data, dict) or "papers" not in data:
                continue
            papers = data["papers"]
            for idx, paper_title in enumerate(papers):
                clean_title = "".join(c for c in paper_title if c.isalnum())
                best_match = None
                best_score = 0
                for md in year_dir.glob("*.md"):
                    if "赛题" in md.name:
                        continue
                    clean_md = "".join(c for c in md.stem if c.isalnum())
                    if clean_title == clean_md:
                        best_match = md
                        break
                    if clean_title in clean_md:
                        if len(clean_title) > best_score:
                            best_score = len(clean_title)
                            best_match = md
                    elif clean_md in clean_title:
                        if len(clean_md) > best_score:
                            best_score = len(clean_md)
                            best_match = md

                if best_match and best_match not in file_to_json:
                    file_to_json[best_match] = (year, label, idx)

    total_renamed = 0

    for old_path, (year, label, idx) in file_to_json.items():
        old_title = graph[year][label]["papers"][idx]
        clean = clean_title_for_rename(old_title)
        new_title = f"{year}_{clean}"
        safe_title = sanitize_filename(new_title)
        new_path = old_path.parent / f"{safe_title}.md"

        if new_path.stem == old_path.stem:
            if old_path.stem != old_title:
                graph[year][label]["papers"][idx] = old_path.stem
            continue

        if new_path.exists():
            counter = 1
            while new_path.exists():
                new_path = old_path.parent / f"{safe_title}_v{counter}.md"
                counter += 1

        try:
            old_path.rename(new_path)
            graph[year][label]["papers"][idx] = new_path.stem
            total_renamed += 1
            print(f"  ✅ [{year}] {old_path.name} → {new_path.name}")
        except Exception as e:
            print(f"  ❌ [{year}] {old_path.name} 重命名失败: {e}")

    # 保存图谱
    save_graph(graph)
    print(f"\n✅ 重命名完成。备份已保存。")


def backup_graph():
    """备份 Yearly_Mapped_Graph.json 到 backups/ 目录"""
    import shutil
    BACKUP_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = BACKUP_DIR / f"Yearly_Mapped_Graph_{ts}.json"
    if not GRAPH_JSON.exists():
        print("⚠️ 未找到 Yearly_Mapped_Graph.json，跳过备份。")
        return ""
    shutil.copy2(GRAPH_JSON, backup_path)
    print(f"📦 图谱已备份至: {backup_path.name}")
    return str(backup_path)


# ==================== 主菜单 ====================
def main_menu():
    print("\n🚀 国赛数字资产中央控制台 v3.0 启动中...")
    if not check_environment():
        print("⚠️ 部分脚本缺失，请检查文件完整性。部分功能可能不可用。")

    while True:
        print("\n" + "="*50)
        print("   🧠 国赛数字资产 · 中央控制台")
        print("="*50)
        print(" [1] 📊 健康检查 (图谱 vs 物理文件)")
        print(" [2] 🏗️ 初次全量构建 (仅首次使用)")
        print(" [3] 🔗 定向增量映射 (针对某一年的 Unmapped 簇)")
        print(" [4] 🌐 启动可视化图谱编辑器（后台运行）")
        print(" [5] 🧹 清空 Inbox 文件夹")
        print(" [6] ⏹️  停止可视化编辑器")
        print(" [7] 📥 增量吸附单篇论文")
        print(" [8] ✂️ 模糊去重与图谱净化")
        print(" [9] 🧠 智能增量追加 (论文+赛题混合处理)")
        print(" [10] 🗑️ 执行垃圾回收 (同步物理删除被剔除的文件)")
        print(" [11] 🚁 自动打捞赛题 (从本地备份目录补齐缺失数据)")
        print(" [12] 🧩 构建/更新 RAG 向量索引 (增量更新)")
        print(" [13] 💬 启动国赛知识问答引擎 (RAG Chatbot)")
        print(" [14] 🏷️ 全局论文命名规范化 (年份_标题.md)")
        print(" [15] 🔄 一键同步+去重+核对")
        print(" [16] 🎓 数学建模全流程工作台 (Agent0协调)")
        print(" [0] 🚪 退出")
        print("-"*50)
        choice = input("👉 请输入选项数字: ").strip()

        if choice == '1':
            check_database_status()
        elif choice == '2':
            one_click_ingest()
        elif choice == '3':
            if not INCREMENTAL_MAPPER_SCRIPT:
                print("❌ 找不到增量映射脚本")
            else:
                run_interactive_script(INCREMENTAL_MAPPER_SCRIPT, "增量映射器")
        elif choice == '4':
            start_editor()
        elif choice == '5':
            confirm = input("⚠️ 确认清空 Inbox 文件夹中所有 doc/docx/pdf/md 文件？(y/n): ").strip().lower()
            if confirm == 'y':
                exts = {'.doc', '.docx', '.pdf', '.md'}
                count = 0
                for f in INBOX_DIR.iterdir():
                    if f.suffix.lower() in exts:
                        f.unlink()
                        count += 1
                print(f"🧹 已清空 {count} 个文件。")
        elif choice == '6':
            stop_editor()
        elif choice == '7':
            adsorb_paper_interactive()
        elif choice == '8':
            if not DEDUP_SCRIPT:
                print("❌ 找不到模糊去重脚本")
            else:
                snapshot("去重前")
                run_interactive_script(DEDUP_SCRIPT, "模糊去重与图谱净化")
        elif choice == '9':
            # 智能增量追加
            script_path = find_script("Smart_Batch_Appender.py")
            if script_path:
                run_script(script_path, "智能增量追加器")
            else:
                print("❌ 找不到 Smart_Batch_Appender.py")
        elif choice == '10':
            confirm = input("⚠️ 此操作将永久删除硬盘上未在 Web 编辑器中登记的文件，是否继续？(y/n): ").strip().lower()
            if confirm == 'y':
                snapshot("垃圾回收前")
                garbage_collection()
        elif choice == '11':
            auto_fetch_missing_problems()
        elif choice == '12':
            confirm = input("是否全量重建？(默认增量, 输入 y=全量): ").strip().lower()
            full = confirm == 'y'
            print(f"\n🔄 {'全量' if full else '增量'}构建 RAG 索引中...")
            try:
                from RAG_Indexer import build_index
                build_index(full_rebuild=full)
            except ImportError as e:
                print(f"❌ RAG 索引模块导入失败: {e}")
                print("   请确认 RAG_Indexer.py 文件存在且 chromadb 已安装 (pip install chromadb)")
        elif choice == '13':
            try:
                from RAG_Chatbot import interactive_chat, check_environment as rag_check
                if rag_check():
                    interactive_chat()
            except ImportError as e:
                print(f"❌ RAG 问答模块导入失败: {e}")
                print("   请确认 RAG_Chatbot.py 文件存在且 chromadb 已安装")
        elif choice == '14':
            confirm = input("⚠️ 将对全部论文进行重命名并同步更新图谱，是否继续？(y/n): ").strip().lower()
            if confirm == 'y':
                snapshot("重命名前")
                rename_all_papers()
        elif choice == '15':
            snapshot("全检前")
            backup_graph()
            print("🔄 启动全库去重...")
            run_script(DEDUP_SCRIPT, "语义去重")
            print("🔄 启动深度核对...")
            checker = find_script("deep_fact_checker.py")
            run_script(checker, "深度事实核对")
        elif choice == '16':
            try:
                from Modeling_Workbench import start_workbench
                start_workbench()
            except ImportError as e:
                print(f"[ERROR] 工作台模块导入失败: {e}")
                print("   请确认 ai_utils.py, agent2.py, agent3.py, agent4.py 存在")
        elif choice == '0':
            if EDITOR_PID_FILE.exists():
                print("🛑 正在关闭后台编辑器...")
                stop_editor()
            print("👋 中央控制台已关闭。")
            break
        else:
            print("❌ 无效选项，请重新输入。")

if __name__ == "__main__":
    main_menu()