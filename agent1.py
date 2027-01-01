"""
agent1.py — Agent1 Watchdog (National Competition Digital Asset Auto-Repair Daemon)
=========================================
职责: 常驻后台, 周期性自检数据库/索引/图谱健康状态,
      对常见问题执行保守的自动修复, 结构化日志归档。

使用方式:
  py agent1.py                    # Persistent daemon (background)
  py agent1.py --once             # One-shot check + repair
  py agent1.py --foreground       # Foreground daemon (Ctrl+C to stop)

主 agent 交互:
  · Reads VectorDB/agent1_cmd.txt (one command per line, read-and-destroy)
  · Writes VectorDB/Agent1_Status.json (current state snapshot)
  · Writes VectorDB/Agent1_Log.txt (structured event log, JSON lines)

自修边界 (保守策略):
  · [OK] 清理 Manifest 中已删文件的条目
  · [OK] 清理 ChromaDB 中孤立的 Chunk (文件已从 Manifest 消失)
  · [OK] 重试嵌入失败的 Chunk (从日志中识别)
  · [SKIP] 不自动修改 Yearly_Mapped_Graph.json
  · [SKIP] 不自动重启 Ollama
  · [SKIP] 不自动触发全量索引重建
"""

import sys
import os
import re
import json
import time
import urllib.request
import urllib.error
from pathlib import Path
from datetime import datetime

# ═══════════════════════════════════════
# 路径 & 配置
# ═══════════════════════════════════════
sys.path.insert(0, str(Path(__file__).parent))

from config import BASE_DIR, DB_DIR, EMBED_API, EMBED_MODEL, DEEPSEEK_KEY
from RAG_Indexer import (
    VECTORDB_DIR, MANIFEST_FILE, COLLECTION_NAME,
    load_manifest, save_manifest,
    get_file_fingerprint, compute_diff,
    get_embedding, get_chroma_collection, delete_file_chunks,
    chunk_document, _source_metadata, _is_nonpaper_path,
    scan_supported_markdown, resolve_manifest_path,
    ManifestPathCollisionError,
)

WATCHDOG_LOG = VECTORDB_DIR / "Agent1_Log.txt"
WATCHDOG_STATUS = VECTORDB_DIR / "Agent1_Status.json"
WATCHDOG_CMD = VECTORDB_DIR / "agent1_cmd.txt"
from graph_io import load_graph  # 损坏图谱会抛异常，由 _cmd_check_graph 既有的 except 捕获
GRAPH_JSON = BASE_DIR / "Yearly_Mapped_Graph.json"

HEARTBEAT_INTERVAL = 300   # 5 分钟心跳
DEEP_CHECK_INTERVAL = 1800 # 30 分钟深度巡检
IDLE_SLEEP = 60            # 空闲轮询间隔 (秒)

RETRY_MAX_ROUNDS = 2       # 嵌入失败重试轮数上限

# ── AI Tools ──
DIGEST_INTERVAL = 6        # Health digest every N deep checks (6 × 30min = 3h)

from ai_utils import call_deepseek_sync, ds_rate_remaining


# ═══════════════════════════════════════
# 日志 & 状态持久化
# ═══════════════════════════════════════

def ts() -> str:
    """ISO 时间戳"""
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def log_event(level: str, event: str, detail: str = ""):
    """
    写入结构化事件到 Watchdog_Log.txt。
    格式: 每行一条 JSON。
    """
    entry = {"ts": ts(), "level": level, "event": event, "detail": detail}
    line = json.dumps(entry, ensure_ascii=False)
    try:
        with open(WATCHDOG_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass  # 日志写入失败不影响守护

    # 前台运行时也打印到终端
    prefix = {"INFO": "  *", "WARN": "  [!]", "ERROR": "  [X]", "REPAIR": "  [R]", "HEARTBEAT": "  ."}.get(level, "  -")
    print(f"{prefix} [{ts()}] [{event}] {detail}")


def read_status() -> dict:
    """读取守护状态快照"""
    if WATCHDOG_STATUS.exists():
        try:
            return json.loads(WATCHDOG_STATUS.read_text("utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "started_at": ts(),
        "last_heartbeat": None,
        "last_deep_check": None,
        "deep_check_round": 0,
        "chroma_chunks": 0,
        "manifest_files": 0,
        "acknowledged_new_files": [],
        "ollama_status": "unknown",
        "ollama_down_since": None,
        "deepseek_calls": 0,
        "pending_issues": [],
        "last_repair": None,
        "repair_count": 0,
    }


def write_status(data: dict):
    """写入守护状态快照"""
    VECTORDB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = WATCHDOG_STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    try:
        tmp.replace(WATCHDOG_STATUS)
    except OSError:
        pass


def read_commands() -> list[str]:
    """读取主 agent 发送的指令, 读后即焚"""
    if not WATCHDOG_CMD.exists():
        return []
    try:
        lines = [l.strip() for l in WATCHDOG_CMD.read_text("utf-8").split("\n") if l.strip() and not l.startswith("#")]
        WATCHDOG_CMD.write_text("", "utf-8")  # 清空
        return lines
    except OSError:
        return []


# ═══════════════════════════════════════
# 巡检: 轻量
# ═══════════════════════════════════════

def check_ollama() -> str:
    """
    检测 Ollama 存活及模型状态。
    返回: "up" | "down" | "no_model"
    """
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            if any(EMBED_MODEL in m for m in models):
                return "up"
            else:
                return "no_model"
    except Exception:
        return "down"


def check_chromadb() -> dict:
    """
    检测 ChromaDB 是否可访问并返回当前条目数。
    返回: {"ok": bool, "count": int, "error": str}
    """
    try:
        collection = get_chroma_collection()
        count = collection.count()
        return {"ok": True, "count": count, "error": ""}
    except Exception as e:
        return {"ok": False, "count": 0, "error": str(e)}


# ═══════════════════════════════════════
# 巡检: 深度
# ═══════════════════════════════════════

def scan_manifest_vs_disk() -> dict:
    """
    扫描 Manifest 与磁盘之间的差异。
    返回: {"new": [rel_paths], "deleted": [rel_paths], "ok_count": int}
    """
    manifest = load_manifest()

    # 收集磁盘上所有受支持语料，key 与 RAG 索引器完全同源。
    current = []
    try:
        candidates = scan_supported_markdown(db_root=DB_DIR)
    except (ManifestPathCollisionError, ValueError, OSError) as exc:
        log_event("ERROR", "corpus_scan_failed", str(exc))
        return {
            "new": [], "deleted": [], "ok_count": 0,
            "scan_error": str(exc),
        }

    for md_file, rel in candidates:
        if _is_nonpaper_path(md_file, DB_DIR):
            continue
        if "赛题" in md_file.name:
            continue
        # 内容级过滤: 跳过纯赛题文件
        try:
            head = md_file.read_text("utf-8")[:500]
            if re.search(r'(?:全国大学生)?数学建模(?:竞赛|联赛)试题|请先阅读.*论文格式规范|CUMCM\d{4}', head):
                if not re.search(r'摘\s*要|关键词|参考文献', head[:800]):
                    continue
        except Exception:
            pass

        current.append((md_file, rel))

    new_or_modified, deleted = compute_diff(manifest, current)
    ok_count = len(manifest) - len(deleted)

    return {
        "new": [rel for _, rel in new_or_modified],
        "deleted": deleted,
        "ok_count": ok_count,
    }


def scan_orphan_chunks(collection, manifest: dict) -> int:
    """
    扫描 ChromaDB 中不属于 Manifest 任何文件的孤立 Chunk。
    注意: ChromaDB 可能很大, 通过采样检查而非全量扫描。

    策略: 遍历 Manifest 中的文件, 检查它们的 Chunk 是否存在。
    反向 (ChromaDB 有但 Manifest 无) 的检测成本太高, 改为:
    每次深度巡检只检查 50 条随机 Chunk, 发现有 Manifest 之外的条目才触发全量清理。

    返回: 发现的疑似孤 chunk 数量 (0 = 已对齐或未深入检查)
    """
    manifest_files = set(manifest.keys())

    try:
        # 抽样 100 条
        sample = collection.get(limit=500, include=["metadatas"])
        ids = sample.get("ids", [])
        metas = sample.get("metadatas", [])

        orphans = 0
        for i, chunk_id in enumerate(ids):
            # chunk_id 格式: "year/filename/chunk_N"
            parts = chunk_id.rsplit("/chunk_", 1)
            file_rel = parts[0] if len(parts) == 2 else ""
            if file_rel and file_rel not in manifest_files:
                orphans += 1

        if orphans > 0:
            log_event("WARN", "orphan_chunks", f"sampled={len(ids)} orphans={orphans}")
        return orphans
    except Exception as e:
        log_event("WARN", "chunk_scan_error", str(e))
        return 0


# ═══════════════════════════════════════
# 修复: 保守自动修复
# ═══════════════════════════════════════

def repair_manifest_deletions(deleted_files: list[str]) -> int:
    """
    清理 Manifest 中已删除的文件, 并同步清理 ChromaDB。
    保守策略: 只清理 ChromaDB 中已确认从磁盘删除的文件对应的 Chunk。

    返回: 清理的文件数
    """
    if not deleted_files:
        return 0

    manifest = load_manifest()
    collection = get_chroma_collection()
    cleaned = 0

    for rel in deleted_files:
        try:
            _competition, year, filename = _source_metadata(rel)
            fp = resolve_manifest_path(rel, DB_DIR)
        except ValueError as exc:
            log_event("ERROR", "skip_delete", f"{rel}: {exc}")
            continue

        # 双重确认: 文件确实不在磁盘
        if fp.exists():
            log_event("WARN", "skip_delete", f"{rel} still on disk, skipping cleanup")
            continue

        n = delete_file_chunks(collection, year, filename, source_path=rel)
        if n is None:
            log_event(
                "ERROR", "manifest_clean_failed",
                f"{rel}: ChromaDB cleanup failed; manifest retained",
            )
            continue
        manifest.pop(rel, None)
        cleaned += 1
        log_event("REPAIR", "manifest_clean", f"{rel}: {n} chunks purged")

    if cleaned:
        save_manifest(manifest)

    return cleaned


def repair_failed_embeddings(collection) -> int:
    """
    用 Manifest.chunk_count 对账每篇文件，补入缺失 Chunk 并删除多余 Chunk。
    旧 Manifest 会分批重新切分核验并安全回填 chunk_count，无需全量重建。

    返回: 修复的 Chunk 数量
    """
    manifest = load_manifest()
    repaired = 0
    manifest_changed = False

    def has_chunk_count(entry) -> bool:
        value = entry.get("chunk_count") if isinstance(entry, dict) else None
        return isinstance(value, int) and not isinstance(value, bool) and value >= 0

    # Backfill legacy entries first.  This gradually upgrades an existing
    # manifest without requiring a destructive full index rebuild.
    candidates = sorted(
        manifest.items(), key=lambda item: (has_chunk_count(item[1]), item[0])
    )[:200]
    for rel, manifest_entry in candidates:  # 每轮最多检查 200 篇
        competition, year, filename = _source_metadata(rel)

        try:
            results = collection.get(
                where={"source_path": rel},
                include=["metadatas"]
            )
        except Exception:
            results = {"ids": []}

        actual_ids = {
            str(chunk_id) for chunk_id in (results.get("ids", []) or [])
            if str(chunk_id).startswith(f"{rel}/chunk_")
        }
        # 旧索引可能没有 source_path 元数据，保留 year+filename 回退。
        if not actual_ids:
            try:
                legacy_results = collection.get(
                    where={"$and": [{"year": year}, {"filename": filename}]},
                    include=["metadatas"]
                )
                actual_ids = {
                    str(chunk_id) for chunk_id in (legacy_results.get("ids", []) or [])
                    if str(chunk_id).startswith(f"{rel}/chunk_")
                }
            except Exception:
                pass

        stored_count = manifest_entry.get("chunk_count") if isinstance(manifest_entry, dict) else None
        has_stored_count = has_chunk_count(manifest_entry)
        committed_ids = (
            {f"{rel}/chunk_{index}" for index in range(stored_count)}
            if has_stored_count else None
        )
        needs_repair = committed_ids is None or actual_ids != committed_ids
        try:
            fp = resolve_manifest_path(rel, DB_DIR)
        except ValueError:
            continue
        if needs_repair and fp.exists():
            try:
                content = fp.read_text("utf-8")
            except Exception:
                continue

            chunks = chunk_document(content, filename, year)
            if not chunks:
                continue

            for chunk in chunks:
                chunk["meta"].update({
                    "competition": competition,
                    "source_path": rel,
                    "language": "en" if competition == "MCMICM" else "zh",
                })
            expected_chunks = {
                f"{rel}/chunk_{chunk['meta']['chunk_index']}": chunk
                for chunk in chunks
            }
            expected_ids = set(expected_chunks)
            missing_ids = expected_ids - actual_ids
            stale_ids = actual_ids - expected_ids

            log_event(
                "REPAIR", "reindex",
                f"{rel}: expected={len(expected_ids)} actual={len(actual_ids)} "
                f"missing={len(missing_ids)} stale={len(stale_ids)}"
            )

            if stale_ids:
                try:
                    collection.delete(ids=sorted(stale_ids))
                    repaired += len(stale_ids)
                    actual_ids -= stale_ids
                except Exception:
                    pass

            for chunk_id in sorted(missing_ids):
                chunk = expected_chunks[chunk_id]
                vec = get_embedding(chunk["text"])
                if not vec:
                    continue
                try:
                    collection.upsert(
                        ids=[chunk_id],
                        documents=[chunk["text"]],
                        metadatas=[chunk["meta"]],
                        embeddings=[vec]
                    )
                    repaired += 1
                    actual_ids.add(chunk_id)
                except Exception:
                    pass

            if actual_ids == expected_ids:
                if not isinstance(manifest_entry, dict):
                    manifest_entry = {}
                    manifest[rel] = manifest_entry
                if manifest_entry.get("chunk_count") != len(expected_ids):
                    manifest_entry["chunk_count"] = len(expected_ids)
                    manifest_changed = True

    if manifest_changed:
        save_manifest(manifest)

    return repaired


# ═══════════════════════════════════════
# 指令处理
# ═══════════════════════════════════════

def handle_commands(commands: list[str], status: dict):
    """处理主 agent 发来的指令"""
    for cmd in commands:
        cmd = cmd.strip()
        if cmd == "check_graph":
            _cmd_check_graph()
        elif cmd == "rebuild_index":
            log_event("INFO", "cmd_received", "rebuild_index — triggered by main agent")
            from RAG_Indexer import build_index
            build_index(full_rebuild=False)
            status["last_repair"] = ts()
            status["repair_count"] = status.get("repair_count", 0) + 1
        elif cmd == "full_health_report":
            run_deep_check(status, force_report=True)
        elif cmd == "status":
            log_event("INFO", "status", json.dumps(status, ensure_ascii=False))


def _cmd_check_graph():
    """指令: 检查图谱与磁盘文件对齐 (不自动修复)"""
    if not GRAPH_JSON.exists():
        log_event("WARN", "graph_check", "no graph file")
        return

    try:
        g = load_graph()
        total_papers = 0
        missing = 0
        for year in g:
            year_dir = DB_DIR / year
            for label, data in g[year].items():
                if not isinstance(data, dict) or "papers" not in data:
                    continue
                for paper_title in data["papers"]:
                    total_papers += 1
                    clean_title = "".join(c for c in paper_title if c.isalnum())
                    found = False
                    if year_dir.exists():
                        for md in year_dir.glob("*.md"):
                            clean_md = "".join(c for c in md.stem if c.isalnum())
                            if clean_title in clean_md or clean_md in clean_title:
                                found = True
                                break
                    if not found:
                        missing += 1
        log_event("INFO", "graph_check", f"papers={total_papers} missing={missing}")
    except Exception as e:
        log_event("ERROR", "graph_check", str(e))


# ═══════════════════════════════════════
# DeepSeek 智能诊断层 (Agent1 AI Capability)
# ═══════════════════════════════════════



# ── 智能诊断工具 ──

def ask_deepseek_for_diagnosis(issue_type: str, context: str) -> str | None:
    """
    请求 DeepSeek 对系统异常进行根因分析和修复建议。

    参数:
      issue_type: 问题类型标签 (如 "ollama_prolonged_down", "embedding_persistent_failure")
      context: 上下文信息 (时间、错误日志摘要等)

    返回: 诊断报告文本, 失败返回 None
    """
    prompt = f"""You are a diagnostic assistant for a RAG (Retrieval-Augmented Generation) knowledge base system.

The system has detected the following issue:

ISSUE TYPE: {issue_type}

CONTEXT:
{context}

Please provide:
1. Root cause analysis (1-2 sentences)
2. Recommended repair actions (bulleted list, 3-5 items max)
3. Severity: LOW / MEDIUM / HIGH

Keep the response concise, under 200 words. Use plain English, no markdown formatting."""
    result = call_deepseek_sync(prompt, max_tokens=300)
    if result:
        log_event("REPAIR", "ds_diagnosis", f"[{issue_type}] {result[:120]}")
    return result


def generate_health_digest(recent_events: list[dict], status: dict) -> str | None:
    """
    基于最近日志片段和状态快照, 生成人类可读的系统健康摘要。

    参数:
      recent_events: 最近日志事件列表 (dict 格式)
      status: 当前状态快照

    返回: 健康摘要文本, 失败返回 None
    """
    if not recent_events:
        recent_events = []

    events_summary = "\n".join(
        f"[{e.get('ts','?')}] [{e.get('level','?')}] {e.get('event','?')}: {e.get('detail','')[:80]}"
        for e in recent_events[-20:]
    )

    prompt = f"""You are a system health auditor for a RAG knowledge base. Below are the latest status snapshot and recent event log entries.

STATUS:
- ChromaDB chunks: {status.get('chroma_chunks', '?')}
- Ollama: {status.get('ollama_status', '?')}
- Pending issues: {json.dumps(status.get('pending_issues', []), ensure_ascii=False)}

RECENT EVENTS (last 20):
{events_summary if events_summary else '(no events)'}

Please write a brief health digest (3-5 sentences) covering:
1. Overall system status (healthy / degraded / critical)
2. Any anomalies or trends worth attention
3. Recommended next action (if any)

Keep the response under 150 words. Use plain English."""
    result = call_deepseek_sync(prompt, max_tokens=250)
    if result:
        log_event("INFO", "health_digest", result[:120])
    return result


def classify_new_files(file_paths: list[str]) -> dict | None:
    """
    请求 DeepSeek 分析新论文的文件名和摘要, 推断归属年份/题号/主题。

    参数:
      file_paths: 相对路径列表 (如 ["2025/2025_xxx.md", ...])

    返回: {"files": [{"rel": str, "year": str, "label": str, "topic": str}, ...]}
      失败返回 None
    """
    if not file_paths:
        return None

    # 读每篇论文的前 500 字作为上下文
    file_samples = []
    for rel in file_paths[:8]:  # 单次最多分析 8 篇
        try:
            fp = resolve_manifest_path(rel, DB_DIR)
        except ValueError:
            continue
        if fp.exists():
            try:
                head = fp.read_text("utf-8")[:500].replace("\n", " ")
            except Exception:
                head = "(unreadable)"
            file_samples.append(f"{rel}: {head}")

    prompt = f"""You are analyzing new academic papers added to a database of CUMCM (Chinese Undergraduate Mathematical Contest in Modeling) papers. Each paper filename starts with its competition year.

Below are {len(file_samples)} newly discovered files. For each, infer:
- year: the 4-digit year from the filename
- label: likely problem label (A/B/C/D/E) from file content, or "unknown"
- topic: one-line topic description

Files:
{chr(10).join(file_samples)}

Respond in JSON format:
{{"files": [{{"rel": "...", "year": "...", "label": "...", "topic": "..."}}] }}
Do NOT include any other text. Output valid JSON only."""
    result = call_deepseek_sync(prompt, max_tokens=800)
    if not result:
        return None

    try:
        # 清理可能的 Markdown 代码块包装
        cleaned = re.sub(r'```\w*\n?|```', '', result).strip()
        m = re.search(r'\{[\s\S]*\}', cleaned)
        if m:
            cleaned = m.group()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        log_event("WARN", "ds_bad_json", f"classify_new_files: {result[:100]}")
        return None


# ═══════════════════════════════════════
# 巡检调度
# ═══════════════════════════════════════

def run_heartbeat(status: dict):
    """轻量心跳: Ollama + ChromaDB + 打印存活 + DeepSeek 智能诊断"""
    ollama = check_ollama()
    chroma = check_chromadb()

    status["ollama_status"] = ollama
    status["chroma_chunks"] = chroma["count"]
    status["last_heartbeat"] = ts()

    if ollama != "up":
        log_event("WARN", "ollama_status", ollama)
        # 追踪 Ollama 宕机时长
        down_since = status.get("ollama_down_since")
        if down_since is None:
            status["ollama_down_since"] = ts()
            down_since = ts()
        # 超过 30 分钟 → DeepSeek 诊断
        try:
            down_secs = (datetime.now() - datetime.strptime(down_since, "%Y-%m-%dT%H:%M:%S")).total_seconds()
        except Exception:
            down_secs = 0
        if down_secs > 1800:
            context = f"Ollama has been down since {down_since} (over 30 min). Last status: {ollama}."
            ask_deepseek_for_diagnosis("ollama_prolonged_down", context)
    else:
        # Ollama 恢复后清除宕机标记
        if "ollama_down_since" in status:
            del status["ollama_down_since"]

    if not chroma["ok"]:
        log_event("ERROR", "chromadb_status", chroma["error"])

    # 读取指令
    commands = read_commands()
    if commands:
        handle_commands(commands, status)

    # 心跳打印
    remaining = ds_rate_remaining()
    status["ds_remaining"] = remaining
    status_line = f"chroma={chroma['count']} ollama={ollama} ds_remain={remaining}"
    log_event("HEARTBEAT", "ok", status_line)

    write_status(status)


def run_deep_check(status: dict, force_report: bool = False):
    """
    深度巡检: Manifest 对账 + 孤立 Chunk 扫描 + 自动修复 + DeepSeek 智能诊断。

    参数:
      force_report: True → 输出完整报告 (即使无异常)
    """
    log_event("INFO", "deep_check", "start")
    status["last_deep_check"] = ts()
    issues = []
    deep_check_round = status.get("deep_check_round", 0) + 1
    status["deep_check_round"] = deep_check_round

    # 1. Manifest vs 磁盘
    diff = scan_manifest_vs_disk()
    if diff.get("scan_error"):
        # 目录边界或 canonical key 冲突时停止本轮所有自动修复，
        # 防止在不完整视图上删除 manifest 或 Chroma 数据。
        issues.append({"type": "corpus_scan_error", "detail": diff["scan_error"]})
        status["manifest_files"] = len(load_manifest())
        status["pending_issues"] = issues
        write_status(status)
        log_event("ERROR", "deep_check_aborted", diff["scan_error"])
        return

    # 过滤已确认的新文件 (避免每轮重复报告)
    acknowledged = set(status.get("acknowledged_new_files", []))
    truly_new = [f for f in diff["new"] if f not in acknowledged]

    # Acknowledgement suppresses repeated classification/log noise, not the
    # unresolved health condition.  Files absent from the manifest remain
    # visible until a complete index commit succeeds.
    if diff["new"]:
        issues.append({
            "type": "unindexed_files", "count": len(diff["new"]),
            "files": list(diff["new"][:20]),
        })

    if truly_new:
        log_event("WARN", "new_files", f"{len(truly_new)} files not in manifest")
        for f in truly_new[:5]:
            log_event("INFO", "new_file_detail", f)
        if len(truly_new) > 5:
            log_event("INFO", "new_file_detail", f"... and {len(truly_new) - 5} more")
        # [DeepSeek] 智能分类新论文 (仅对新发现的文件)
        classification = classify_new_files(truly_new)
        if classification and "files" in classification:
            for finfo in classification["files"]:
                rel = finfo.get("rel", "")
                year = finfo.get("year", "?")
                label = finfo.get("label", "?")
                topic = finfo.get("topic", "?")
                log_event("INFO", "file_classified", f"{rel} -> [{year}/{label}] {topic}")
            issues.append({"type": "files_classified", "count": len(classification["files"])})

        # 标记为已确认: 下次不再重复报告
        for f in truly_new:
            acknowledged.add(f)
        status["acknowledged_new_files"] = sorted(acknowledged)
    elif diff["new"] and not truly_new:
        # 之前已报告过, 静默跳过
        log_event("INFO", "new_files_stale", f"{len(diff['new'])} previously acknowledged, skipped")

    if diff["deleted"]:
        log_event("WARN", "deleted_files", f"{len(diff['deleted'])} files gone from disk")
        cleaned = repair_manifest_deletions(diff["deleted"])
        if cleaned:
            issues.append({"type": "cleaned_manifest", "count": cleaned})
    elif force_report:
        log_event("INFO", "manifest_ok", f"{diff['ok_count']} files aligned")

    # 2. ChromaDB 抽样扫描 + 嵌入修复
    embed_failure_count = 0
    repaired = 0  # 必须先绑定：ChromaDB 异常时 except 分支会引用它
    try:
        collection = get_chroma_collection()
        orphans = scan_orphan_chunks(collection, load_manifest())
        if orphans > 0:
            issues.append({"type": "orphan_chunks", "count": orphans})

        repaired = repair_failed_embeddings(collection)
        if repaired:
            issues.append({"type": "repaired_embeddings", "count": repaired})
            log_event("REPAIR", "retry_done", f"{repaired} chunks repaired")
    except Exception as e:
        log_event("ERROR", "chromadb_unreachable", str(e))
        issues.append({"type": "chromadb_error", "detail": str(e)})
        embed_failure_count = 5  # 触发诊断阈值

    # [DeepSeek] 嵌入持续失败诊断
    if embed_failure_count >= 5 or repaired > 50:
        context = f"ChromaDB chunks repaired this round: {repaired if repaired else 0}. ChromaDB errors: {embed_failure_count}. Total chunks in DB: {status.get('chroma_chunks', '?')}."
        ask_deepseek_for_diagnosis("embedding_persistent_failure", context)

    # [DeepSeek] 周期性健康摘要 (每 DIGEST_INTERVAL 轮)
    if deep_check_round % DIGEST_INTERVAL == 0:
        try:
            recent_logs = _read_recent_logs(30)
            digest = generate_health_digest(recent_logs, status)
            if digest:
                issues.append({"type": "health_digest", "summary": digest[:120]})
        except Exception:
            pass

    # 更新状态
    status["manifest_files"] = len(load_manifest())
    status["pending_issues"] = issues
    if issues:
        status["last_repair"] = ts()
        status["repair_count"] = status.get("repair_count", 0) + 1

    write_status(status)
    log_event("INFO", "deep_check", f"done: {len(issues)} issues found")


def _read_recent_logs(n: int) -> list[dict]:
    """读取最近 n 条日志事件"""
    if not WATCHDOG_LOG.exists():
        return []
    try:
        lines = WATCHDOG_LOG.read_text("utf-8").strip().split("\n")[-n:]
        return [json.loads(l) for l in lines if l.strip()]
    except Exception:
        return []


# ═══════════════════════════════════════
# 主循环
# ═══════════════════════════════════════

def run_forever(foreground: bool = False):
    """
    常驻守护主循环。

    参数:
      foreground: True → 终端前台运行 (Ctrl+C 退出)
    """
    VECTORDB_DIR.mkdir(parents=True, exist_ok=True)

    status = read_status()
    status["started_at"] = ts()
    write_status(status)

    log_event("INFO", "startup", f"agent1.py pid={os.getpid()} interval={DEEP_CHECK_INTERVAL}s foreground={foreground}")

    last_heartbeat = 0.0
    last_deep = time.time()  # 首次启动立即深度巡检

    # 启动时运行一次深度巡检, 评估初始状态
    try:
        run_deep_check(status, force_report=True)
    except Exception as e:
        log_event("ERROR", "deep_check_crash", str(e))

    print("\n[Watchdog] 守护进程已就绪。按 Ctrl+C 退出。\n")

    try:
        while True:
            now = time.time()

            if now - last_heartbeat >= HEARTBEAT_INTERVAL:
                run_heartbeat(status)
                last_heartbeat = now

            if now - last_deep >= DEEP_CHECK_INTERVAL:
                try:
                    run_deep_check(status)
                except Exception as e:
                    log_event("ERROR", "deep_check_crash", str(e))
                last_deep = now

            # 空闲期: 检查命令文件 + 微任务
            commands = read_commands()
            if commands:
                handle_commands(commands, status)

            time.sleep(IDLE_SLEEP)

    except KeyboardInterrupt:
        log_event("INFO", "shutdown", "received SIGINT")
        write_status(status)
        print("\n[Watchdog] 守护进程已退出。")


def run_once():
    """单次巡检 + 修复, 完成后退出"""
    status = read_status()
    run_deep_check(status, force_report=True)
    print("\n[Watchdog] 单次巡检完成。")


# ═══════════════════════════════════════
# CLI
# ═══════════════════════════════════════

if __name__ == "__main__":
    foreground = "--foreground" in sys.argv
    once = "--once" in sys.argv

    if once:
        run_once()
    else:
        run_forever(foreground=foreground)
