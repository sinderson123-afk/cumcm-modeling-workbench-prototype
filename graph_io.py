"""
Yearly_Mapped_Graph.json 的原子读写与自动备份。

规范图谱是全库唯一的映射真相源，任何模块都应通过本模块读写它：

- save_graph(): 写入前先把旧版本快照到 backups/graph_snapshots/，再经临时文件 +
  os.replace 原子落盘。避免直接 write_text 在写入途中被打断而损坏唯一图谱文件。
- load_graph(): 读取图谱；文件不存在返回 {}；文件损坏则先备份损坏副本再抛
  GraphCorruptError，防止调用方用空图谱把磁盘上仍可修复的内容覆盖掉。
"""
import json
import os
import time
import shutil
from pathlib import Path

from config import GRAPH_JSON, BACKUP_DIR


class GraphCorruptError(Exception):
    """图谱文件存在但无法解析为 JSON。"""


def load_graph():
    """加载图谱。不存在→{}；损坏→备份后抛 GraphCorruptError。"""
    p = Path(GRAPH_JSON)
    if not p.exists():
        return {}
    try:
        return json.loads(p.read_text("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        bad = p.with_name(f"{p.stem}.corrupt.{time.strftime('%Y%m%d_%H%M%S')}{p.suffix}")
        try:
            shutil.copy2(p, bad)
        except Exception:
            pass
        raise GraphCorruptError(f"图谱损坏，已备份到 {bad.name}: {e}") from e


def save_graph(g, backup=True):
    """原子写入图谱；写入前把旧版本快照到 backups/graph_snapshots/。"""
    p = Path(GRAPH_JSON)
    if backup and p.exists():
        snap_dir = Path(BACKUP_DIR) / "graph_snapshots"
        try:
            snap_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, snap_dir / f"{p.stem}_{time.strftime('%Y%m%d_%H%M%S')}{p.suffix}")
        except Exception:
            pass  # 备份失败不应阻断本次保存
    tmp = p.with_name(f"{p.name}.tmp")
    tmp.write_text(json.dumps(g, ensure_ascii=False, indent=4), "utf-8")
    os.replace(tmp, p)  # 同盘原子替换
