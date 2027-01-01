"""
恢复点管理：操作前创建快照，支持一键回滚。
"""
import json, shutil, hashlib
from pathlib import Path
from datetime import datetime

from config import BASE_DIR

SNAPSHOT_DIR = BASE_DIR / "backups" / "snapshots"
GRAPH_JSON = BASE_DIR / "Yearly_Mapped_Graph.json"
DB_DIR = BASE_DIR / "Database"


def create_snapshot(tag=""):
    """创建完整恢复点。返回 snapshot_id。"""
    snap_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    snap_path = SNAPSHOT_DIR / snap_id
    snap_path.mkdir(parents=True, exist_ok=True)

    # 1. Save JSON graph
    if GRAPH_JSON.exists():
        shutil.copy2(GRAPH_JSON, snap_path / "Yearly_Mapped_Graph.json")

    # 2. Save file inventory: {relative_path: {"size": N, "md5": "..."}}
    inventory = {}
    for f in sorted(DB_DIR.rglob("*.md")):
        rel = str(f.relative_to(DB_DIR)).replace("\\", "/")
        inventory[rel] = {
            "size": f.stat().st_size,
            "md5": hashlib.md5(f.read_bytes()).hexdigest()
        }
    (snap_path / "file_inventory.json").write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2), "utf-8"
    )

    # 3. Metadata
    meta = {"tag": tag, "timestamp": snap_id, "files": len(inventory)}
    (snap_path / "meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), "utf-8"
    )

    print(f"📸 Snapshot created: {snap_id}  ({len(inventory)} files){' ['+tag+']' if tag else ''}")
    return snap_id


def list_snapshots():
    """列出所有恢复点"""
    if not SNAPSHOT_DIR.exists():
        return []
    snaps = []
    for d in sorted(SNAPSHOT_DIR.iterdir(), reverse=True):
        meta_file = d / "meta.json"
        if meta_file.exists():
            meta = json.loads(meta_file.read_text("utf-8"))
            snaps.append((d.name, meta.get("tag", ""), meta.get("files", 0)))
    return snaps


def rollback(snapshot_id):
    """回滚到指定快照"""
    snap_path = SNAPSHOT_DIR / snapshot_id
    if not snap_path.exists():
        print(f"❌ Snapshot not found: {snapshot_id}")
        return False

    # 1. Restore JSON
    src_json = snap_path / "Yearly_Mapped_Graph.json"
    if src_json.exists():
        # Backup current before overwriting
        backup_current = SNAPSHOT_DIR / f"pre_rollback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        if GRAPH_JSON.exists():
            shutil.copy2(GRAPH_JSON, backup_current)
        shutil.copy2(src_json, GRAPH_JSON)

    # 2. Restore file inventory
    inv_file = snap_path / "file_inventory.json"
    if inv_file.exists():
        inv = json.loads(inv_file.read_text("utf-8"))
        current = {}
        for f in DB_DIR.rglob("*.md"):
            rel = str(f.relative_to(DB_DIR)).replace("\\", "/")
            current[rel] = True

        # Delete files not in snapshot
        deleted = 0
        for rel in current:
            if rel not in inv:
                fp = DB_DIR / rel
                if fp.exists():
                    fp.unlink()
                    deleted += 1

        print(f"✅ Rolled back to: {snapshot_id}  (deleted {deleted} extra files)")
    return True


def cleanup_old_snapshots(keep=10):
    """保留最近N个快照，删除旧的"""
    snaps = sorted(SNAPSHOT_DIR.iterdir()) if SNAPSHOT_DIR.exists() else []
    for old in snaps[:-keep]:
        shutil.rmtree(old)
    if len(snaps) > keep:
        print(f"🧹 Cleaned {len(snaps) - keep} old snapshots")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage:")
        print("  py checkpoint.py save [tag]")
        print("  py checkpoint.py list")
        print("  py checkpoint.py rollback <snapshot_id>")
        print("  py checkpoint.py cleanup [keep=N]")
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd == "save":
        tag = sys.argv[2] if len(sys.argv) > 2 else ""
        create_snapshot(tag)
    elif cmd == "list":
        for sid, tag, n in list_snapshots():
            print(f"  {sid}  [{tag}]  {n} files")
    elif cmd == "rollback":
        if len(sys.argv) < 3:
            print("Need snapshot_id")
        else:
            confirm = input(f"⚠️ Rollback to {sys.argv[2]}? This will modify files. (y/n): ")
            if confirm.lower() == 'y':
                rollback(sys.argv[2])
    elif cmd == "cleanup":
        keep = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        cleanup_old_snapshots(keep)
