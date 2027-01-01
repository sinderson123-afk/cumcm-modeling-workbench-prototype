"""
统一日志模块。所有脚本从此导入 log()。
"""
from datetime import datetime
from pathlib import Path

from config import LOG_FILE

LOG_FILE = Path(LOG_FILE)

def log(msg, level="INFO", script=None):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    src = f"[{script}]" if script else ""
    line = f"[{ts}] {src} {level}: {msg}"
    print(line)
    try:
        LOG_FILE.parent.mkdir(exist_ok=True)
        with open(LOG_FILE, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except Exception:
        pass  # 日志写入失败不影响主流程


def log_op(action, detail=""):
    """记录数据库操作（增删改）"""
    log(f"{action} | {detail}", level="OP")


def log_error(msg):
    log(msg, level="ERROR")


def log_warn(msg):
    log(msg, level="WARN")
