"""
国赛数字资产中央控制台 — 统一配置
所有模块从此处导入路径常量，确保全局一致性。
"""
import os
from pathlib import Path

# 尝试读取 .env 文件
def _load_env():
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text("utf-8").split("\n"):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, val = line.partition("=")
                os.environ.setdefault(key.strip(), val.strip())

_load_env()

# 仓库根目录始终以本文件所在位置为准，避免换机或不同盘符时失效。
BASE_DIR = Path(__file__).resolve().parent

# 核心目录
INBOX_DIR = BASE_DIR / "Inbox"
DB_DIR = BASE_DIR / "Database"

# 知识图谱
GRAPH_JSON = BASE_DIR / "Yearly_Mapped_Graph.json"

# 中间产物
CLUSTER_JSON = BASE_DIR / "Yearly_Clusters.json"
CSV_INDEX = BASE_DIR / "Knowledge_Index.csv"

# 日志
LOG_FILE = BASE_DIR / "pipeline.log"

# 备份目录
BACKUP_DIR = BASE_DIR / "backups"

# Optional Codex control-plane audit output. The gateway remains disabled unless
# CODEX_PIPELINE_ENABLED is explicitly set.
RUNS_DIR = BASE_DIR / "runs"

# Ollama 本地服务。Windows 上 localhost 可能先尝试不可用的 IPv6/代理路径，
# 每次请求引入约 2 秒延迟；默认显式使用 IPv4，并允许换机时通过环境变量覆盖。
OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://127.0.0.1:11434").rstrip("/")
EMBED_API = f"{OLLAMA_BASE}/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
EMBED_CACHE_FILE = BASE_DIR / "embed_cache.json"

# API Keys（仅从环境变量读取，不设 fallback）
DASHSCOPE_KEY = os.environ.get("DASHSCOPE_KEY", "")
DEEPSEEK_KEY = os.environ.get("DEEPSEEK_KEY", "")
GEMINI_KEY = os.environ.get("GEMINI_KEY", "")

# Optional OpenAI-compatible endpoint (e.g. a self-hosted vLLM/Ollama server).
# Disabled unless LOCAL_OPENAI_BASE is set explicitly.
LOCAL_OPENAI_BASE = os.environ.get("LOCAL_OPENAI_BASE", "").rstrip("/")
LOCAL_OPENAI_KEY = os.environ.get("LOCAL_OPENAI_KEY", "")
PIPELINE_TEXT_MODEL = os.environ.get("PIPELINE_TEXT_MODEL", "DeepSeek-V4-Flash")
PIPELINE_VISION_MODEL = os.environ.get("PIPELINE_VISION_MODEL", "Qwen3-VL-235B")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_REASONER_MODEL = os.environ.get("GEMINI_REASONER_MODEL", GEMINI_MODEL)
GEMINI_CODER_MODEL = os.environ.get("GEMINI_CODER_MODEL", GEMINI_MODEL)

# MATLAB 2026a
MATLAB_EXE = Path(os.environ.get("MATLAB_EXE", "matlab"))
