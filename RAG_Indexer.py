"""
向量索引引擎 — 国赛论文 RAG 知识库构建器
============================================
功能: 遍历 Database/ 下的 .md 论文, 使用四级锚点回退策略切分为 Chunk,
      通过 Ollama (nomic-embed-text) 向量化后存入本地 ChromaDB。
      基于 Manifest 指纹实现增量索引, 避免全量重复计算。

使用方式:
  py RAG_Indexer.py                  # 增量构建
  py RAG_Indexer.py --full           # 全量重建
  from RAG_Indexer import build_index; build_index(full_rebuild=True)
"""

import os
import re
import json
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

# ═══════════════════════════════════════
# 统一配置导入
# ═══════════════════════════════════════
from config import BASE_DIR, DB_DIR, EMBED_API, EMBED_MODEL, OLLAMA_BASE

# ═══════════════════════════════════════
# 本地常量
# ═══════════════════════════════════════
VECTORDB_DIR = BASE_DIR / "VectorDB"
MANIFEST_FILE = VECTORDB_DIR / "manifest.json"
COLLECTION_NAME = "math_model_papers"

# Chunk 切分参数 (以字符数为 token 近似: 中文 1 字 ≈ 1 token, 英文 0.75 字 ≈ 1 token)
MAX_CHUNK_CHARS = 1400       # 超过此长度的节必须二次切分 (nomic-embed-text 上下文=2048 tokens, 1中文字≈1.5 token)
MIN_CHUNK_CHARS = 150        # 低于此长度的节合并到相邻节
OVERLAP_CHARS = 150          # 段落回退时的重叠量
SPLIT_SAFE_MARGIN = 50       # 安全切分时允许的最大偏移量 (远离公式内部)
EMBED_MAX_TEXT_LEN = 1800    # 嵌入前截断文本长度, 防止超出上下文窗口导致 Ollama 500

# 批量操作参数
# Ollama /api/embed 真批量大小；高公式密度语料默认保守，可按显存覆盖。
EMBED_BATCH_SIZE = max(1, int(os.environ.get("EMBED_BATCH_SIZE", "8")))
CHROMA_UPSERT_BATCH_SIZE = 1000  # 合并跨论文写入，减少慢盘上的 SQLite/HNSW 提交
EMBED_TIMEOUT = 120          # 单次嵌入超时 (秒)
EMBED_RETRY = 3              # 单次调用最大重试次数 (共 4 次尝试)
POST_RETRY_ROUNDS = 3        # 整批嵌入后, 对失败 Chunk 的额外重试轮数
RETRY_BACKOFF = [2, 5, 10]   # 逐轮退避秒数 (重试轮 / 批后重试轮)


# ═══════════════════════════════════════
# Manifest 指纹管理
# ═══════════════════════════════════════

def load_manifest() -> dict:
    """读取 manifest.json, 返回 {rel_path: {"mtime": float, "size": int}}"""
    if not MANIFEST_FILE.exists():
        return {}
    try:
        return json.loads(MANIFEST_FILE.read_text("utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"[WARN] Manifest 文件损坏, 将视为空清单重建: {e}")
        return {}


def save_manifest(data: dict) -> None:
    """原子写入 manifest.json"""
    VECTORDB_DIR.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    tmp.replace(MANIFEST_FILE)


def get_file_fingerprint(filepath: Path) -> str:
    """返回文件指纹字符串 (mtime_size)"""
    try:
        stat = filepath.stat()
        return f"{stat.st_mtime}_{stat.st_size}"
    except OSError:
        return ""


class ManifestPathCollisionError(ValueError):
    """Two physical corpus files resolve to the same persistent manifest key."""


def canonical_manifest_key(filepath: str | Path, db_root: str | Path | None = None) -> str:
    """Map a physical corpus file to its backward-compatible persistent identity.

    CUMCM historically used ``YYYY/file.md`` keys and chunk IDs, so the physical
    ``Database/CUMCM`` directory is deliberately omitted.  MCMICM has always
    retained its corpus prefix.
    """
    root = Path(db_root) if db_root is not None else Path(DB_DIR)
    path = Path(filepath)
    try:
        relative = path.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"语料文件必须位于 Database 内: {path}") from exc

    parts = relative.parts
    if not parts:
        raise ValueError(f"无法为 Database 根目录生成 manifest key: {path}")

    first = parts[0].upper()
    if first == "CUMCM":
        parts = parts[1:]
        if not parts or not (len(parts[0]) == 4 and parts[0].isdigit()):
            raise ValueError(f"CUMCM 文件必须位于四位年份目录下: {path}")
    elif first == "MCMICM":
        parts = ("MCMICM", *parts[1:])
    elif not (len(parts[0]) == 4 and parts[0].isdigit()):
        raise ValueError(f"不支持的 Database 语料路径: {path}")

    return Path(*parts).as_posix()


def resolve_manifest_path(rel: str, db_root: str | Path | None = None) -> Path:
    """Resolve a persistent manifest key back to the current physical layout."""
    root = Path(db_root) if db_root is not None else Path(DB_DIR)
    key_path = Path(rel)
    parts = key_path.parts
    if key_path.is_absolute() or not parts or ".." in parts:
        raise ValueError(f"非法 manifest key: {rel}")

    first = parts[0].upper()
    if first == "MCMICM":
        return root / Path("MCMICM", *parts[1:])
    if first == "CUMCM":
        raise ValueError(f"非兼容 CUMCM key（应为 YYYY/...）: {rel}")
    if len(parts[0]) == 4 and parts[0].isdigit():
        legacy_path = root / key_path
        if legacy_path.exists():
            return legacy_path
        return root / "CUMCM" / key_path
    raise ValueError(f"不支持的 manifest key: {rel}")


def scan_supported_markdown(source_root: str | Path | None = None,
                            db_root: str | Path | None = None) -> list[tuple[Path, str]]:
    """Return supported physical Markdown files paired with canonical keys.

    The default scan is intentionally bounded to CUMCM, MCMICM, and legacy
    top-level year directories.  Duplicate canonical identities fail closed.
    """
    root = (Path(db_root) if db_root is not None else Path(DB_DIR)).resolve()
    scan_root = (Path(source_root).resolve() if source_root is not None else root)
    if not scan_root.exists() or not scan_root.is_dir():
        raise ValueError(f"语料扫描目录不存在或不是目录: {scan_root}")
    try:
        relative_root = scan_root.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"source_root 必须位于 Database 内: {scan_root}") from exc

    if scan_root == root:
        roots = [
            candidate for candidate in (root / "CUMCM", root / "MCMICM")
            if candidate.is_dir()
        ]
        roots.extend(
            candidate for candidate in sorted(root.iterdir())
            if candidate.is_dir() and len(candidate.name) == 4 and candidate.name.isdigit()
        )
    else:
        first = relative_root.parts[0].upper() if relative_root.parts else ""
        if first not in {"CUMCM", "MCMICM"} and not (
            len(relative_root.parts[0]) == 4 and relative_root.parts[0].isdigit()
        ):
            raise ValueError(f"source_root 不在受支持的语料目录内: {scan_root}")
        roots = [scan_root]

    by_key: dict[str, Path] = {}
    for corpus_root in roots:
        for md_file in sorted(corpus_root.rglob("*.md")):
            rel = canonical_manifest_key(md_file, root)
            rel_parts = Path(rel).parts
            if rel_parts and len(rel_parts[0]) == 4 and rel_parts[0].isdigit():
                legacy_file = root / Path(rel)
                modern_file = root / "CUMCM" / Path(rel)
                if legacy_file.is_file() and modern_file.is_file():
                    raise ManifestPathCollisionError(
                        f"manifest key 冲突 {rel}: {modern_file} <-> {legacy_file}"
                    )
            previous = by_key.get(rel)
            if previous is not None and previous.resolve() != md_file.resolve():
                raise ManifestPathCollisionError(
                    f"manifest key 冲突 {rel}: {previous} <-> {md_file}"
                )
            by_key[rel] = md_file
    return [(path, rel) for rel, path in sorted(by_key.items())]


def manifest_scope_filter(source_root: str | Path | None = None,
                          db_root: str | Path | None = None) -> Callable[[str], bool] | None:
    """Build deletion scope over canonical keys, independent of physical layout."""
    root = (Path(db_root) if db_root is not None else Path(DB_DIR)).resolve()
    if source_root is None:
        return None
    scan_root = Path(source_root).resolve()
    try:
        relative = scan_root.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"source_root 必须位于 Database 内: {scan_root}") from exc
    if not relative.parts:
        return None

    first = relative.parts[0].upper()
    if first == "CUMCM" and len(relative.parts) == 1:
        return lambda rel: bool(Path(rel).parts) and (
            len(Path(rel).parts[0]) == 4 and Path(rel).parts[0].isdigit()
        )
    if first == "CUMCM":
        canonical_prefix = Path(*relative.parts[1:]).as_posix().rstrip("/")
    elif first == "MCMICM":
        canonical_prefix = Path("MCMICM", *relative.parts[1:]).as_posix().rstrip("/")
    elif len(relative.parts[0]) == 4 and relative.parts[0].isdigit():
        canonical_prefix = relative.as_posix().rstrip("/")
    else:
        raise ValueError(f"source_root 不在受支持的语料目录内: {scan_root}")

    return lambda rel: rel == canonical_prefix or rel.startswith(canonical_prefix + "/")


def compute_diff(manifest: dict, current_files: list[tuple[Path, str]],
                 scope_prefix: str | None = None,
                 scope_filter: Callable[[str], bool] | None = None) -> tuple[list, list]:
    """
    对比 manifest 与磁盘文件, 识别增量变更。

    参数:
      manifest:     已索引文件清单  {rel_path: {mtime, size}}
      current_files: [(Path对象, rel_path), ...]

    返回: (new_or_modified, deleted)
      new_or_modified: [(Path对象, rel_path), ...]
      deleted:         [rel_path, ...]
    """
    # 对当前文件计算指纹
    current_fingerprints = {}
    for fp, rel in current_files:
        current_fingerprints[rel] = get_file_fingerprint(fp)

    new_or_modified = []
    for fp, rel in current_files:
        prev = manifest.get(rel)
        if prev is None:
            new_or_modified.append((fp, rel))
        else:
            prev_fp = f"{prev.get('mtime', '')}_{prev.get('size', '')}"

            if prev_fp != current_fingerprints[rel]:
                new_or_modified.append((fp, rel))

    deleted = [
        rel for rel in manifest
        if rel not in current_fingerprints
        and (
            scope_filter(rel) if scope_filter is not None
            else scope_prefix is None or rel.startswith(scope_prefix)
        )
    ]

    return new_or_modified, deleted


# ═══════════════════════════════════════
# Ollama Embedding 调用 (纯 urllib)
# ═══════════════════════════════════════

def get_embedding(text: str) -> list | None:
    """
    使用 urllib.request 向 Ollama /api/embeddings 发送 POST 请求获取向量。

    内置保护机制:
      - 文本截断至 EMBED_MAX_TEXT_LEN, 防止超出 nomic-embed-text 上下文窗口 (2048 tokens) 导致 500
      - 请求间最小间隔 0.2s, 防止 Ollama 过载
      - 针对 500 错误使用更长退避 (10s), 给 Ollama 恢复时间

    参数:
      text: 待向量化的文本

    返回: embedding 向量 (list of float), 失败返回 None
    """
    if not text or not text.strip():
        return None

    # 截断超长文本 (nomic-embed-text 上下文 = 2048 tokens, 1中文字 ≈ 1.5 token)
    safe_text = text[:EMBED_MAX_TEXT_LEN] if len(text) > EMBED_MAX_TEXT_LEN else text

    # 请求间微延迟, 防止过快压垮 Ollama
    time.sleep(0.2)

    payload = json.dumps({
        "model": EMBED_MODEL,
        "prompt": safe_text
    }).encode("utf-8")

    for attempt in range(EMBED_RETRY + 1):
        try:
            req = urllib.request.Request(
                EMBED_API,
                data=payload,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=EMBED_TIMEOUT) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                vec = result.get("embedding")
                if vec:
                    return vec
                else:
                    print(f"     [WARN] Ollama 返回空向量 (attempt {attempt+1}/{EMBED_RETRY+1})")
        except urllib.error.HTTPError as e:
            code = e.code if hasattr(e, 'code') else '?'
            print(f"     [WARN] Ollama HTTP {code} (attempt {attempt+1}/{EMBED_RETRY+1}): {e}")
            # 500 错误表示 Ollama 内部崩溃, 需要更长恢复时间
            if code == 500:
                time.sleep(10)  # 额外 10s 冷却
        except urllib.error.URLError as e:
            print(f"     [WARN] Ollama 网络错误 (attempt {attempt+1}/{EMBED_RETRY+1}): {e}")
        except Exception as e:
            print(f"     [WARN] 嵌入异常 (attempt {attempt+1}/{EMBED_RETRY+1}): {e}")

        if attempt < EMBED_RETRY:
            wait = RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)]
            time.sleep(wait)

    return None


def get_embeddings(texts: list[str], batch_size: int = EMBED_BATCH_SIZE) -> list[list | None]:
    """Use Ollama's batch endpoint and preserve one output slot per input text.

    Older Ollama installations may not expose ``/api/embed``. A failed batch
    therefore falls back to the established single-item endpoint, so upgrading
    indexing throughput does not weaken compatibility or retry behaviour.
    """
    if not texts:
        return []
    batch_size = max(1, int(batch_size))
    batch_api = EMBED_API.rsplit("/", 1)[0] + "/embed"
    outputs: list[list | None] = []

    for start in range(0, len(texts), batch_size):
        original_batch = texts[start:start + batch_size]
        safe_batch = [
            text[:EMBED_MAX_TEXT_LEN] if len(text) > EMBED_MAX_TEXT_LEN else text
            for text in original_batch
        ]
        vectors = None
        payload = json.dumps({"model": EMBED_MODEL, "input": safe_batch}).encode("utf-8")
        for attempt in range(EMBED_RETRY + 1):
            try:
                req = urllib.request.Request(
                    batch_api,
                    data=payload,
                    headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=EMBED_TIMEOUT) as resp:
                    result = json.loads(resp.read().decode("utf-8"))
                candidate = result.get("embeddings")
                if isinstance(candidate, list) and len(candidate) == len(original_batch):
                    vectors = [vec if vec else None for vec in candidate]
                    break
                print(
                    f"     [WARN] Ollama 批量向量数量异常 "
                    f"(attempt {attempt + 1}/{EMBED_RETRY + 1})"
                )
            except Exception as exc:
                print(
                    f"     [WARN] Ollama 批量嵌入失败 "
                    f"(attempt {attempt + 1}/{EMBED_RETRY + 1}): {exc}"
                )
            if attempt < EMBED_RETRY:
                time.sleep(RETRY_BACKOFF[min(attempt, len(RETRY_BACKOFF) - 1)])

        if vectors is None:
            print("     [WARN] 批量接口不可用，回退为逐条嵌入")
            vectors = [get_embedding(text) for text in original_batch]
        outputs.extend(vectors)

    return outputs


def check_ollama_alive() -> bool:
    """检测 Ollama 服务是否可用及模型是否存在"""
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE}/api/tags")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            if any(EMBED_MODEL in m for m in models):
                print(f"[OK] Ollama 已就绪, 嵌入模型: {EMBED_MODEL}")
                return True
            else:
                print(f"[ERROR] 模型 {EMBED_MODEL} 未找到, 可用: {[m.split(':')[0] for m in models]}")
                print(f"   请执行: ollama pull {EMBED_MODEL}")
                return False
    except urllib.error.URLError as e:
        print(f"[ERROR] 无法连接 Ollama ({e})，请确认服务已启动: ollama serve")
        return False
    except Exception as e:
        print(f"[ERROR] Ollama 状态检查异常: {e}")
        return False


# ═══════════════════════════════════════
# 四级锚点回退 Chunk 引擎
# ═══════════════════════════════════════

def extract_abstract(content: str) -> tuple[str | None, str]:
    """
    [锚点1] 提取摘要, 从正文中抹除已提取部分, 防止重复向量化。

    返回: (abstract_text, remaining_content)
      若未提取到有效摘要: (None, 原始 content)

    覆盖格式:
      - ## 摘要\n...                   (Markdown 标题, 独立行)
      - **摘 要** 本文...               (加粗, 同行)
      - 摘   要：本文针对2005年...     (空格分隔, 同行)
      - # 摘要 ...                     (# 前缀, 同行)
    """
    patterns = [
        # [格式1] Markdown 标题式: ## 摘要 或 **摘要** (独立行)
        # 摘要后必须换行才进入正文
        r'(?:\#+\s*)?\*{0,2}摘\s*要\*{0,2}[：:\s]*\n+(.+?)(?=\n\#+\s|\n\*{0,2}关键词|\n[一二三四五六七八九十]、|\n第[一二三四五六七八九十]|\nAbstract|\n问题描述|\Z)',
        # [格式2] 同行式: 摘 要：本文... (冒号后直接跟正文)
        # 用 \n* 而非 \n+, 匹配同行后可选换行
        r'(?:\#+\s*)?\*{0,2}摘\s*要\*{0,2}[：:\s]+(.+?)(?=\n\#+\s|\n\*{0,2}关键词|\n[一二三四五六七八九十]、|\n第[一二三四五六七八九十]|\nAbstract|\Z)',
        # [格式3] 英文摘要
        r'ABSTRACT\s*\n*(.+?)(?=\n[A-Z]+\s*\n|\n\#+\s|\n[A-Z][A-Z\s]{10,}\n|\Z)',
        r'abstract\s*\n*(.+?)(?=\n[A-Z]+\s*\n|\n\#+\s|\Z)',
    ]

    for pat in patterns:
        m = re.search(pat, content, re.DOTALL | re.IGNORECASE)
        if m:
            abstract = m.group(1).strip()
            # 过滤伪匹配: 摘要至少 30 字且包含中文字符
            clean_abstract = re.sub(r'\s+', '', abstract)
            has_chinese = bool(re.search(r'[\u4e00-\u9fff]', clean_abstract))
            if len(clean_abstract) >= 30 and has_chinese:
                # 从正文抹除摘要部分
                remaining = content[:m.start()] + content[m.end():]
                return abstract, remaining

    return None, content


def _clean_heading(line: str) -> str:
    """清洗标题行: 去掉 # 前缀和空白"""
    return re.sub(r'^#+\s*', '', line).strip()


def split_by_markdown_headings(content: str) -> list[tuple[str, str]]:
    """
    [锚点2] 按 Markdown 标题层级切分正文。

    将 #/##/### 视为切分边界, 以 ## 为基础单元。
    维护 heading_path 栈, 追踪层级路径。

    返回: [(heading_path, body_text), ...]
      heading_path 例: "五、问题一模型的建立 > 5.1 微分方程"

    若无任何标题行, 返回空列表 (由调用方走中文序号回退)。
    """
    lines = content.split('\n')
    sections = []        # [(heading_path, [body_lines]), ...]
    heading_stack = []   # [{level, text}, ...]
    current_body = []
    current_path = "正文"

    def _flush_section():
        nonlocal current_body
        body = '\n'.join(current_body).strip()
        if body:
            sections.append((current_path, body))
        current_body = []

    for line in lines:
        heading_match = re.match(r'^(#{1,3})\s+(.+)', line)
        if heading_match:
            _flush_section()

            level = len(heading_match.group(1))   # 1, 2, 3
            heading_text = _clean_heading(line)

            # 维护层级栈
            while heading_stack and heading_stack[-1]['level'] >= level:
                heading_stack.pop()
            heading_stack.append({"level": level, "text": heading_text})

            # 构建路径: 所有层级用 > 连接
            current_path = " > ".join(h['text'] for h in heading_stack)
        else:
            current_body.append(line)

    _flush_section()
    return sections


def split_by_chinese_markers(content: str) -> list[tuple[str, str]]:
    """
    [锚点2 回退] 对无 Markdown 标题的论文, 按中文序号/关键词切分为伪章节。

    识别以下各级锚点:
      - 中文序号: 一、 二、 三、 ... 十、
      - 问题标记: 问题一 / 问题二 / 问题的提出 / 问题重述 / 问题分析
      - 核心章节: 模型(建立|假设|求解|分析|评价|推广|检验)
      - 符号说明 / 参考文献 / 附录 / 关键词
      - 一、 二级数字编号: 1.  5.1  (行首)

    返回: [(heading_path, body_text), ...]
    """
    if not content.strip():
        return [("正文", content.strip())]

    # 锚点正则 (按优先级排序, 越靠前越先匹配)
    marker_patterns = [
        # 一级: 十以内的中文序号
        (r'(?:^|\n)\s*([一二三四五六七八九十]、.+)', 1, r'\1'),
        # 二级: 问题标记
        (r'(?:^|\n)\s*(问题\s*[一二三四五六七八九十\d].*)', 2, r'\1'),
        (r'(?:^|\n)\s*(问题(?:的提出|重述|背景|描述|分析).*)', 2, r'\1'),
        # 三级: 模型相关
        (r'(?:^|\n)\s*(模型(?:建立|假设|求解|分析|评价|推广|检验|改进).*)', 3, r'\1'),
        # 四级: 固定章节
        (r'(?:^|\n)\s*(符号说明.*)', 4, r'\1'),
        (r'(?:^|\n)\s*(参考文献.*)', 4, r'\1'),
        (r'(?:^|\n)\s*(附录.*)', 4, r'\1'),
        (r'(?:^|\n)\s*(关键词.*)', 4, r'\1'),
        (r'(?:^|\n)\s*(致谢.*)', 4, r'\1'),
    ]

    # 找出所有切分点, 按位置排序
    splits = [(0, "正文", 1)]  # (pos, heading_text, priority)

    for pattern, priority, _ in marker_patterns:
        for m in re.finditer(pattern, content):
            pos = m.start()
            # 找到行首位置
            line_start = content.rfind('\n', 0, pos)
            if line_start == -1:
                line_start = 0
            else:
                line_start += 1
            heading = m.group(1).strip()
            # 避免重复切分点 (同位置取更高优先级)
            existing = [s for s in splits if s[0] == line_start]
            if not existing:
                splits.append((line_start, heading, priority))

    # 按位置排序
    splits.sort(key=lambda x: x[0])

    # 构建章节
    sections = []
    for i in range(len(splits)):
        start = splits[i][0]
        end = splits[i + 1][0] if i + 1 < len(splits) else len(content)
        heading = splits[i][1]
        body = content[start:end].strip()
        if body:
            sections.append((heading, body))

    return sections if sections else [("正文", content.strip())]


def split_by_keyword_anchors(text: str) -> list[str]:
    """
    [锚点3] 按数模论文核心关键词/序号锚点二次切分超长章节。

    适用于超过 MAX_CHUNK_CHARS 的章节, 识别以下锚点:
      - 中文序号: 一、 二、 ... 十、
      - 问题标记: 问题一 / 问题1
      - 核心章节: 模型建立/求解/分析/假设/评价
      - 数字编号: 5.1  5.2  ...
      - 特殊段落: 符号说明/参考文献/附录/关键词

    返回: 切分后的文本段列表
    """
    # 构建锚点正则, 以行首或换行后为切分点
    anchor_patterns = [
        r'[一二三四五六七八九十]+[、，．.]',
        r'问题\s*[一二三四五六七八九十\d]',
        r'(?:^|\n)(?:模型建立|模型求解|模型分析|模型假设|模型评价|模型推广|模型检验)\s*\n',
        r'(?:^|\n)(?:符号说明|参考文献|附录|关键词|致谢)\s*\n',
        r'\d+[\.、]\s+[A-Z\u4e00-\u9fff]',       # 5.1 模型/1. 引言
    ]

    combined = '|'.join(f'({p})' for p in anchor_patterns)
    pattern = re.compile(combined)

    # 查找所有切分点位置
    splits = [0]
    for m in pattern.finditer(text):
        pos = m.start()
        # 确保切分点在行首附近 (允许前导空白)
        line_start = text.rfind('\n', 0, pos) + 1
        if line_start > splits[-1] + 50:  # 避免太密集的切分
            splits.append(line_start)

    if len(splits) == 1:
        return [text]

    segments = []
    for i in range(len(splits)):
        start = splits[i]
        end = splits[i + 1] if i + 1 < len(splits) else len(text)
        seg = text[start:end].strip()
        if seg:
            segments.append(seg)

    return segments


def _find_safe_split(text: str, target: int, margin: int = SPLIT_SAFE_MARGIN) -> int:
    """
    调整切分位置，避免在 $...$ 或 $$...$$ 公式内部截断。

    在 [target-margin, target+margin] 范围内扫描公式状态，
    找到离 target 最近的非公式位置。

    返回: 安全切分位置 (int)
    """
    n = len(text)
    lo = max(0, target - margin)
    hi = min(n, target + margin)

    # 在 margin 窗口内构建每个位置的 "是否在公式内" 状态
    in_display = False
    in_inline = False
    safe_positions = []

    for i in range(lo, hi):
        ch = text[i]
        if ch == '\\':
            if i + 1 < n and text[i + 1] == '$':
                pass  # escaped $, skip
        elif ch == '$':
            if i + 1 < n and text[i + 1] == '$':
                in_display = not in_display
            elif not in_display:
                in_inline = not in_inline
        if not in_display and not in_inline:
            safe_positions.append(i)

    # 如果 target 本身安全，优化到更好的标点边界
    if not safe_positions:
        return target

    # 找离 target 最近的安全位置
    best = min(safe_positions, key=lambda p: abs(p - target))
    dist = abs(best - target)

    if dist > margin:
        return target

    # 偏好更好的边界：从 best 开始，在 margin 内找标点
    for i in range(best, max(lo, best - margin // 2), -1):
        if text[i] in '\n。；)':
            return i + 1
    return best


def split_long_paragraph(text: str) -> list[str]:
    """
    [锚点4] 按自然段 (\n\n) 切分, 超长段按字符数截断 (含重叠)。
    切分点自动避开 $...$ 和 $$...$$ 公式内部。

    返回: 切分后的文本段列表
    """
    # 先按双换行切
    paragraphs = re.split(r'\n\n+', text)
    result = []

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if len(para) <= MAX_CHUNK_CHARS:
            result.append(para)
        else:
            # 按字符数截断, 含重叠。切分点避开公式内部
            start = 0
            n_para = len(para)
            while start < n_para:
                raw_end = min(start + MAX_CHUNK_CHARS, n_para)
                if raw_end >= n_para:
                    end = n_para            # 段末直接到底，无需避开公式，避免丢掉最后一个字符
                else:
                    # 调整切分点，避开 $...$ / $$...$$ 内部
                    end = _find_safe_split(para, raw_end, SPLIT_SAFE_MARGIN)
                    if end <= start:        # _find_safe_split 回退到起点之前时兜底
                        end = raw_end
                chunk = para[start:end].strip()
                if chunk:
                    result.append(chunk)
                if end >= n_para:
                    break
                # 重叠起始点也避开公式内部，并强制单调前进以杜绝死循环
                overlap_start = max(end - OVERLAP_CHARS, start + 1)
                next_start = _find_safe_split(para, overlap_start, SPLIT_SAFE_MARGIN)
                start = next_start if next_start > start else end

    return result


def _merge_short_sections(sections: list[tuple[str, str, str, int]]) -> list[tuple[str, str, str, int]]:
    """
    合并过短的章节到相邻章节。

    输入: [(heading_path, body, anchor_type, priority), ...]
    输出: 合并后保留最高 priority 的列表
    """
    if not sections:
        return sections

    merged = []
    buffer_path = None
    buffer_body = []
    buffer_type = None
    buffer_priority = 3

    for path, body, atype, pri in sections:
        if len(body) < MIN_CHUNK_CHARS and buffer_path is not None:
            # 合并到上一个: 追加正文, 保留低 priority
            buffer_body.append(body)
            if pri < buffer_priority:
                buffer_priority = pri
        else:
            if buffer_body:
                merged.append((buffer_path, '\n\n'.join(buffer_body), buffer_type, buffer_priority))
            buffer_path = path
            buffer_body = [body]
            buffer_type = atype
            buffer_priority = pri

    if buffer_body:
        merged.append((buffer_path, '\n\n'.join(buffer_body), buffer_type, buffer_priority))

    return merged


def _clean_text(text: str) -> str:
    """
    Chunk 前文本清洗：去除 URL、规范空白、清理干扰字符。
    参考 Dify 的文本预处理策略。
    """
    # 删除裸 URL
    text = re.sub(r'https?://\S+', '', text)
    # 删除 Email
    text = re.sub(r'[\w.+-]+@[\w-]+\.[\w.-]+', '', text)
    # 3+ 连续换行 → 2 换行 (保留段落分隔)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # 多个连续空格 → 单空格
    text = re.sub(r' {2,}', ' ', text)
    # 删除制表符、垂直制表、换页符
    text = text.replace('\t', ' ').replace('\v', ' ').replace('\f', ' ')
    return text.strip()


def chunk_document(content: str, filename: str, year: str) -> list[dict]:
    """
    主切分调度器 — 实现四级锚点回退策略。

    流程:
      0. 文本预清洗 (URL/空白规范化)
      1. [锚点1] 摘要提取 → 独立 Chunk (priority=0)
      ...
    """
    content = _clean_text(content)

    # ── 预处理: 清洗原有噪声（图片/代码块/空白压缩）───
    content = re.sub(r'\[图片\].*?\[/图片\]', '', content, flags=re.DOTALL)
    content = re.sub(r'!\[.*?\]\(.*?\)', '', content)          # MD 图片语法
    content = re.sub(r'```.*?```', '', content, flags=re.DOTALL)  # 代码块 (低信息量)
    content = re.sub(r'\n{4,}', '\n\n\n', content)

    raw_chunks = []  # [(heading_path, text, anchor_type, priority), ...]

    # ── [锚点1] 摘要提取 ──
    abstract, remaining = extract_abstract(content)
    if abstract:
        raw_chunks.append(("摘要", abstract, "abstract", 0))
        content = remaining

    # ── [锚点2] Markdown 标题切分 ──
    heading_sections = split_by_markdown_headings(content)
    if not heading_sections:
        # [锚点2 回退] 无 Markdown 标题 → 用中文序号/关键词切分
        heading_sections = split_by_chinese_markers(content)
        if len(heading_sections) == 1 and heading_sections[0][0] == "正文":
            # 连中文序号都找不到 → 整篇视为一个正文段
            raw_chunks.append(("正文", content.strip(), "paragraph", 3))
        else:
            for heading_path, body in heading_sections:
                if len(body) <= MAX_CHUNK_CHARS:
                    raw_chunks.append((heading_path, body, "keyword_anchor", 2))
                else:
                    sub_paras = split_long_paragraph(body)
                    for j, sp in enumerate(sub_paras):
                        para_path = f"{heading_path} > 子段{j+1}" if heading_path != "正文" else f"子段{j+1}"
                        raw_chunks.append((para_path, sp, "paragraph", 3))
    else:
        for heading_path, body in heading_sections:
            if len(body) <= MAX_CHUNK_CHARS:
                raw_chunks.append((heading_path, body, "heading", 1))
            else:
                # ── [锚点3] 关键词锚点二次切分 ──
                sub_segments = split_by_keyword_anchors(body)
                if len(sub_segments) > 1:
                    for i, seg in enumerate(sub_segments):
                        seg_path = f"{heading_path} > 第{i+1}段" if heading_path != "正文" else f"第{i+1}段"
                        if len(seg) <= MAX_CHUNK_CHARS:
                            raw_chunks.append((seg_path, seg, "keyword_anchor", 2))
                        else:
                            # ── [锚点4] 段落回退 ──
                            sub_paras = split_long_paragraph(seg)
                            for j, sp in enumerate(sub_paras):
                                para_path = f"{seg_path} > 子段{j+1}"
                                raw_chunks.append((para_path, sp, "paragraph", 3))
                else:
                    # 锚点3 未匹配 → 直接回退到段落切分
                    sub_paras = split_long_paragraph(body)
                    for j, sp in enumerate(sub_paras):
                        para_path = f"{heading_path} > 子段{j+1}" if heading_path != "正文" else f"子段{j+1}"
                        raw_chunks.append((para_path, sp, "paragraph", 3))

    # ── 合并过短的节 ──
    raw_chunks = _merge_short_sections(raw_chunks)

    # ── 统一组装输出 ──
    chunks = []
    for idx, (heading_path, text, anchor_type, priority) in enumerate(raw_chunks):
        if not text or len(text.strip()) < 20:
            continue
        chunks.append({
            "text": text.strip(),
            "meta": {
                "year": year,
                "filename": filename,
                "chunk_index": idx,
                "anchor_type": anchor_type,
                "heading_path": heading_path,
                "priority": priority
            }
        })

    return chunks


# ═══════════════════════════════════════
# ChromaDB 操作
# ═══════════════════════════════════════

def get_chroma_collection():
    """
    获取或创建 ChromaDB 集合。

    返回: chromadb.Collection 对象
    """
    import chromadb
    client = chromadb.PersistentClient(path=str(VECTORDB_DIR))
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )
    return collection


def delete_file_chunks(collection, year: str, filename: str,
                       source_path: str | None = None) -> int | None:
    """
    从 ChromaDB 中删除指定文件的所有 Chunk。

    返回删除的 Chunk 数量；Chroma 操作失败时返回 ``None``，调用方不得
    提交对应的 Manifest 删除。
    """
    try:
        where = ({"source_path": source_path} if source_path else
                 {"$and": [{"year": year}, {"filename": filename}]})
        results = collection.get(where=where, include=["metadatas"])
        ids_to_delete = results.get("ids", [])
        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
        return len(ids_to_delete)
    except Exception as e:
        print(f"   [WARN] ChromaDB 删除 {filename} 失败: {e}")
        return None


def upsert_chunk_batch(collection, ids: list[str], documents: list[str],
                       metadatas: list[dict], embeddings: list[list]) -> int:
    """Persist one accumulated chunk batch, with per-row fallback on failure."""
    if not ids:
        return 0
    try:
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings,
        )
        return len(ids)
    except Exception as exc:
        print(f"     [ERROR] ChromaDB 批量 upsert 失败: {exc}")
        written = 0
        for index in range(len(ids)):
            try:
                collection.upsert(
                    ids=[ids[index]],
                    documents=[documents[index]],
                    metadatas=[metadatas[index]],
                    embeddings=[embeddings[index]],
                )
                written += 1
            except Exception as row_exc:
                print(f"     [ERROR] 逐条写入 {ids[index]} 也失败: {row_exc}")
        return written


# ═══════════════════════════════════════
# 主入口: 构建/更新索引
# ═══════════════════════════════════════

def _source_metadata(rel: str) -> tuple[str, str, str]:
    """Infer competition, year and display filename from a Database-relative path."""
    parts = Path(rel).parts
    competition = parts[0].upper() if parts and parts[0].upper() in {"CUMCM", "MCMICM"} else "CUMCM"
    year_match = re.search(r"(?:19|20)\d{2}", rel)
    year = year_match.group(0) if year_match else "UnknownYear"
    return competition, year, Path(rel).name


def _is_nonpaper_path(path: Path, source_root: str | Path | None = None) -> bool:
    parent = Path(path).parent
    if source_root is not None:
        try:
            parent = Path(path).resolve().relative_to(Path(source_root).resolve()).parent
        except ValueError:
            pass
    parts = [part.lower() for part in parent.parts]
    return any(part in {"result", "results", "problems"} or "problems" in part for part in parts)


def build_index(full_rebuild: bool = False, source_root: str | Path | None = None):
    """
    构建/更新 RAG 向量索引 — 主入口。

    流程:
      1. 验证 Ollama 可用
      2. 加载 Manifest 指纹清单
      3. 扫描 Database/CUMCM 与 Database/MCMICM (排除赛题文件)
      4. 对比指纹 → 识别 新增/修改/删除 文件
      5. 清理已删除文件的 Chunk
      6. 对新增/修改文件: 切分 → 向量化 → 写入 ChromaDB
      7. 保存 Manifest
      8. 输出统计摘要

    参数:
      full_rebuild: True → 忽略指纹, 清空现有数据, 全量重建
    """
    start_time = time.time()

    print("\n" + "=" * 60)
    print("   [RAG] 数学建模论文 RAG 向量索引引擎")
    print("=" * 60)
    print(f"   模式: {'[全量重建]' if full_rebuild else '[增量更新]'}")
    print(f"   嵌入模型: {EMBED_MODEL}")
    print(f"   向量库路径: {VECTORDB_DIR}")
    print(f"   Chunk 上限: {MAX_CHUNK_CHARS} 字符")

    # 1. 验证环境
    if not check_ollama_alive():
        return False

    # 在任何可能的全量删除之前先解析扫描边界与持久化 key。
    # 如果新旧物理布局同时存在并映射到同一 legacy key，必须 fail closed。
    try:
        candidate_files = scan_supported_markdown(source_root=source_root, db_root=DB_DIR)
        scope_filter = manifest_scope_filter(source_root=source_root, db_root=DB_DIR)
        scan_root = Path(source_root).resolve() if source_root is not None else Path(DB_DIR).resolve()
    except (ManifestPathCollisionError, ValueError, OSError) as e:
        print(f"[ERROR] 语料扫描准备失败: {e}")
        return False

    # 2. 获取 ChromaDB 集合。全量模式直接重建 collection，避免反复逐 ID
    # 删除在 HNSW 段中留下大量墓碑、占用内存且无法真正压缩。
    try:
        if full_rebuild:
            import chromadb
            client = chromadb.PersistentClient(path=str(VECTORDB_DIR))
            try:
                client.delete_collection(name=COLLECTION_NAME)
                print("   [清理] 已删除旧 Chroma collection")
            except Exception:
                pass
            collection = client.create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        else:
            collection = get_chroma_collection()
    except Exception as e:
        print(f"[ERROR] ChromaDB 初始化失败: {e}")
        return False

    # 3. 加载 Manifest
    manifest = load_manifest()
    if full_rebuild:
        print("   [清理] 清空 Manifest；向量 collection 已物理重建")
        manifest = {}

    # 4. 扫描数据库
    print("\n[扫描] 扫描 Database 目录...")
    current_files = []
    total_papers = 0
    skipped_problems = 0
    if source_root is not None:
        print(f"   限定语料: {scan_root}")

    for md_file, rel in candidate_files:
        corpus_root = scan_root
        if _is_nonpaper_path(md_file, corpus_root):
            skipped_problems += 1
            continue
        # 文件名过滤
        if "赛题" in md_file.name:
            continue
        total_papers += 1

        # 内容级过滤: 跳过纯赛题文件 (文件名无"赛题"但内容是题目描述)
        try:
            head = md_file.read_text("utf-8")[:500]
            if re.search(r'(?:全国大学生)?数学建模(?:竞赛|联赛)试题|请先阅读.*论文格式规范|CUMCM\d{4}', head):
                # 确认不是误判: 如果有"摘要"关键词, 说明是论文不是赛题
                if not re.search(r'摘\s*要|关键词|参考文献', head[:800]):
                    skipped_problems += 1
                    continue
        except Exception:
            pass

        current_files.append((md_file, rel))

    print(f"   发现 {total_papers} 篇文件 (跳过 {skipped_problems} 篇纯赛题, {len(current_files)} 篇论文有效)")

    # 5. 对比指纹
    new_or_modified, deleted = compute_diff(
        manifest, current_files, scope_filter=scope_filter
    )
    if full_rebuild:
        new_or_modified = [(fp, rel) for fp, rel in current_files]
        deleted = []

    if not new_or_modified and not deleted:
        print("[OK] 索引已是最新, 无需更新。")
        elapsed = time.time() - start_time
        print(f"[time] 耗时 {elapsed:.1f}s")
        return True

    print(f"\n[统计] 变更统计:")
    print(f"   新增/修改: {len(new_or_modified)} 篇")
    print(f"   待清理:   {len(deleted)} 篇")

    # 6. 级联删除: 移除已从磁盘消失的文件
    deleted_chunks = 0
    incomplete_files: set[str] = set()
    for rel in deleted:
        _, year, filename = _source_metadata(rel)
        n = delete_file_chunks(collection, year, filename, source_path=rel)
        if n is None:
            incomplete_files.add(rel)
            print(f"   [WARN] 未提交删除: {rel} (ChromaDB 清理失败)")
            continue
        deleted_chunks += n
        manifest.pop(rel, None)
        if n > 0:
            print(f"   [Cleaned] 已清理: {rel} ({n} chunks)")
        else:
            print(f"   -  已清理: {rel}")

    # 7. 处理新增/修改文件
    if new_or_modified:
        print(f"\n[切分] 切分 & 向量化 {len(new_or_modified)} 篇论文...\n")

        total_chunks = 0
        embed_calls = 0
        embed_failures = 0
        expected_ids_by_rel: dict[str, set[str]] = {}
        fingerprints_by_rel: dict[str, tuple[float, int]] = {}
        # 收集本文件内临时失败的 Chunk: [(chunk_id, text, meta), ...]
        pending_retry = []
        write_ids: list[str] = []
        write_docs: list[str] = []
        write_metas: list[dict] = []
        write_embeddings: list[list] = []

        for fp, rel in new_or_modified:
            competition, year, filename = _source_metadata(rel)

            print(f"  [文件] [{year}] {filename}")

            # 7a. 读取文件
            try:
                content = fp.read_text(encoding="utf-8")
            except Exception as e:
                print(f"     [ERROR] 读取失败: {e}")
                incomplete_files.add(rel)
                manifest.pop(rel, None)
                continue

            # 7b. 切分
            chunks = chunk_document(content, filename, year)
            for chunk in chunks:
                chunk["meta"].update({
                    "competition": competition,
                    "source_path": rel,
                    "language": "en" if competition == "MCMICM" else "zh",
                })
            if not chunks:
                print(f"     [WARN] 未产生任何有效 Chunk")
                incomplete_files.add(rel)
                manifest.pop(rel, None)
                continue

            expected_ids_by_rel[rel] = {
                f"{rel}/chunk_{chunk['meta']['chunk_index']}" for chunk in chunks
            }
            try:
                stat = fp.stat()
                fingerprints_by_rel[rel] = (stat.st_mtime, stat.st_size)
            except OSError as e:
                print(f"     [ERROR] 无法读取文件指纹: {e}")
                incomplete_files.add(rel)
                manifest.pop(rel, None)
                continue

            print(f"     → {len(chunks)} chunks (摘要={sum(1 for c in chunks if c['meta']['anchor_type']=='abstract')}, 标题={sum(1 for c in chunks if c['meta']['anchor_type']=='heading')}, 锚点={sum(1 for c in chunks if c['meta']['anchor_type']=='keyword_anchor')}, 段落={sum(1 for c in chunks if c['meta']['anchor_type']=='paragraph')})")

            # 7c. 增量模式先删除该文件的旧 Chunk。全量模式已在步骤 3
            # 清空集合，再逐文件 where 扫描只会造成随库规模增长的二次开销。
            if not full_rebuild:
                delete_file_chunks(collection, year, filename, source_path=rel)

            # 7d. 向量化并批量写入 (含首轮 + 批后重试)
            ids_list = []
            docs_list = []
            metas_list = []
            embeds_list = []
            file_failed = []  # 本文件级 failed

            vectors = get_embeddings([chunk["text"] for chunk in chunks])
            embed_calls += len(chunks)
            for chunk, vec in zip(chunks, vectors):

                if not vec:
                    embed_failures += 1
                    chunk_id = f"{rel}/chunk_{chunk['meta']['chunk_index']}"
                    file_failed.append((chunk_id, chunk["text"], chunk["meta"]))
                    print(f"     [WARN] Chunk {chunk['meta']['chunk_index']} 首轮嵌入失败, 稍后重试")
                    continue

                chunk_id = f"{rel}/chunk_{chunk['meta']['chunk_index']}"
                ids_list.append(chunk_id)
                docs_list.append(chunk["text"])
                metas_list.append(chunk["meta"])
                embeds_list.append(vec)

            # 首轮成功部分进入跨论文写缓冲，避免每篇论文触发一次慢盘事务。
            if ids_list:
                write_ids.extend(ids_list)
                write_docs.extend(docs_list)
                write_metas.extend(metas_list)
                write_embeddings.extend(embeds_list)
                if len(write_ids) >= CHROMA_UPSERT_BATCH_SIZE:
                    total_chunks += upsert_chunk_batch(
                        collection, write_ids, write_docs, write_metas, write_embeddings
                    )
                    write_ids.clear()
                    write_docs.clear()
                    write_metas.clear()
                    write_embeddings.clear()

            # ── 批后重试: 首轮失败的 Chunk ──
            if file_failed:
                for retry_round in range(1, POST_RETRY_ROUNDS + 1):
                    wait = RETRY_BACKOFF[min(retry_round - 1, len(RETRY_BACKOFF) - 1)]
                    time.sleep(wait)
                    still_failed = []
                    for chunk_id, text, meta in file_failed:
                        vec = get_embedding(text)
                        embed_calls += 1
                        if vec:
                            try:
                                collection.upsert(
                                    ids=[chunk_id], documents=[text],
                                    metadatas=[meta], embeddings=[vec]
                                )
                                total_chunks += 1
                                embed_failures -= 1  # 修正计数
                                print(f"     [OK] Chunk 重试成功 (第{retry_round}轮)")
                            except Exception as e:
                                still_failed.append((chunk_id, text, meta))
                        else:
                            still_failed.append((chunk_id, text, meta))
                    file_failed = still_failed
                    if not file_failed:
                        break
                # 仍有失败归入全局
                pending_retry.extend(file_failed)

        # 提交最后不足一个批次的成功向量。
        if write_ids:
            total_chunks += upsert_chunk_batch(
                collection, write_ids, write_docs, write_metas, write_embeddings
            )
            write_ids.clear()
            write_docs.clear()
            write_metas.clear()
            write_embeddings.clear()

        # ── 最终回合: 全局所有文件均处理完后, 统一重试顽固失败 Chunk ──
        if pending_retry:
            print(f"\n[Retry] 最终重试 {len(pending_retry)} 个顽固失败 Chunk (最多3轮)...")
            for retry_round in range(1, 4):
                wait = RETRY_BACKOFF[min(retry_round - 1, len(RETRY_BACKOFF) - 1)]
                time.sleep(wait * 3)  # 最终回合间隔更长
                still_failed = []
                for chunk_id, text, meta in pending_retry:
                    vec = get_embedding(text)
                    embed_calls += 1
                    if vec:
                        try:
                            collection.upsert(
                                ids=[chunk_id], documents=[text],
                                metadatas=[meta], embeddings=[vec]
                            )
                            total_chunks += 1
                            embed_failures -= 1
                        except Exception as e:
                            still_failed.append((chunk_id, text, meta))
                    else:
                        still_failed.append((chunk_id, text, meta))
                pending_retry = still_failed
                if not pending_retry:
                    print(f"     [OK] 第{retry_round}轮全部成功")
                    break
                else:
                    print(f"     [WARN] 第{retry_round}轮后仍有 {len(pending_retry)} 个失败")
            if pending_retry:
                print(f"\n[WARN] {len(pending_retry)} 个 Chunk 最终嵌入失败 (网络持续超时), 已记录但跳过")

        # 7e. Manifest 是“整篇已完整持久化”的提交记录。必须在所有
        # 缓冲写入和重试结束后再逐文件核对，避免部分 chunk 失败却
        # 因 mtime/size 已提交而永久跳过重试。
        for _fp, rel in new_or_modified:
            expected_ids = expected_ids_by_rel.get(rel)
            fingerprint = fingerprints_by_rel.get(rel)
            if not expected_ids or fingerprint is None:
                incomplete_files.add(rel)
                manifest.pop(rel, None)
                continue

            try:
                persisted = collection.get(
                    where={"source_path": rel}, include=["metadatas"]
                )
                actual_ids = set(persisted.get("ids", []) or [])
            except Exception as e:
                print(f"     [ERROR] 无法核验 {rel} 的 Chunk: {e}")
                actual_ids = set()

            if actual_ids == expected_ids:
                manifest[rel] = {
                    "mtime": float(fingerprint[0]),
                    "size": int(fingerprint[1]),
                    "chunk_count": len(expected_ids),
                }
            else:
                incomplete_files.add(rel)
                manifest.pop(rel, None)
                missing = len(expected_ids - actual_ids)
                stale = len(actual_ids - expected_ids)
                print(
                    f"     [WARN] 未提交 Manifest: {rel} "
                    f"(预期={len(expected_ids)}, 实际={len(actual_ids)}, "
                    f"缺失={missing}, 多余={stale})"
                )

        print(f"\n[嵌入] 嵌入统计: 调用 {embed_calls} 次, 成功 {embed_calls - embed_failures}, 失败 {embed_failures}")
    # 8. 保存 Manifest
    save_manifest(manifest)

    # 9. 最终统计
    try:
        collection_count = collection.count()
    except Exception:
        collection_count = "?"

    elapsed = time.time() - start_time
    print(f"\n{'=' * 60}")
    if incomplete_files:
        print(f"[WARN] 索引降级完成: {len(incomplete_files)} 篇文件未完整同步，下次将重试")
    else:
        print(f"[OK] 索引构建完成！")
    print(f"   ChromaDB 总 Chunk: {collection_count}")
    print(f"   Manifest 跟踪: {len(manifest)} 篇论文")
    print(f"   新增索引 Chunk: {total_chunks if new_or_modified else 0}")
    print(f"   清理旧 Chunk:   {deleted_chunks}")
    print(f"[time] 总耗时 {elapsed:.1f}s")
    print(f"{'=' * 60}\n")
    return not incomplete_files


# ═══════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="数学建模论文 RAG 增量索引")
    parser.add_argument("--full", "-f", action="store_true")
    parser.add_argument("--source", default=None, help="限定扫描的 Database 子目录")
    args = parser.parse_args()
    success = build_index(full_rebuild=args.full, source_root=args.source)
    raise SystemExit(0 if success else 1)
