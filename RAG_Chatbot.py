"""
终端问答引擎 — 国赛 RAG 知识问答机器人
========================================
功能: 基于用户提问 → ChromaDB 检索 Top-5 相关论文片段 →
      DeepSeek API (deepseek-chat) 流式生成回答 → 追溯来源。

使用方式:
  py RAG_Chatbot.py
  from RAG_Chatbot import interactive_chat; interactive_chat()

特殊指令:
  /clear    清空对话历史
  /exit     退出问答
  /rebuild  全量重建索引
"""

import sys
import json
import time
import math
import re
import threading
import urllib.request
import urllib.error

# ═══════════════════════════════════════
# 统一配置导入
# ═══════════════════════════════════════
from config import BASE_DIR, EMBED_API, EMBED_MODEL, DEEPSEEK_KEY, OLLAMA_BASE

# ═══════════════════════════════════════
# 本地常量
# ═══════════════════════════════════════
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
SEARCH_TOP_K = 5
MAX_HISTORY_ROUNDS = 8   # 保留最近 N 轮对话历史
EMBED_MAX_TEXT_LEN = 1800  # 嵌入前截断, 防止超过 nomic-embed-text 上下文 (2048 tokens) 导致 500

_CHROMA_LOCK = threading.RLock()
_CHROMA_CLIENT = None
_CHROMA_COLLECTION = None
_LEXICAL_CACHE = {"count": -1, "rows": []}


# ═══════════════════════════════════════
# 依赖延迟导入 (避免 RAG_Indexer 未构建时阻塞)
# ═══════════════════════════════════════

def _get_embedding(text: str) -> list | None:
    """
    向 Ollama 请求嵌入向量 (纯 urllib)。

    参数:
      text: 待向量化的文本

    返回: embedding vector (list of float), 失败返回 None
    """
    if not text or not text.strip():
        return None

    # 截断超长文本 (nomic-embed-text 上下文=2048 tokens)
    safe_text = text[:EMBED_MAX_TEXT_LEN] if len(text) > EMBED_MAX_TEXT_LEN else text

    payload = json.dumps({
        "model": EMBED_MODEL,
        "prompt": safe_text
    }).encode("utf-8")

    for attempt in range(3):
        try:
            req = urllib.request.Request(
                EMBED_API,
                data=payload,
                headers={"Content-Type": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                vec = result.get("embedding")
                if vec:
                    return vec
        except urllib.error.HTTPError as e:
            if attempt == 2:
                print(f"  [WARN] Ollama HTTP 错误: {e}")
        except urllib.error.URLError as e:
            if attempt == 2:
                print(f"  [WARN] Ollama 嵌入失败: {e}")
        except Exception as e:
            if attempt == 2:
                print(f"  [WARN] 嵌入异常: {e}")
        if attempt < 2:
            time.sleep([2, 5][attempt])

    return None


def _get_chroma_collection():
    """线程安全地复用唯一 Chroma 客户端与集合实例。"""
    global _CHROMA_CLIENT, _CHROMA_COLLECTION
    if _CHROMA_COLLECTION is not None:
        return _CHROMA_COLLECTION

    with _CHROMA_LOCK:
        if _CHROMA_COLLECTION is None:
            import chromadb
            from RAG_Indexer import VECTORDB_DIR, COLLECTION_NAME
            _CHROMA_CLIENT = chromadb.PersistentClient(path=str(VECTORDB_DIR))
            _CHROMA_COLLECTION = _CHROMA_CLIENT.get_or_create_collection(
                name=COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
    return _CHROMA_COLLECTION


def warmup_retriever() -> dict:
    """Initialize Chroma before worker threads start and return live status."""
    try:
        collection = _get_chroma_collection()
        return {"ok": True, "count": collection.count(), "error": ""}
    except Exception as exc:
        return {"ok": False, "count": 0, "error": str(exc)}


def _query_terms(question: str) -> list[str]:
    """Extract stable Chinese/English lexical terms without external tokenizers."""
    normalized = question.lower().replace("_", " ")
    segments = re.findall(
        r'[\u4e00-\u9fff]{2,16}|[a-z][a-z0-9+.-]{2,}|(?<!\d)\d{3,10}(?!\d)',
        normalized,
    )
    stop = {
        "数学建模", "模型", "方法", "问题", "分析", "研究", "论文",
        "mathematical", "model", "approach", "method", "implementation",
    }
    terms = []
    for segment in segments:
        if segment in stop:
            continue
        terms.append(segment)
        # Long Chinese clauses usually come from natural-language/HyDE queries.
        # Four-character windows recover useful contest terminology without
        # exploding into noisy single-character tokens.
        if re.fullmatch(r'[\u4e00-\u9fff]+', segment) and len(segment) > 8:
            terms.extend(segment[i:i + 4] for i in range(0, len(segment) - 3, 3))
    return list(dict.fromkeys(t for t in terms if len(t) >= 2))[:40]


def _get_lexical_rows(collection=None) -> list[dict]:
    """Cache indexed text and metadata for fast exact/substring recall."""
    collection = collection or _get_chroma_collection()
    with _CHROMA_LOCK:
        count = collection.count()
        if _LEXICAL_CACHE["count"] == count and _LEXICAL_CACHE["rows"]:
            return _LEXICAL_CACHE["rows"]
        rows = []
        # Chroma 1.5 expands an unbounded get() into a SQL query containing one
        # variable per row; large corpora exceed SQLite's parameter limit.
        # Page explicitly so lexical recall scales beyond ~30k chunks.
        page_size = 2000
        for offset in range(0, count, page_size):
            payload = collection.get(
                limit=min(page_size, count - offset),
                offset=offset,
                include=["documents", "metadatas"],
            )
            ids = payload.get("ids", [])
            docs = payload.get("documents", [])
            metas = payload.get("metadatas", [])
            for index, chunk_id in enumerate(ids):
                meta = metas[index] or {} if index < len(metas) else {}
                document = docs[index] or "" if index < len(docs) else ""
                rows.append({
                    "_chunk_id": chunk_id,
                    "text": document,
                    "filename": meta.get("filename", "未知"),
                    "year": meta.get("year", "未知"),
                    "competition": meta.get("competition", "CUMCM"),
                    "source_path": meta.get("source_path", ""),
                    "language": meta.get("language", "zh"),
                    "heading_path": meta.get("heading_path", ""),
                    "anchor_type": meta.get("anchor_type", ""),
                    "priority": meta.get("priority", 99),
                    "chunk_index": meta.get("chunk_index", -1),
                })
        _LEXICAL_CACHE["count"] = count
        _LEXICAL_CACHE["rows"] = rows
        return rows


def _lexical_search(question: str, n: int, collection=None) -> list[dict]:
    """Filename/heading/body lexical recall used alongside vector search."""
    terms = _query_terms(question)
    if not terms:
        return []

    scored = []
    for row in _get_lexical_rows(collection):
        filename = str(row.get("filename", "")).lower()
        heading = str(row.get("heading_path", "")).lower()
        text = str(row.get("text", "")).lower()
        matched = 0
        strength = 0.0
        for term in terms:
            term_weight = 1.0 + min(len(term), 8) / 8
            if term in filename:
                matched += 1
                strength += 4.0 * term_weight
            elif term in heading:
                matched += 1
                strength += 2.5 * term_weight
            elif term in text:
                matched += 1
                strength += 1.0 * term_weight
        if not matched:
            continue

        # Exploratory queries are intentionally OR-like: a paper can be a useful
        # analogy by matching one concept family without matching the target
        # domain itself. Saturate after several matches instead of dividing by
        # every expanded term.
        coverage = 1.0 - math.exp(-matched / 1.5)
        density = min(1.0, strength / max(4.0, matched * 4.0))
        lexical_score = min(1.0, 0.62 * coverage + 0.38 * density)
        if matched == 1 and len(terms) >= 4:
            longest_hit = max(
                (len(term) for term in terms if term in filename or term in heading or term in text),
                default=0,
            )
            lexical_score = min(lexical_score, 0.62 if longest_hit >= 4 else 0.55)

        # Suppress data-only table chunks unless their title/heading matches.
        table_chars = len(re.findall(r'[|│\-+=\u2500-\u257f]', text[:600]))
        language_chars = len(re.findall(r'[a-z\u4e00-\u9fff]', text[:600]))
        filename_matches = sum(t in filename for t in terms)
        filename_hit = filename_matches > 0
        title_hit = filename_hit or any(t in heading for t in terms)
        if not title_hit and table_chars > max(30, language_chars * 0.5):
            lexical_score *= 0.55

        candidate = dict(row)
        candidate["_lexical_score"] = round(lexical_score, 4)
        candidate["_lexical_matches"] = matched
        candidate["_lexical_filename_hit"] = filename_hit
        candidate["_lexical_filename_matches"] = filename_matches
        candidate["_lexical_title_hit"] = title_hit
        candidate["_lexical_term_count"] = len(terms)
        scored.append(candidate)

    scored.sort(
        key=lambda item: (item.get("_lexical_score", 0), item.get("_lexical_matches", 0)),
        reverse=True,
    )
    diverse, per_file = [], {}
    for row in scored:
        filename = str(row.get("filename", ""))
        if per_file.get(filename, 0) >= 3:
            continue
        diverse.append(row)
        per_file[filename] = per_file.get(filename, 0) + 1
        if len(diverse) >= n:
            break
    return diverse


# ═══════════════════════════════════════
# 检索
# ═══════════════════════════════════════

def search_vector(question: str, n: int = SEARCH_TOP_K) -> list[dict]:
    """
    向量检索 Top-N 最相关的论文 Chunk（供诊断及融合召回使用）。

    参数:
      question: 用户问题文本
      n: 返回结果数

    返回: [{text, filename, year, heading_path, anchor_type, priority, chunk_index, score}, ...]
      score 为距离值 (cosine 距离, 越小越相关)
    """
    # 向量化提问
    vec = _get_embedding(question)
    if not vec:
        print("[ERROR] 问题向量化失败，请确认 Ollama 服务已启动。")
        return []

    # ChromaDB 检索
    try:
        collection = _get_chroma_collection()
        if collection.count() == 0:
            print("[ERROR] 向量库为空，请先运行 [12] 构建 RAG 索引。")
            return []

        results = collection.query(
            query_embeddings=[vec],
            n_results=n,
            include=["documents", "metadatas", "distances"]
        )
    except Exception as e:
        print(f"[ERROR] ChromaDB 检索失败: {e}")
        return []

    # 整理结果
    chunks = []
    if results.get("ids") and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            doc = results["documents"][0][i] if results.get("documents") else ""
            meta = results["metadatas"][0][i] if results.get("metadatas") else {}
            dist = results["distances"][0][i] if results.get("distances") else 0.0

            chunks.append({
                "_chunk_id": results["ids"][0][i],
                "text": doc,
                "filename": meta.get("filename", "未知"),
                "year": meta.get("year", "未知"),
                "competition": meta.get("competition", "CUMCM"),
                "source_path": meta.get("source_path", ""),
                "language": meta.get("language", "zh"),
                "heading_path": meta.get("heading_path", ""),
                "anchor_type": meta.get("anchor_type", ""),
                "priority": meta.get("priority", 99),
                "chunk_index": meta.get("chunk_index", -1),
                "score": round(1.0 - dist, 4) if dist is not None else 0.0,
                "_vector_score": round(1.0 - dist, 4) if dist is not None else 0.0,
            })

    return chunks


def _candidate_key(chunk: dict) -> str:
    return str(chunk.get("_chunk_id") or (
        f"{chunk.get('year', '')}|{chunk.get('filename', '')}|"
        f"{chunk.get('chunk_index', '')}|{chunk.get('heading_path', '')}"
    ))


def _source_family(filename: str) -> str:
    stem = re.sub(r'\.md$', '', str(filename), flags=re.IGNORECASE).strip().lower()
    stem = re.sub(r'(?:_v\d+|\s*[（(]\d+[）)])$', '', stem).strip()
    return re.sub(r'\s+', '', stem)


def _fuse_results(vector_rows: list[dict], lexical_rows: list[dict],
                  n: int, rrf_k: int = 60, query: str | None = None) -> list[dict]:
    """Fuse vector and lexical rankings using weighted reciprocal-rank fusion."""
    merged = {}
    vector_rank = {}
    lexical_rank = {}

    for rank, row in enumerate(vector_rows, 1):
        key = _candidate_key(row)
        merged[key] = dict(row)
        vector_rank[key] = rank
    for rank, row in enumerate(lexical_rows, 1):
        key = _candidate_key(row)
        if key in merged:
            merged[key].update({
                "_lexical_score": row.get("_lexical_score", 0),
                "_lexical_matches": row.get("_lexical_matches", 0),
                "_lexical_filename_hit": row.get("_lexical_filename_hit", False),
                "_lexical_filename_matches": row.get("_lexical_filename_matches", 0),
                "_lexical_title_hit": row.get("_lexical_title_hit", False),
                "_lexical_term_count": row.get("_lexical_term_count", 0),
            })
        else:
            merged[key] = dict(row)
        lexical_rank[key] = rank

    query_terms = _query_terms(query or "")
    strong_filename_signal = any(
        bool(row.get("_lexical_filename_hit", False))
        and int(row.get("_lexical_filename_matches", 0) or 0)
        / max(1, int(row.get("_lexical_term_count", 0) or 0)) >= 0.6
        for row in lexical_rows[:5]
    )
    semantic_query = (
        bool(query)
        and (len(query_terms) >= 8 or len(query or "") >= 120)
        and not strong_filename_signal
    )
    vector_weight = 0.90 if semantic_query else 0.45
    lexical_weight_rrf = 1.0 - vector_weight
    max_rrf = 1.0 / (rrf_k + 1)
    fused = []
    for key, row in merged.items():
        rrf = 0.0
        sources = []
        if key in vector_rank:
            rrf += vector_weight / (rrf_k + vector_rank[key])
            sources.append("vector")
        if key in lexical_rank:
            rrf += lexical_weight_rrf / (rrf_k + lexical_rank[key])
            sources.append("lexical")
        rrf_score = rrf / max_rrf if max_rrf else 0.0
        vector_score = float(row.get("_vector_score", row.get("score", 0)) or 0)
        lexical_score = float(row.get("_lexical_score", 0) or 0)

        # Preserve semantic vector leaders for long exploratory English queries:
        # generic OR-style lexical matches must not evict a vector rank-1 hit.
        # Filename/heading hits retain a stronger lexical path for paper IDs.
        if key in vector_rank and key in lexical_rank:
            quality_score = 0.52 * vector_score + 0.30 * lexical_score
        elif key in vector_rank:
            quality_score = 0.72 * vector_score
        else:
            filename_hit = bool(row.get("_lexical_filename_hit", False))
            title_hit = bool(row.get("_lexical_title_hit", False))
            term_count = int(row.get("_lexical_term_count", 0) or 0)
            lexical_weight = 0.82 if filename_hit else (0.72 if title_hit else (0.52 if term_count >= 8 else 0.65))
            quality_score = lexical_weight * lexical_score
        fusion_score = max(rrf_score, quality_score)
        row["_rrf_score"] = round(rrf_score, 4)
        row["_retrieval_sources"] = sources
        row["score"] = round(min(1.0, fusion_score), 4)
        fused.append(row)

    fused.sort(
        key=lambda row: (
            row.get("score", 0),
            len(row.get("_retrieval_sources", [])),
            row.get("_lexical_score", 0),
        ),
        reverse=True,
    )
    # Prevent one long paper from monopolizing the result window. Fill from
    # overflow only when the corpus does not contain enough distinct sources.
    diverse, overflow = [], []
    per_file = {}
    for row in fused:
        filename = _source_family(row.get("filename", ""))
        if per_file.get(filename, 0) < 2:
            diverse.append(row)
            per_file[filename] = per_file.get(filename, 0) + 1
        else:
            overflow.append(row)
        if len(diverse) >= n:
            return diverse[:n]
    diverse.extend(overflow[:max(0, n - len(diverse))])
    return diverse[:n]


def search(question: str, n: int = SEARCH_TOP_K) -> list[dict]:
    """Hybrid retrieval: vector candidates ∪ lexical candidates, fused by RRF."""
    if not question or not question.strip():
        return []
    collection = _get_chroma_collection()
    candidate_n = max(20, n * 4)
    vector_rows = search_vector(question, n=candidate_n)
    lexical_rows = _lexical_search(question, n=candidate_n, collection=collection)
    return _fuse_results(vector_rows, lexical_rows, n=n, query=question)


# ═══════════════════════════════════════
# System Prompt 组装
# ═══════════════════════════════════════

def build_system_prompt(chunks: list[dict]) -> str:
    """
    将检索到的论文片段组装为 System Prompt 中的背景知识。

    参数:
      chunks: search() 返回的结果列表

    返回: 完整的 System Prompt 字符串
    """
    # 基础角色声明
    prompt_parts = [
        "你是一个全国大学生数学建模竞赛（CUMCM）的知识助手。",
        "请严格基于以下【背景知识】用中文回答问题，禁止编造或使用训练数据中的记忆。",
        "若背景知识不足以回答，请明确说明「根据现有论文资料，暂无法回答该问题」。",
        "在回答中引用具体模型或方法时，请注明来自哪篇论文。",
        "",
        "——— 【背景知识】 ———",
    ]

    for i, chunk in enumerate(chunks, 1):
        year = chunk.get("year", "?")
        filename = chunk.get("filename", "未知")
        heading = chunk.get("heading_path", "")
        header = f"[来源 {i}] {filename} ({year}年)"
        if heading:
            header += f" | 章节: {heading}"

        prompt_parts.append(f"\n{header}\n{chunk['text']}")

    prompt_parts.append(f"\n\n(以上共 {len(chunks)} 条背景知识片段)")

    return "\n".join(prompt_parts)


# ═══════════════════════════════════════
# DeepSeek 流式聊天 (纯 urllib, SSE 解析)
# ═══════════════════════════════════════

def chat_deepseek_stream(messages: list[dict]) -> str:
    """
    使用 urllib.request 流式调用 DeepSeek API, 逐字打印回复。

    参数:
      messages: [{"role": "system"|"user"|"assistant", "content": str}, ...]

    返回: 完整的助手回复文本
    """
    payload = json.dumps({
        "model": DEEPSEEK_MODEL,
        "messages": messages,
        "stream": True,
        "temperature": 0.3,
        "max_tokens": 2048
    }).encode("utf-8")

    req = urllib.request.Request(
        DEEPSEEK_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_KEY}"
        }
    )

    full_text = ""

    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            # 逐行读取 SSE 流
            buffer = b""
            while True:
                chunk = resp.read(1)  # 逐字节读取, 确保流式及时
                if not chunk:
                    break

                buffer += chunk

                # 寻找完整的 SSE 行 (以 \n 结尾)
                if chunk == b"\n":
                    line = buffer.decode("utf-8", errors="replace").strip()
                    buffer = b""

                    if not line or not line.startswith("data: "):
                        continue

                    data_str = line[6:]  # 去掉 "data: " 前缀

                    if data_str == "[DONE]":
                        break

                    try:
                        obj = json.loads(data_str)
                        choices = obj.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta", {})
                            content = delta.get("content", "")
                            if content:
                                sys.stdout.write(content)
                                sys.stdout.flush()
                                full_text += content
                    except json.JSONDecodeError:
                        pass  # 跳过非 JSON 行 (注释/心跳等)

    except urllib.error.HTTPError as e:
        status = e.code
        if status == 401:
            print("\n\n[ERROR] DeepSeek API Key 无效 (401), 请检查 .env 中的 DEEPSEEK_KEY。")
        elif status == 429:
            print("\n\n[wait] API 请求过于频繁 (429), 请稍后再试。")
        elif status == 402:
            print("\n\n[balance] DeepSeek 账户余额不足 (402), 请充值。")
        else:
            print(f"\n\n[ERROR] DeepSeek API 错误 (HTTP {status}): {e}")
        return full_text

    except urllib.error.URLError as e:
        print(f"\n\n[ERROR] 网络连接失败: {e}")
        return full_text

    except KeyboardInterrupt:
        print("\n\n[stop] 生成已中断。")
        return full_text

    except Exception as e:
        print(f"\n\n[ERROR] 聊天异常: {e}")
        return full_text

    return full_text


# ═══════════════════════════════════════
# 来源追溯
# ═══════════════════════════════════════

def format_sources(chunks: list[dict]) -> str:
    """
    格式化检索来源引用, 在回答末尾附加。

    参数:
      chunks: search() 返回的结果列表

    返回: 格式化后的来源字符串
    """
    if not chunks:
        return ""

    lines = ["", "[Ref] 【参考来源】"]

    seen = set()
    index = 1
    for chunk in chunks:
        key = f"{chunk['year']}_{chunk['filename']}_{chunk['heading_path']}"
        if key in seen:
            continue
        seen.add(key)

        year = chunk.get("year", "?")
        filename = chunk.get("filename", "未知")
        heading = chunk.get("heading_path", "")
        anchor = chunk.get("anchor_type", "")

        # 去掉文件扩展名用于显示
        display_name = filename.replace(".md", "")

        type_tag = ""
        if anchor == "abstract":
            type_tag = " [摘要]"

        line = f"{index}. [{year}年] {display_name}{type_tag}"
        if heading and heading != "正文":
            line += f"\n   章节: {heading}"
        lines.append(line)
        index += 1

    return "\n".join(lines)


# ═══════════════════════════════════════
# 环境检测
# ═══════════════════════════════════════

def check_environment() -> bool:
    """
    启动前环境检测: DeepSeek Key, ChromaDB 数据, Ollama 连通性。

    返回: True 表示所有条件满足, False 表示存在阻塞问题
    """
    print("\n[search] 检测运行环境...")

    all_ok = True

    # 1. DeepSeek Key
    if not DEEPSEEK_KEY:
        print("[ERROR] 未配置 DEEPSEEK_KEY, 请在 .env 文件中设置。")
        print("   模板: DEEPSEEK_KEY=sk-xxxxxxxxxxxxxxxx")
        all_ok = False
    else:
        print(f"[OK] DeepSeek Key: {DEEPSEEK_KEY[:8]}...{DEEPSEEK_KEY[-4:]}")

    # 2. ChromaDB 是否有数据
    try:
        collection = _get_chroma_collection()
        count = collection.count()
        if count == 0:
            print("[ERROR] 向量库为空, 请先运行 [12] 构建 RAG 索引。")
            all_ok = False
        else:
            print(f"[OK] ChromaDB: {count} 个 Chunk 已就绪")
    except ImportError:
        print("[ERROR] 未安装 chromadb, 请执行: pip install chromadb")
        all_ok = False
    except Exception as e:
        print(f"[ERROR] ChromaDB 访问失败: {e}")
        all_ok = False

    # 3. Ollama 连通性
    try:
        req = urllib.request.Request(f"{OLLAMA_BASE}/api/tags")
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            if any(EMBED_MODEL in m for m in models):
                print(f"[OK] Ollama ({EMBED_MODEL}) 已就绪")
            else:
                print(f"[ERROR] 模型 {EMBED_MODEL} 未找到")
                print(f"   请执行: ollama pull {EMBED_MODEL}")
                all_ok = False
    except Exception:
        print("[ERROR] Ollama 服务未启动, 请先运行: ollama serve")
        all_ok = False

    if not all_ok:
        print("\n[WARN] 请解决以上问题后重试。")
    else:
        print("[OK] 环境检测通过\n")

    return all_ok


# ═══════════════════════════════════════
# 多轮对话主循环
# ═══════════════════════════════════════

def interactive_chat():
    """
    终端多轮对话主循环。

    维护 messages 列表, 每轮重新检索 Top-5 Chunk 并刷新 System Prompt。
    支持特殊指令: /clear, /exit, /rebuild
    """
    print("\n" + "=" * 60)
    print("   [Chat] 国赛知识问答引擎 (RAG Chatbot)")
    print("=" * 60)
    print("   Powered by: DeepSeek API + Ollama Embedding + ChromaDB")
    print("   输入 /clear 清空历史 | /exit 退出 | /rebuild 重建索引")
    print("=" * 60 + "\n")

    # 初始 System Prompt (每轮动态替换内容)
    base_system = (
        "你是一个全国大学生数学建模竞赛（CUMCM）的知识助手。"
        "请严格基于以下【背景知识】用中文回答问题，禁止编造或使用训练数据中的记忆。"
        "若背景知识不足以回答，请明确说明「根据现有论文资料，暂无法回答该问题」。"
        "在回答中引用具体模型或方法时，请注明来自哪篇论文。"
    )

    # 对话历史
    messages = [{"role": "system", "content": base_system}]

    # 上一轮的检索结果 (用于 / 指令清空前保持)
    last_chunks = []

    while True:
        try:
            user_input = input("\n[User] 你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Bye] 再见！")
            break

        if not user_input:
            continue

        # ── 特殊指令处理 ──
        if user_input.lower() in ("/exit", "exit"):
            print("[Bye] 再见！")
            break

        if user_input == "/clear":
            messages = [{"role": "system", "content": base_system}]
            last_chunks = []
            print("[Clear] 对话历史已清空。")
            continue

        if user_input == "/rebuild":
            print("[Rebuild] 正在触发全量索引重建...")
            try:
                from RAG_Indexer import build_index
                build_index(full_rebuild=True)
                print("[OK] 索引重建完成。")
            except Exception as e:
                print(f"[ERROR] 重建失败: {e}")
            continue

        # ── 正常问答流程 ──
        # Step 1: 检索
        print("[search] 检索中...", end=" ")
        chunks = search(user_input, n=SEARCH_TOP_K)
        last_chunks = chunks

        if not chunks:
            print("未找到相关论文片段。")
            continue

        # 按相似度排序 (高到低)
        chunks.sort(key=lambda c: c.get("score", 0), reverse=True)
        print(f"命中 {len(chunks)} 个片段 (Top-1: {chunks[0]['filename'][:40]}... 相似度 {chunks[0]['score']:.2%})")

        # Step 2: 组装 System Prompt
        system_content = build_system_prompt(chunks)
        messages[0] = {"role": "system", "content": system_content}

        # Step 3: 追加用户消息
        messages.append({"role": "user", "content": user_input})

        # Step 4: 修剪历史 (保留最近 N 轮 + system)
        if len(messages) > MAX_HISTORY_ROUNDS * 2 + 1:
            # 始终保留 system prompt
            recent = messages[-(MAX_HISTORY_ROUNDS * 2):]
            messages = [messages[0]] + recent

        # Step 5: 流式生成回答
        print("\n[AI] 助手: ", end="", flush=True)
        answer = chat_deepseek_stream(messages)
        print()  # 换行

        # Step 6: 追加助手回复到历史
        if answer.strip():
            messages.append({"role": "assistant", "content": answer})

        # Step 7: 打印来源追溯
        if chunks:
            sources = format_sources(chunks)
            print(sources)


# ═══════════════════════════════════════
# CLI 入口
# ═══════════════════════════════════════

if __name__ == "__main__":
    if check_environment():
        interactive_chat()
