import os
import re
import json
import time
from pathlib import Path
from itertools import combinations

# ==================== 配置区 ====================
from config import BASE_DIR, DB_DIR, GRAPH_JSON, EMBED_API, EMBED_MODEL
from graph_io import load_graph, save_graph, GraphCorruptError

EMBED_TIMEOUT = 120

# 预过滤：n-gram Jaccard 阈值
PRE_FILTER_THRESHOLD = 0.75

# 余弦相似度阈值（≥ 此值判定为重复）
COSINE_DUP_THRESHOLD = 0.90

# 摘要提取时取用前 N 字符
ABSTRACT_MAX_CHARS = 2000

# ====================================================


def get_bigrams(text):
    clean = re.sub(r'\s+', '', text[:3000])
    clean = re.sub(r'[\u201c\u201d\u2018\u2019""]', '', clean)
    return set(clean[i:i + 2] for i in range(len(clean) - 1))


def jaccard_similarity(set1, set2):
    if not set1 or not set2:
        return 0.0
    return len(set1 & set2) / len(set1 | set2)


def extract_abstract(content):
    patterns = [
        r'#+\s*摘\s*要\s*\n+(.*?)(?=\n#+\s|\n\*\*|\Z)',
        r'\*\*摘\s*要[：:]*\*\*\s*(.*?)(?=\n#+\s|\n\*\*|\Z)',
        r'摘\s*要[：:]\s*\n?(.*?)(?=\n#+\s|\Z)',
        r'ABSTRACT\s*\n+(.*?)(?=\n[A-Z]+\s*\n|\n#+\s|\Z)',
    ]
    for pat in patterns:
        m = re.search(pat, content, re.DOTALL | re.IGNORECASE)
        if m:
            abstract = m.group(1).strip()
            if len(abstract) >= 30:
                return abstract[:ABSTRACT_MAX_CHARS]

    lines = content.split('\n')
    start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('#'):
            start = i + 1
        else:
            break
    body = '\n'.join(lines[start:]).strip()
    return body[:ABSTRACT_MAX_CHARS]


def normalize_text(text):
    """剥离引号 + 压缩空白，使“拍照赚钱”≡拍照赚钱、空格差异归一"""
    t = re.sub(r'[\u201c\u201d\u2018\u2019""]', '', text)
    t = re.sub(r'\s+', ' ', t)
    return t.strip()


def get_embedding(text, cache):
    if not text or not text.strip():
        return None
    if text in cache:
        return cache[text]

    import urllib.request
    payload = json.dumps({
        "model": EMBED_MODEL,
        "prompt": text
    }).encode("utf-8")

    try:
        start_t = time.time()
        req = urllib.request.Request(
            EMBED_API,
            data=payload,
            headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=EMBED_TIMEOUT) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            vec = result.get("embedding")
            if vec:
                cache[text] = vec
                elapsed = time.time() - start_t
                cache["__count__"] = cache.get("__count__", 0) + 1
                print(f"     📐 #{cache['__count__']} 嵌入 ({elapsed:.1f}s): {text[:50]}...")
                return vec
    except Exception as e:
        print(f"     ⚠️ 嵌入失败 [{text[:30]}...]: {e}")
    return None


def cosine_similarity(vec1, vec2):
    dot = sum(a * b for a, b in zip(vec1, vec2))
    n1 = sum(a * a for a in vec1) ** 0.5
    n2 = sum(b * b for b in vec2) ** 0.5
    if n1 == 0 or n2 == 0:
        return 0.0
    return dot / (n1 * n2)


def remove_paper_from_graph_fuzzy(year, file_path, graph_data):
    stem = file_path.stem
    clean_stem = "".join(c for c in stem if c.isalnum())

    clusters = graph_data.get(year, {})
    for label, data in clusters.items():
        if not isinstance(data, dict) or "papers" not in data:
            continue
        for i, paper_title in enumerate(list(data["papers"])):
            clean_title = "".join(c for c in paper_title if c.isalnum())
            if clean_stem in clean_title or clean_title in clean_stem:
                removed = data["papers"].pop(i)
                return (True, label, removed)
    return (False, None, None)


def count_words(content):
    chinese = len(re.findall(r'[\u4e00-\u9fff]', content))
    english = len(re.findall(r'[a-zA-Z]+', content))
    return chinese + english


def has_structure(content):
    has_headings = len(re.findall(r'^#{1,3}\s', content, re.MULTILINE)) >= 2
    has_formulas = bool(re.search(r'\$.*?\$|\\begin\{|\\frac', content))
    has_tables = bool(re.search(r'\|.*?\|.*?\|', content)) or '表' in content[:1000]
    return sum([has_headings, has_formulas, has_tables])


def choose_survivor(c1, c2, f1, f2):
    w1 = count_words(c1)
    w2 = count_words(c2)
    s1 = has_structure(c1)
    s2 = has_structure(c2)
    if s1 > s2:
        return f1, f2
    elif s2 > s1:
        return f2, f1
    else:
        return (f1, f2) if w1 >= w2 else (f2, f1)


def validate_embed_model():
    import urllib.request
    try:
        req = urllib.request.Request("http://localhost:11434/api/tags")
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            if any(EMBED_MODEL in m for m in models):
                print(f"✅ 嵌入模型 {EMBED_MODEL} 已就绪")
                return True
            else:
                print(f"❌ 模型 {EMBED_MODEL} 未找到，可用: {[m.split(':')[0] for m in models]}")
                print(f"   请执行: ollama pull {EMBED_MODEL}")
                return False
    except Exception as e:
        print(f"❌ 无法连接 Ollama 服务: {e}")
        return False


def main(target_years=None):
    scope = f" (年份: {', '.join(target_years)})" if target_years else " (全库)"
    print(f"====== ✂️ 语义去重{scope} ======")
    print(f"嵌入模型: {EMBED_MODEL} | 预过滤: {PRE_FILTER_THRESHOLD} | 余弦阈值: {COSINE_DUP_THRESHOLD}\n")

    if not GRAPH_JSON.exists():
        print("❌ 找不到图谱文件")
        return

    if not validate_embed_model():
        return

    try:
        graph_data = load_graph()
    except GraphCorruptError as e:
        print(f"❌ {e}")
        return

    total_deleted = 0
    graph_modified = False
    embed_cache = {}       # text -> vector, 跨年份复用
    total_embed_calls = 0

    for year_dir in sorted(DB_DIR.iterdir()):
        if not year_dir.is_dir():
            continue

        year = year_dir.name
        if target_years and year not in target_years:
            continue
        md_files = list(year_dir.glob("*.md"))
        paper_files = [f for f in md_files if "赛题" not in f.name]

        if len(paper_files) < 2:
            continue

        print(f"\n🔍 {year} 年 ({len(paper_files)} 篇论文)...")

        # 阶段1: 读取全文 + 提取摘要 + 预计算 n-gram 指纹（轻量操作）
        fingerprints = {}
        abstracts = {}
        contents = {}
        for f in paper_files:
            try:
                content = f.read_text(encoding="utf-8")
                contents[f] = content
                fingerprints[f] = get_bigrams(content)
                abstracts[f] = extract_abstract(content)
            except Exception:
                pass

        # 阶段2: 两两比较（嵌入向量按需延迟生成）
        pairs = list(combinations(paper_files, 2))
        pairs_checked = 0
        for f1, f2 in pairs:
            if not f1.exists() or not f2.exists():
                continue

            set1 = fingerprints.get(f1)
            set2 = fingerprints.get(f2)
            if not set1 or not set2:
                continue

            sim = jaccard_similarity(set1, set2)
            if sim < PRE_FILTER_THRESHOLD:
                continue

            pairs_checked += 1
            print(f"\n  📊 {f1.name}  vs  {f2.name}")
            print(f"     文本指纹: {sim * 100:.1f}%")

            # 语义判定：先做引号归一化 + 摘要文本完全匹配检测
            ab1 = abstracts.get(f1, "")
            ab2 = abstracts.get(f2, "")
            ab1_norm = normalize_text(ab1)
            ab2_norm = normalize_text(ab2)

            is_duplicate = False

            # 改进1: 摘要归一化后逐字相同 → 直接判定重复，免去嵌入调用
            if ab1_norm and ab2_norm and ab1_norm == ab2_norm:
                is_duplicate = True
                print(f"     🔍 摘要100%匹配（归一化后）→ 判定重复")
            else:
                # 改进2: 用归一化文本获取嵌入（“拍照赚钱”= 拍照赚钱 共享向量）
                vec1 = get_embedding(ab1_norm, embed_cache)
                vec2 = get_embedding(ab2_norm, embed_cache)

                if not vec1 or not vec2:
                    print(f"     ⚠️ 嵌入缺失，跳过")
                    continue

                cos = cosine_similarity(vec1, vec2)
                print(f"     余弦相似度: {cos * 100:.1f}%")

                if cos < COSINE_DUP_THRESHOLD:
                    print(f"     ✅ 语义不同，保留两者")
                    continue
                else:
                    is_duplicate = True

            if not is_duplicate:
                continue

            # 判定为重复
            print(f"     🚨 语义判定: 重复论文！")
            c1 = contents.get(f1, "")
            c2 = contents.get(f2, "")
            survivor, victim = choose_survivor(c1, c2, f1, f2)

            print(f"     📌 保留: {survivor.name} (体量/格式更优)")
            print(f"     🗑️  删除: {victim.name}")

            try:
                # 隔离而非永久删除：误判可从 Database/_deleted/{year}/ 恢复
                q_dir = DB_DIR / "_deleted" / str(year)
                q_dir.mkdir(parents=True, exist_ok=True)
                victim.replace(q_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{victim.name}")
                total_deleted += 1

                ok, cluster_label, removed_title = remove_paper_from_graph_fuzzy(
                    year, victim, graph_data
                )
                if ok:
                    print(f"     📝 图谱 [{cluster_label}] 已同步摘除")
                    graph_modified = True
                else:
                    print(f"     ⚠️ 图谱中未找到对应记录")
            except Exception as e:
                print(f"     ❌ 删除失败: {e}")

        if pairs_checked > 0:
            print(f"  → 预过滤命中 {pairs_checked} 对")

    if graph_modified:
        print("\n====== 💾 保存图谱 ======")
        save_graph(graph_data)
        print("✅ 图谱已同步更新。")

    print(f"\n{'=' * 50}")
    print(f"🎉 去重完成！")
    print(f"   删除重复论文: {total_deleted} 篇")
    print(f"   嵌入生成调用: {embed_cache.get('__count__', 0)} 次")
    print(f"{'=' * 50}")


if __name__ == "__main__":
    import sys
    years = None
    if "--year" in sys.argv:
        idx = sys.argv.index("--year")
        if idx + 1 < len(sys.argv):
            years = sys.argv[idx + 1].split(",")
    main(target_years=years)
