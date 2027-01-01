import re, json, time, urllib.request, sys
from pathlib import Path
from collections import defaultdict

from config import BASE_DIR, DB_DIR, GRAPH_JSON, EMBED_API, EMBED_MODEL
from graph_io import load_graph, GraphCorruptError

# DeepSeek API (OpenAI 兼容)
from config import DEEPSEEK_KEY
DEEPSEEK_URL = "https://api.deepseek.com/v1/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"

EMBED_TIMEOUT = 120
ABSTRACT_MAX_CHARS = 2000
ALIGN_THRESHOLD = 0.25

# ============================================================
# 工具函数
# ============================================================

def normalize(text):
    t = re.sub(r'[\u201c\u201d\u2018\u2019""]', '', text)
    return re.sub(r'\s+', ' ', t).strip()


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
            ab = m.group(1).strip()
            if len(ab) >= 30:
                return normalize(ab)[:ABSTRACT_MAX_CHARS]
    lines = content.split('\n')
    start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('#'):
            start = i + 1
        else:
            break
    body = '\n'.join(lines[start:]).strip()
    return normalize(body)[:ABSTRACT_MAX_CHARS]


def get_embedding(text, cache):
    if not text or not text.strip():
        return None
    if text in cache:
        return cache[text]
    payload = json.dumps({"model": EMBED_MODEL, "prompt": text}).encode("utf-8")
    try:
        req = urllib.request.Request(EMBED_API, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=EMBED_TIMEOUT) as resp:
            vec = json.loads(resp.read().decode("utf-8")).get("embedding")
            if vec:
                cache[text] = vec
                cache["__embeds__"] = cache.get("__embeds__", 0) + 1
                return vec
    except Exception:
        pass
    return None


def cosine(v1, v2):
    if not v1 or not v2:
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = sum(a * a for a in v1) ** 0.5
    n2 = sum(b * b for b in v2) ** 0.5
    return dot / (n1 * n2) if n1 and n2 else 0.0


# ============================================================
# DeepSeek 智能判定
# ============================================================

def deepseek_chat(prompt, max_tokens=200):
    payload = json.dumps({
        "model": DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.1,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    try:
        req = urllib.request.Request(DEEPSEEK_URL, data=payload, headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {DEEPSEEK_KEY}"
        })
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode("utf-8"))
            return result["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"     ⚠️ DeepSeek 调用失败: {e}")
        return None


def llm_classify_file(content_head):
    """让 DeepSeek 判定文件是赛题还是论文，并提取题号"""
    prompt = f"""分析以下数学建模竞赛文件的开头内容，用 JSON 格式回答：
{{
  "type": "problem_statement" 或 "paper",
  "problem_label": "A/B/C/D/E 或 null",
  "reason": "一句话说明判断依据"
}}

文件内容：
{content_head[:1500]}
"""
    resp = deepseek_chat(prompt, max_tokens=200)
    if not resp:
        return None
    try:
        resp = re.sub(r'```\w*\n?|```', '', resp)
        return json.loads(resp)
    except json.JSONDecodeError:
        m_type = re.search(r'"type":\s*"(\w+)"', resp)
        m_label = re.search(r'"problem_label":\s*"([A-E]|null)"', resp)
        if m_type:
            return {
                "type": m_type.group(1),
                "problem_label": m_label.group(1) if m_label else None,
                "reason": resp
            }
    return None


def llm_verify_paper_belongs(paper_ab, cluster_label, cluster_theme, problem_ab=""):
    """让 DeepSeek 判定论文是否属于指定赛题簇"""
    prompt = f"""你是一个数学建模竞赛论文评审专家。请判断以下论文是否属于给定赛题。

赛题题号/主题: {cluster_label}题 - {cluster_theme}

赛题内容参考:
{problem_ab[:500] if problem_ab else "(无)"}

论文摘要:
{paper_ab[:1000]}

只回答 YES 或 NO。YES 表示论文内容与该赛题相关，NO 表示无关。"""
    resp = deepseek_chat(prompt, max_tokens=5)
    if not resp:
        return None
    return "YES" in resp.upper()


# ============================================================
# 主流程
# ============================================================

def main(fix_mode=False):
    print("=" * 60)
    print("  深度事实核对 v2 (Embedding + DeepSeek 双引擎)")
    print("=" * 60)
    if fix_mode:
        print("  ⚙️  自动修复模式已启用")
    print()

    try:
        graph = load_graph()
    except GraphCorruptError as e:
        print(f"  ❌ {e}")
        return

    embed_cache = {}
    ds_calls = 0
    findings = {"A": [], "B": [], "C": [], "D": [], "fixed": []}

    # ════════════════════════════════════════
    # 核对A: 赛题文件内容验证 (DeepSeek增强)
    # ════════════════════════════════════════
    print("--- 核对A: 赛题文件题号验证 ---")
    if not DB_DIR.exists():
        print("⚠️ 未找到本地 Database/ 目录，跳过核对。")
        return findings
    for yd in sorted(DB_DIR.iterdir()):
        if not yd.is_dir():
            continue
        year = yd.name
        for f in sorted(yd.glob("*赛题*.md")):
            content = f.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r'([A-E])\s*题', content[:500])
            fn_match = re.search(r'_([A-E])_赛题', f.stem)
            fn_label = fn_match.group(1) if fn_match else "?"

            if m:
                content_label = m.group(1)
            else:
                # 正则失败 → 调用 DeepSeek 判定
                ds_calls += 1
                result = llm_classify_file(content)
                if result and result.get("problem_label"):
                    content_label = result["problem_label"]
                    print(f"  🤖 [{year}] {f.name} → DeepSeek判定: {result['problem_label']}题 ({result['type']})")
                else:
                    content_label = None

            if content_label is None:
                findings["A"].append(f"[{year}] {f.name} → 无法判定题号（正则+LLM均失败）")
                continue

            if content_label != fn_label:
                msg = (f"[{year}] {f.name} → 内容【{content_label}题】≠ 文件名【{fn_label}题】")

                # 自动修复: 若内容声明题号明确，且目标文件不存在，则重命名
                if fix_mode and content_label and fn_label != "?":
                    new_name = f"{year}_{content_label}_赛题.md"
                    new_path = f.parent / new_name
                    if not new_path.exists() or new_path == f:
                        old_name = f.name
                        f.rename(new_path)
                        findings["fixed"].append(f"[{year}] {old_name} → 已重命名为 {new_name}")
                        continue

                findings["A"].append(msg)
            else:
                print(f"  ✓ [{year}] {f.name} → {content_label}题 一致")

    for fi in findings["A"]:
        print(f"  ❌ {fi}")
    if not findings["A"]:
        print("  全部赛题文件通过。")

    # ════════════════════════════════════════
    # 核对B: 论文↔赛题语义对齐 (Embedding)
    # ════════════════════════════════════════
    print("\n--- 核对B: 论文-赛题语义对齐 (Embedding) ---")
    problem_embeddings = {}
    for yd in sorted(DB_DIR.iterdir()):
        if not yd.is_dir():
            continue
        year = yd.name
        problem_embeddings[year] = {}
        for f in yd.glob("*赛题*.md"):
            label_match = re.search(r'_([A-E])_赛题', f.stem)
            if not label_match:
                continue
            label = label_match.group(1)
            if f.stem not in embed_cache:
                content = f.read_text(encoding="utf-8", errors="ignore")
                ab = extract_abstract(content)
                if ab:
                    get_embedding(ab, embed_cache)
                    problem_embeddings[year][label] = ab

    for year in sorted(graph.keys()):
        year_dir = DB_DIR / year
        if not year_dir.exists():
            continue
        for label, data in graph[year].items():
            if len(label) > 1 or not label.isalpha() or not isinstance(data, dict):
                continue
            if label not in problem_embeddings.get(year, {}):
                continue
            prob_ab = problem_embeddings[year][label]
            prob_vec = embed_cache.get(prob_ab)
            if not prob_vec:
                continue

            for paper_title in data.get("papers", []):
                clean_pt = "".join(c for c in paper_title if c.isalnum())
                found_file = None
                for md in year_dir.glob("*.md"):
                    if "赛题" in md.name:
                        continue
                    cm = "".join(c for c in md.stem if c.isalnum())
                    if clean_pt in cm or cm in clean_pt:
                        found_file = md
                        break
                if not found_file:
                    continue

                try:
                    paper_content = found_file.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                paper_ab = extract_abstract(paper_content)
                if not paper_ab:
                    continue
                paper_vec = get_embedding(paper_ab, embed_cache)
                if not paper_vec:
                    continue

                sim = cosine(prob_vec, paper_vec)

                best_other = 0.0
                best_other_label = ""
                for ol, op_ab in problem_embeddings.get(year, {}).items():
                    if ol == label:
                        continue
                    ov = embed_cache.get(op_ab)
                    if not ov:
                        continue
                    os = cosine(paper_vec, ov)
                    if os > best_other:
                        best_other = os
                        best_other_label = ol

                if sim < ALIGN_THRESHOLD and best_other > sim + 0.1:
                    findings["B"].append(
                        f"[{year}] {found_file.name} → 与{label}题 cos={sim:.2f}, "
                        f"但与{best_other_label}题 cos={best_other:.2f}"
                    )

    for fi in findings["B"]:
        print(f"  ⚠️  {fi}")
    if not findings["B"]:
        print("  全部论文与其赛题语义一致。")

    # ════════════════════════════════════════
    # 核对C: 命名残留 & 引号双份
    # ════════════════════════════════════════
    print("\n--- 核对C: 命名残留 & 引号双份 ---")
    seen_stems = defaultdict(list)

    for yd in sorted(DB_DIR.iterdir()):
        if not yd.is_dir():
            continue
        year = yd.name
        for f in yd.glob("*.md"):
            if "赛题" in f.name:
                continue

            if re.match(r'^\d{4}_\d{4}_\d{4}_', f.name):
                findings["C"].append(f"[{year}] {f.name} → 残留三重年份前缀")
                if fix_mode:
                    clean_name = re.sub(r'^\d{4}(?:_\d{4}_[A-Z])?_', '', f.stem)
                    new_name = f"{year}_{clean_name}.md"
                    new_path = f.parent / new_name
                    c = 1
                    while new_path.exists() and new_path != f:
                        new_path = f.parent / f"{year}_{clean_name}_v{c}.md"
                        c += 1
                    if new_path != f:
                        f.rename(new_path)
                        findings["fixed"].append(f"[{year}] {f.name} → {new_path.name}")

            # 检测元数据污染文件名（指导教师/学校/备注等非标题内容）
            if re.search(r'指导教师|备注$|国防科技|^\d{4}-\d{1,2}-\d{1,2}', f.stem):
                try:
                    c = f.read_text(encoding="utf-8", errors="ignore")
                    m = re.search(r'^#\s*(.+)', c, re.MULTILINE)
                    h1 = m.group(1).strip()[:60] if m else "?"
                except:
                    h1 = "?"
                findings["C"].append(f"[{year}] {f.name} → 文件名含元数据，H1标题: {h1}")

            norm_stem = normalize(f.stem)
            seen_stems[(year, norm_stem)].append(f.name)

    for key, names in seen_stems.items():
        if len(names) > 1:
            findings["C"].append(f"[{key[0]}] 引号双份: {' vs '.join(names)}")
            if fix_mode:
                sizes = [(n, (DB_DIR / key[0] / n).stat().st_size) for n in names]
                sizes.sort(key=lambda x: x[1], reverse=True)
                for victim_name, _ in sizes[1:]:
                    vp = DB_DIR / key[0] / victim_name
                    if vp.exists():
                        # 隔离而非永久删除：可从 Database/_deleted/{year}/ 恢复
                        q_dir = DB_DIR / "_deleted" / str(key[0])
                        q_dir.mkdir(parents=True, exist_ok=True)
                        vp.replace(q_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{victim_name}")
                        findings["fixed"].append(f"[{key[0]}] 已隔离: {victim_name}")

    for fi in findings["C"]:
        print(f"  ⚠️  {fi}")
    if not findings["C"]:
        print("  无残留问题。")

    # ════════════════════════════════════════
    # 核对D: DeepSeek 论文归属验证 (新增)
    # ════════════════════════════════════════
    print("\n--- 核对D: DeepSeek 论文归属验证 ---")
    sample_count = 0
    max_samples = 30

    for year in sorted(graph.keys()):
        year_dir = DB_DIR / year
        if not year_dir.exists():
            continue
        for label, data in graph[year].items():
            if len(label) > 1 or not label.isalpha() or not isinstance(data, dict):
                continue
            theme = data.get("theme", "")
            prob_ab = problem_embeddings.get(year, {}).get(label, "")

            for paper_title in data.get("papers", []):
                if sample_count >= max_samples:
                    break
                clean_pt = "".join(c for c in paper_title if c.isalnum())
                found_file = None
                for md in year_dir.glob("*.md"):
                    if "赛题" in md.name:
                        continue
                    cm = "".join(c for c in md.stem if c.isalnum())
                    if clean_pt in cm or cm in clean_pt:
                        found_file = md
                        break
                if not found_file:
                    continue

                try:
                    paper_content = found_file.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                paper_ab = extract_abstract(paper_content)
                if not paper_ab:
                    continue

                sample_count += 1
                ds_calls += 1
                result = llm_verify_paper_belongs(paper_ab, label, theme, prob_ab)
                if result is False:
                    findings["D"].append(
                        f"[{year}] {found_file.name} → DeepSeek认为不属于【{label}题·{theme}】"
                    )
                if sample_count <= 5:
                    verdict = "✓" if result else "✗"
                    print(f"  {verdict} [{year}/{label}] {found_file.name}")

        if sample_count >= max_samples:
            break

    for fi in findings["D"]:
        print(f"  ❌ {fi}")
    if not findings["D"]:
        print("  抽检通过，论文归属正确。")
    else:
        print(f"  (共抽检 {sample_count} 篇)")

    # ════════════════════════════════════════
    # 汇总
    # ════════════════════════════════════════
    print(f"\n{'=' * 60}")
    print(f"📋 深度核对报告")
    print(f"{'=' * 60}")
    print(f"  A(赛题验证):   {len(findings['A'])} 项")
    print(f"  B(语义对齐):   {len(findings['B'])} 项")
    print(f"  C(命名残留):   {len(findings['C'])} 项")
    print(f"  D(LLM归属):    {len(findings['D'])} 项")
    if findings["fixed"]:
        print(f"\n  ✅ 自动修复: {len(findings['fixed'])} 项")
        for f in findings["fixed"]:
            print(f"     {f}")
    total = sum(len(findings[k]) for k in ["A", "B", "C", "D"])
    print(f"\n  问题合计: {total} 项")
    print(f"  Embedding: {embed_cache.get('__embeds__', 0)} 次")
    print(f"  DeepSeek:  {ds_calls} 次")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    fix = "--fix" in sys.argv
    main(fix_mode=fix)
