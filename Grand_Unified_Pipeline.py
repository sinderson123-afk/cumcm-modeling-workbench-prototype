import argparse, base64, os, re, csv, json, time, shutil, hashlib, urllib.request, sys
from pathlib import Path
from collections import defaultdict
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from config import (
    BASE_DIR, INBOX_DIR, DB_DIR, CSV_INDEX, CLUSTER_JSON, GRAPH_JSON,
    EMBED_API, EMBED_MODEL, EMBED_CACHE_FILE, LOCAL_OPENAI_BASE,
    LOCAL_OPENAI_KEY, PIPELINE_TEXT_MODEL, PIPELINE_VISION_MODEL,
)
from graph_io import load_graph, save_graph, GraphCorruptError

INBOX_DIR = str(INBOX_DIR)
DATABASE_DIR = str(DB_DIR)
CSV_INDEX_PATH = str(CSV_INDEX)
CLUSTER_JSON_PATH = str(CLUSTER_JSON)
MAX_VLM_WORKERS = 2

# OpenAI-compatible local service for content analysis and PDF vision OCR.
CHAT_COMPLETIONS_URL = f"{LOCAL_OPENAI_BASE}/chat/completions"
DEEPSEEK_MODEL = PIPELINE_TEXT_MODEL


# ════════════════════════════════════
# 工具函数
# ════════════════════════════════════

def _openai_chat(messages, model, max_tokens=200, timeout=180):
    payload = json.dumps({
        "model": model, "messages": messages,
        "temperature": 0.1, "max_tokens": max_tokens
    }).encode("utf-8")
    req = urllib.request.Request(CHAT_COMPLETIONS_URL, data=payload, headers={
        "Content-Type": "application/json",
        "Authorization": f"Bearer {LOCAL_OPENAI_KEY}",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    content = result["choices"][0]["message"]["content"]
    if isinstance(content, list):
        content = "\n".join(
            item.get("text", "") for item in content if isinstance(item, dict)
        )
    return str(content).strip()


def deepseek(prompt, max_tokens=200):
    try:
        return _openai_chat(
            [{"role": "user", "content": prompt}],
            DEEPSEEK_MODEL,
            max_tokens=max_tokens,
            timeout=120,
        )
    except Exception as e:
        print(f"     ⚠️  本地文本模型 {DEEPSEEK_MODEL}: {e}")
        return None


def normalize(text):
    t = re.sub(r'[\u201c\u201d\u2018\u2019""]', '', text)
    return re.sub(r'\s+', ' ', t).strip()


def get_embedding(text, cache=None):
    if cache and text in cache:
        return cache[text]

    # 尝试从文件缓存读取
    file_cache = {}
    if EMBED_CACHE_FILE.exists():
        try: file_cache = json.loads(EMBED_CACHE_FILE.read_text("utf-8"))
        except: pass
    if text in file_cache:
        vec = file_cache[text]
        if cache: cache[text] = vec
        return vec

    payload = json.dumps({"model": EMBED_MODEL, "prompt": text}).encode("utf-8")
    try:
        req = urllib.request.Request(EMBED_API, data=payload,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            vec = json.loads(resp.read().decode("utf-8")).get("embedding")
            if vec:
                if cache: cache[text] = vec
                file_cache[text] = vec
                if len(file_cache) > 500:
                    import itertools
                    file_cache = dict(itertools.islice(file_cache.items(), 500))
                EMBED_CACHE_FILE.write_text(json.dumps(file_cache, ensure_ascii=False), "utf-8")
                return vec
    except Exception:
        pass
    return None


def cosine(v1, v2):
    if not v1 or not v2: return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    n1 = sum(a * a for a in v1) ** 0.5
    n2 = sum(b * b for b in v2) ** 0.5
    return dot / (n1 * n2) if n1 and n2 else 0.0


# ════════════════════════════════════
# 增强提取引擎
# ════════════════════════════════════

def detect_file_type(content, filename):
    """内容优先的类型判定。排除评阅要点/讲评等非赛题内容"""
    content_head = content[:800]

    # 强特征优先: 全国大学生数学建模竞赛题目 → 直接判定为赛题
    if re.search(r'全国大学生数学建模竞赛题目', content_head):
        m = re.search(r'(?:^|\n)\s*#{1,3}\s*([A-E])\s*题\s', content_head)
        if not m:
            m = re.search(r'CUMCM\d{4}\s*([A-E])\s*题', content_head)
        label = m.group(1) if m else None
        return "problem_statement", label

    # 排除: 评阅要点、讲评、非竞赛题目描述
    if re.search(r'评阅要点|讲评[会]?|赛题讲评|评分标准', content_head):
        return "paper", None

    # 排除: 教材/教程类内容
    if re.search(r'更多数模资讯|学习资料|精品课程|数学建模BOOM', content_head):
        return "paper", None

    # 精确匹配赛题声明: 必须是独立"A题/B题/C题"而非"本题/该题"
    m = re.search(r'[：:]\s*([A-E])\s*题\s', content_head)  # after colon
    if not m:
        m = re.search(r'(?:^|\n)\s*([A-E])\s*题\s', content_head)  # line-start
    if not m:
        m = re.search(r'CUMCM\d{4}\s*([A-E])\s*题', content_head)  # in CUMCM context
    if not m:
        m = re.search(r'([A-E])\s*题\s+\S', content_head)  # standalone with text after

    content_label = m.group(1) if m else None
    content_is_problem = bool(m)

    if content_is_problem and not re.search(r'本题|该题|第\s*\d+\s*题|D题讲评', content_head[:m.start() + 10]):
        return "problem_statement", content_label

    # 正则失败，用 LLM 判定
    prompt = f"""分析以下文件开头，返回 JSON:
{{"type": "problem_statement 或 paper", "problem_label": "A/B/C/D/E 或 null"}}
注意：评阅要点、讲评幻灯片、教材章节都应判定为 paper。

文件内容:
{content_head[:600]}"""
    resp = deepseek(prompt, 100)
    if resp:
        try:
            r = json.loads(re.sub(r'```\w*\n?|```', '', resp))
            return r.get("type", "paper"), r.get("problem_label")
        except json.JSONDecodeError:
            if "problem_statement" in resp: return "problem_statement", None
    return "paper", None


def strip_pledge(content):
    """裁剪论文开头的承诺书模板文本"""
    m = re.search(r'承\s*诺\s*书', content[:3000])
    if not m:
        return content
    rest = content[m.end():]
    next_heading = re.search(r'\n#+\s+\S', rest)
    next_abstract = re.search(r'\n摘\s*要', rest)
    pos = len(rest)
    if next_heading: pos = min(pos, next_heading.start())
    if next_abstract: pos = min(pos, next_abstract.start())
    if pos < len(rest):
        return content[:m.start()] + content[m.end() + pos:]
    return content


def is_note_content(content):
    """检测是否为会议笔记/讲评/非论文内容"""
    head = content[:800]
    if re.search(r'赛题讲评|经验交流会|参赛和评阅情况|阅卷情况|提纲.*\d{4}报名', head):
        return True
    return False


def score_file_quality(content, title, file_type, filename):
    """
    置信度评分 (0-100)。
    title: 当前提取的标题, file_type: problem_statement/paper
    """
    score = 0

    # 标题质量 (40)
    # 单个 # (非 ##/### 章节, 即markdown残留)
    if not re.search(r'##|###', title): score += 10
    if '#' not in title: score += 5
    if len(re.findall(r'[\u4e00-\u9fff]', title)) >= 3: score += 10
    if 4 <= len(title) <= 80: score += 10
    if '赛题' not in title and not re.search(r'[A-E]\s*题', title): score += 5
    # 重复年份前缀: 如 1999_1999_xxx
    if not re.search(r'(\d{4})_\1', title): score += 5

    # 类型明确性 (30)
    has_problem_markers = bool(re.search(
        r'全国大学生数学建模竞赛题目|请先阅读.*论文格式规范|CUMCM\d{4}',
        content[:500]
    ))
    has_paper_markers = bool(re.search(r'摘要|关键词|指导教师|参考文献', content[:2000]))
    if file_type == 'problem_statement' and has_problem_markers and not has_paper_markers:
        score += 30
    elif file_type == 'paper' and has_paper_markers and not has_problem_markers:
        score += 30
    elif has_problem_markers and not has_paper_markers:
        score += 20  # 倾向赛题
    elif has_paper_markers and not has_problem_markers:
        score += 20  # 倾向论文
    else:
        score += 0   # 模糊

    # 承诺书清洁度 (20)
    pledge_count = len(re.findall(r'承\s*诺\s*书|参赛队员.*以任何方式|竞赛规则|抄袭', content[:3000]))
    score += max(0, 20 - pledge_count * 5)

    # 元数据清洁度 (10)
    if not re.search(r'指导教师|指导老师|学院|大学', title): score += 10

    return min(score, 100)


def deepseek_full_verify(content, current_title, current_type, year):
    """
    全内容送 DeepSeek 做最终判定。返回 (corrected_type, corrected_title, confidence)
    """
    head = content[:2000] + ("\n...(truncated)" if len(content) > 2000 else "")

    prompt = f"""你是数学建模资料审核员。分析以下文件，返回严格JSON：

{{
  "type": "problem_statement" 或 "paper" 或 "other",
  "title": "文件标题(不超过50字，不含A题/B题标签，不含markdown标记)",
  "confidence": 0-100,
  "reason": "一句话依据"
}}

判定规则:
- problem_statement: 内容是竞赛题目本身（有题号、问题描述）
- paper: 内容是参赛论文（有摘要、模型、分析）
- other: 会议笔记/讲评/教材/评分标准/附件/目录

文件内容:
{head}

已知年份: {year}
当前类型: {current_type}
当前标题: {current_title}"""

    resp = deepseek(prompt, 300)
    if not resp:
        return current_type, current_title, 0

    try:
        resp = re.sub(r'```\w*\n?|```', '', resp)
        r = json.loads(resp)
        new_type = r.get("type", current_type)
        new_title = r.get("title", current_title)
        confidence = r.get("confidence", 0)
        # 清理标题
        new_title = re.sub(r'^#+\s*', '', new_title)
        new_title = re.sub(r'^[A-E]\s*题\s*', '', new_title)
        new_title = new_title.strip()[:80]
        return new_type, new_title, confidence
    except json.JSONDecodeError:
        return current_type, current_title, 0


def deepseek_validate_titles(year, paper_info):
    """
    批量校验某年所有论文标题。
    paper_info: [(filename, current_title, abstract_start), ...]
    返回: [(filename, corrected_title), ...]  仅返回需要修正的
    """
    if len(paper_info) < 1:
        return []

    # 构建批量prompt
    items = []
    for i, (fname, title, ab_start) in enumerate(paper_info):
        ab_snippet = ab_start[:80] if ab_start else "(无摘要)"
        items.append(f"[{i}] 文件: {fname}\n    当前标题: {title}\n    摘要开头: {ab_snippet}")

    prompt = f"""你是论文标题审核员。请检查以下 {year} 年数学建模竞赛论文的标题。

标准标题格式：应能反映论文核心内容，不应是章节名（如"## 问题分析"）、元数据（指导教师名、承诺书）、无效占位符（Unknown_Title），不得包含"A题/B题/C题"等赛题标签前缀。

对每篇论文，如果当前标题正确，输出 OK。
如果标题错误，输出 FIX: 后跟正确的标题（从摘要内容推断，不超过40字）。

{chr(10).join(items)}

格式（每行一条）：
[0] OK
[1] FIX: 基于聚类分析的双目标优化定价模型
...
只输出上述格式，不要解释。"""

    resp = deepseek(prompt, max_tokens=len(paper_info) * 60)
    if not resp:
        return []

    corrections = []
    for line in resp.split('\n'):
        line = line.strip()
        if not line or ']' not in line:
            continue
        m = re.match(r'\[(\d+)\]\s*FIX:\s*(.+)', line)
        if not m:
            continue
        idx = int(m.group(1))
        new_title = m.group(2).strip().strip('"')
        if idx < len(paper_info) and new_title:
            fname, _, _ = paper_info[idx]
            corrections.append((fname, new_title))

    return corrections


def extract_title(content, filename):
    """多级降级标题提取"""
    # L1: 仅匹配一级标题 # （前3行内）, 检查语义质量
    head_lines = content[:500].split('\n')[:3]
    l1_candidate = None

    for line in head_lines:
        m = re.match(r'^#\s+(\S.*)', line)
        if m:
            title = m.group(1).strip()
            title = re.sub(r'^Paper_', '', title)
            title = re.sub(r'^\d{4}[A-E][：:]?\s*', '', title)
            title = re.sub(r'[（(]特等奖[^)]*[）)]', '', title)
            title = re.sub(r'的论文$', '', title)
            title = re.sub(r'^[A-E]\s*题\s*', '', title)
            if len(title) >= 4 and not re.search(r'^[一二三四五六七八九十]', title):
                l1_candidate = title
                break

    # 质量检查: L1若中文不足3字，先试L2（防止0a8n/A0114等乱码被当标题）
    if l1_candidate:
        cn_count = len(re.findall(r'[\u4e00-\u9fff]', l1_candidate))
        if cn_count >= 3:
            return l1_candidate
        # L1可疑 → 不返回，继续L2对比

    # L2: 找摘要之前非元数据行
    ab_match = re.search(r'摘\s*要', content[:3000])
    end = ab_match.start() if ab_match else 1500
    head = content[:end]
    meta_re = re.compile(
        r'指导教师|指导老师|学院|大学|学号|日期|\d{4}[年-]|承诺书|编号|参赛|队号|^\s*$|^##\s|^#\s*[一二三四五六七八九十]'
    )
    lines = [l.strip() for l in head.split('\n')]
    lines = [l for l in lines if len(l) >= 6 and not meta_re.search(l)]
    # L2 剥离 "A 题"/"B题" 等题号前缀
    lines = [re.sub(r'^[A-E]\s*题\s*', '', l) for l in lines]
    if lines:
        l2_result = lines[0][:80]
        # 若L1不存在或L2中文更多 → 用L2
        if not l1_candidate:
            return l2_result
        l2_cn = len(re.findall(r'[\u4e00-\u9fff]', l2_result))
        l1_cn = len(re.findall(r'[\u4e00-\u9fff]', l1_candidate))
        if l2_cn > l1_cn:
            return l2_result
        return l1_candidate  # L1虽可疑但L2更差，保留L1

    # L1兜底：L2也没找到好的
    if l1_candidate:
        return l1_candidate

    # L3: DeepSeek（喂前几百字，智能提取标题）
    resp = deepseek(
        f"从以下文本中提取论文的真实标题（去除markdown标记、章节编号、作者信息）。"
        f"只输出标题文本，不超过50字。\n\n{content[:800]}", 60
    )
    if resp and len(resp) >= 4 and len(resp) < 100:
        # Clean common artifacts from DeepSeek output
        resp = resp.strip().strip('"').strip("'")
        resp = re.sub(r'^标题[:：]\s*', '', resp)
        return resp[:80]

    # L4: 文件名兜底（剥离元数据后缀）
    stem = Path(filename).stem
    stem = re.sub(r'指导教师.*|国防科技.*|备注.*|^\d{4}-\d{1,2}-\d{1,2}', '', stem)
    stem = re.sub(r'^[\d_]+', '', stem)
    return stem.strip() if stem.strip() else "Unknown_Title"


def extract_abstract(content):
    patterns = [
        r'#+\s*摘\s*要\s*\n+(.*?)(?=\n#+\s|\n\*\*|\Z)',
        r'\*\*摘\s*要[：:]*\*\*\s*(.*?)(?=\n#+\s|\n\*\*|\Z)',
        r'摘\s*要[：:]\s*\n?(.*?)(?=\n#+\s|\Z)',
    ]
    for pat in patterns:
        m = re.search(pat, content, re.DOTALL | re.IGNORECASE)
        if m:
            ab = m.group(1).strip()
            if len(ab) >= 30:
                return normalize(ab)[:2000]
    lines = content.split('\n')
    start = 0
    for i, line in enumerate(lines):
        if line.strip().startswith('#'):
            start = i + 1
        else:
            break
    body = '\n'.join(lines[start:]).strip()
    return normalize(body)[:1000] if body else ""


def extract_keywords(content):
    m = re.search(r'关键[词字][：:]\s*(.*)', content[:3000])
    if m:
        return [k.strip() for k in re.split(r'[\s,;，；]+', m.group(1)) if k.strip()]
    return []


# ════════════════════════════════════
# PipelineEngine (保留阶段1 + 重写阶段2-5)
# ════════════════════════════════════

class PipelineEngine:
    def __init__(self, source_dir=None, db_dir=None, competition="CUMCM",
                 in_place=False, max_pdfs=None, workers=MAX_VLM_WORKERS,
                 pdf_pattern=None):
        self.inbox = Path(source_dir or INBOX_DIR).resolve()
        self.db = Path(db_dir or DATABASE_DIR).resolve()
        self.competition = competition.upper()
        self.in_place = bool(in_place)
        self.max_pdfs = max_pdfs
        self.pdf_pattern = pdf_pattern
        self.workers = max(1, int(workers))
        self.csv_index_path = (
            Path(CSV_INDEX_PATH) if self.competition == "CUMCM"
            else Path(BASE_DIR) / f"Knowledge_Index_{self.competition}.csv"
        )
        self.inbox.mkdir(parents=True, exist_ok=True)
        self.db.mkdir(parents=True, exist_ok=True)
        self.csv_records = []

    def _source_relative(self, path):
        try:
            return str(Path(path).resolve().relative_to(self.inbox)).replace("\\", "/")
        except ValueError:
            return Path(path).name

    @staticmethod
    def _is_nonpaper_path(path, source_root=None):
        parent = Path(path).parent
        if source_root is not None:
            try:
                parent = Path(path).resolve().relative_to(Path(source_root).resolve()).parent
            except ValueError:
                pass
        parent_parts = [part.lower() for part in parent.parts]
        return any(
            part in {"result", "results", "problems"} or "problems" in part
            for part in parent_parts
        )

    def _pending_pdf_files(self):
        all_pdf_files = sorted(
            p for p in self.inbox.rglob("*.pdf") if not p.name.startswith("._")
        )
        eligible = [p for p in all_pdf_files if not self._is_nonpaper_path(p, self.inbox)]
        pending = [p for p in eligible if not p.with_suffix(".md").exists()]
        if self.pdf_pattern:
            pending = [p for p in pending if Path(p).match(self.pdf_pattern)]
        if self.max_pdfs is not None:
            pending = pending[:max(0, self.max_pdfs)]
        return all_pdf_files, eligible, pending

    def _word_files(self):
        files = list(self.inbox.rglob("*.doc")) + list(self.inbox.rglob("*.docx"))
        if self.competition != "CUMCM":
            files = [p for p in files if not self._is_nonpaper_path(p, self.inbox)]
        return sorted(files)

    def guess_year(self, filepath):
        m = re.search(r'(19\d{2}|20\d{2})', str(filepath))
        return m.group(1) if m else "UnknownYear"

    def sanitize_name(self, name):
        return re.sub(r'[\\/*?:"<>|]', '', name)[:80].strip()

    def get_text_md5(self, text):
        return hashlib.md5(re.sub(r'\s+', '', text).encode('utf-8')).hexdigest()

    # ============ 阶段1: 格式转换 (不变) ============

    def convert_docs_to_pdfs(self):
        doc_files = self._word_files()
        if not doc_files:
            print("\n====== [阶段 1/5] DOC -> PDF ======")
            print("✅ 无 Word 文档，跳过。")
            return
        try:
            import win32com.client
        except ImportError:
            print("\n====== [阶段 1/5] DOC -> PDF ======")
            print("⚠️  pywin32 未安装，跳过 Word 转换。")
            return
        print("\n====== [阶段 1/5] DOC -> PDF ======")
        doc_files = self._word_files()
        if not doc_files:
            print("✅ 无 Word 文档。")
            return
        try:
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            for doc_path in doc_files:
                pdf_path = doc_path.with_suffix(".pdf")
                if not pdf_path.exists():
                    print(f"  ⏳ {doc_path.name} -> PDF")
                    try:
                        doc = word.Documents.Open(str(doc_path))
                        doc.SaveAs(str(pdf_path), FileFormat=17)
                        doc.Close()
                    except Exception as e:
                        print(f"  ❌ {doc_path.name}: {e}")
            word.Quit()
        except Exception as e:
            print(f"❌ Word COM 失败: {e}")

    def process_single_pdf(self, pdf_path):
        import fitz
        md_path = pdf_path.with_suffix(".md")
        if md_path.exists():
            return {"path": str(pdf_path), "status": "skipped", "pages": 0}
        print(f"  👁️  {pdf_path.name}")
        doc = None
        try:
            doc = fitz.open(pdf_path)
            full_text = []
            failed_pages = []
            for page_num in range(len(doc)):
                page = doc.load_page(page_num)
                pix = page.get_pixmap(matrix=fitz.Matrix(1.6, 1.6), alpha=False)
                encoded = base64.b64encode(
                    pix.tobytes("jpeg", jpg_quality=85)
                ).decode("ascii")
                prompt = (
                    "Transcribe this mathematical modeling paper page faithfully into clean Markdown. "
                    "Preserve headings, paragraphs, table contents, figure captions, citations, and all "
                    "mathematical expressions using LaTeX. Do not summarize, translate, or infer missing "
                    "content. For Markdown tables, preserve blank header cells and ensure every row has "
                    "the same number of columns. Ignore only repetitive page headers and footers."
                )
                messages = [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/jpeg;base64,{encoded}"
                    }},
                    {"type": "text", "text": prompt},
                ]}]
                page_text = None
                for attempt in range(3):
                    try:
                        page_text = _openai_chat(
                            messages, PIPELINE_VISION_MODEL,
                            max_tokens=5000, timeout=240,
                        )
                        if page_text:
                            page_text = re.sub(
                                r"^```(?:markdown|md)?\s*|\s*```$", "", page_text,
                                flags=re.IGNORECASE,
                            ).strip()
                            page_text = re.sub(
                                r"^(?:Here is|Below is).*?(?:Markdown|transcription)\.?\s*",
                                "", page_text, count=1, flags=re.IGNORECASE,
                            ).strip()
                            break
                    except Exception as e:
                        if attempt == 2:
                            print(f"     ❌ 第 {page_num + 1} 页: {e}")
                        else:
                            time.sleep(2 ** attempt)
                if page_text:
                    full_text.append(f"<!-- page:{page_num + 1} -->\n\n{page_text}")
                    print(f"     ✓ {pdf_path.name} 第 {page_num + 1}/{len(doc)} 页")
                else:
                    failed_pages.append(page_num + 1)
            if failed_pages:
                raise RuntimeError(f"识别失败页: {failed_pages}")

            year = self.guess_year(pdf_path)
            header = (
                "---\n"
                f"competition: {self.competition}\n"
                f"year: {year}\n"
                f"source_pdf: \"{self._source_relative(pdf_path)}\"\n"
                f"vision_model: {PIPELINE_VISION_MODEL}\n"
                "---\n\n"
            )
            temp_path = md_path.with_suffix(".md.partial")
            temp_path.write_text(header + "\n\n".join(full_text), encoding="utf-8")
            os.replace(temp_path, md_path)
            return {"path": str(pdf_path), "status": "converted", "pages": len(full_text)}
        except Exception as e:
            print(f"  ❌ {pdf_path.name}: {e}")
            return {"path": str(pdf_path), "status": "failed", "error": str(e)}
        finally:
            if doc is not None:
                doc.close()

    def convert_pdfs_to_mds(self):
        print(f"\n====== [阶段 2/5] PDF -> MD ({PIPELINE_VISION_MODEL}, {self.workers}并发) ======")
        pdf_files, eligible, pending = self._pending_pdf_files()
        already = sum(1 for p in eligible if p.with_suffix(".md").exists())
        total = len(pdf_files)
        excluded = total - len(eligible)
        print(f"  总计: {total} | 排除非论文: {excluded} | 已转换: {already} | 本次待处理: {len(pending)}")
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            results = list(executor.map(self.process_single_pdf, pending))
        converted = sum(r.get("status") == "converted" for r in results)
        failed = sum(r.get("status") == "failed" for r in results)
        print(f"✅ PDF→MD 完成：成功 {converted}，失败 {failed}。")
        return results

    def catalog_in_place(self):
        """Catalog Markdown already stored under a competition corpus without copying it."""
        print(f"\n====== [阶段 3/5] {self.competition} 原位编目 ======")
        self.csv_records = []
        for md_path in sorted(self.inbox.rglob("*.md")):
            if md_path.name.endswith(".partial") or self._is_nonpaper_path(md_path, self.inbox):
                continue
            content = md_path.read_text("utf-8", errors="ignore")
            if self.competition == "MCMICM":
                h1_titles = [
                    m.group(1).strip() for m in re.finditer(r"(?m)^#\s+(.+?)\s*$", content)
                    if m.group(1).strip().lower() not in {"summary", "abstract", "memo"}
                ]
                title = h1_titles[0] if h1_titles else md_path.stem
            else:
                title = extract_title(content, md_path.stem)
            self.csv_records.append({
                "年份": self.guess_year(md_path),
                "标题": title,
                "类型": "paper",
                "题号": "",
                "关键词": " | ".join(extract_keywords(content)),
                "摘要长度": len(extract_abstract(content)),
                "字数": len(content),
                "物理路径": str(md_path.relative_to(self.db)).replace("\\", "/"),
            })
        print(f"✅ 编目 {len(self.csv_records)} 份 {self.competition} Markdown 资产")

    # ============ 阶段1.5: DOC/DOCX → MD (直接文本提取) ============

    def process_single_doc(self, doc_path):
        """DOC/DOCX → 直接文本提取 → MD（零API调用）"""
        md_path = doc_path.with_suffix(".md")
        if md_path.exists():
            return

        print(f"  📄 {doc_path.name}")
        ext = doc_path.suffix.lower()
        paragraphs = []

        try:
            if ext == '.docx':
                import docx as docx_lib
                doc = docx_lib.Document(str(doc_path))
                paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            elif ext == '.doc':
                import win32com.client
                word = win32com.client.Dispatch("Word.Application")
                word.Visible = False
                try:
                    wdoc = word.Documents.Open(str(doc_path))
                    paragraphs = [p.Range.Text.strip() for p in wdoc.Paragraphs if p.Range.Text.strip()]
                    wdoc.Close()
                finally:
                    word.Quit()

            text = '\n\n'.join(paragraphs)
            if text:
                md_path.write_text(text, encoding='utf-8')
        except Exception as e:
            print(f"  ❌ {doc_path.name}: {e}")

    def convert_docs_to_mds(self):
        """DOC/DOCX 直接转 MD"""
        doc_files = self._word_files()
        if not doc_files:
            print("\n====== [阶段 1.5/5] DOC -> MD ======")
            print("✅ 无 Word 文档，跳过。")
            return

        already = sum(1 for d in doc_files if d.with_suffix(".md").exists())
        print(f"\n====== [阶段 1.5/5] DOC -> MD (直接提取) ======")
        print(f"  总计: {len(doc_files)} | 已转换: {already} | 待处理: {len(doc_files) - already}")
        for doc_path in doc_files:
            self.process_single_doc(doc_path)
        print(f"✅ DOC→MD 完成。")

    def clean_and_ingest(self):
        print("\n====== [阶段 3/5] 增强清洗入库 =====")
        md_files = list(self.inbox.rglob("*.md"))
        seen_hashes = set()
        corrected = 0

        for md_path in md_files:
            year = self.guess_year(md_path)
            with open(md_path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()

            txt_hash = self.get_text_md5(content)
            if txt_hash in seen_hashes:
                continue
            seen_hashes.add(txt_hash)

            # ── 裁剪承诺书模板 + 过滤非论文内容 ──
            content = strip_pledge(content)

            if is_note_content(content):
                print(f"  🗒️  {md_path.name} → 会议笔记/讲评，跳过")
                continue

            # ── 增强特征提取 ──
            file_type, prob_label = detect_file_type(content, md_path.name)
            title = extract_title(content, md_path.name)
            abstract = extract_abstract(content)
            keywords = extract_keywords(content)

            safe_title = self.sanitize_name(title)

            # ── 命名逻辑 ──
            if file_type == "problem_statement" and prob_label:
                final_name = f"{year}_{prob_label}_赛题.md"
                if "赛题" not in md_path.name:
                    corrected += 1
                    print(f"  🔧 {md_path.name} → 重分类为赛题 ({prob_label}题)")
            else:
                # 论文：检测并修正被误标为赛题的文件
                if "赛题" in md_path.name:
                    corrected += 1
                    print(f"  🔧 {md_path.name} → 内容判定为论文，取消赛题标签")
                final_name = f"{year}_{safe_title}.md"

            dest_dir = self.db / year
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / final_name

            # 防重名
            counter = 1
            while dest_path.exists():
                dest_path = dest_dir / f"{year}_{safe_title}_v{counter}.md"
                counter += 1

            shutil.copy2(md_path, dest_path)

            self.csv_records.append({
                "年份": year,
                "标题": title,
                "类型": file_type,
                "题号": prob_label or "",
                "关键词": " | ".join(keywords),
                "摘要长度": len(abstract),
                "字数": len(content),
                "物理路径": str(dest_path.relative_to(self.db))
            })

        print(f"✅ 入库 {len(self.csv_records)} 份资产 (修正 {corrected} 处类型错误)")

    # ============ 阶段4: CSV 索引 ============

    def build_index(self):
        print("\n====== [阶段 4/5] CSV 索引 =====")
        if not self.csv_records: return
        fields = ["年份", "标题", "类型", "题号", "关键词", "摘要长度", "字数", "物理路径"]
        try:
            with open(self.csv_index_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(self.csv_records)
            print(f"✅ {self.csv_index_path}")
        except PermissionError:
            print("❌ 请关闭 Excel 后重试")

    # ============ 阶段5: 自检修复 ============

    def _migrate_paper(self, filepath, from_year, to_year, label, graph):
        """迁移论文到正确年份目录并更新图谱。label未知时放入Unmapped兜底。"""
        dst_dir = self.db / to_year
        dst_dir.mkdir(exist_ok=True)
        clean_name = re.sub(rf'^{from_year}_', '', filepath.stem)
        new_name = f"{to_year}_{clean_name}"
        dst = dst_dir / f"{new_name}.md"
        c0 = 1
        while dst.exists():
            dst = dst_dir / f"{to_year}_{clean_name}_v{c0}.md"
            c0 += 1
        shutil.move(str(filepath), str(dst))

        if to_year not in graph:
            graph[to_year] = {}

        # 优先加入已有簇，label无效或无该簇时放入Unmapped兜底
        valid_label = label and len(label) == 1 and label.isalpha()
        target_cluster = label if (valid_label and label in graph[to_year]) else None

        if not target_cluster:
            # 找现有Unmapped簇或新建
            for lbl in graph[to_year]:
                if 'Unmapped' in lbl and isinstance(graph[to_year][lbl], dict):
                    target_cluster = lbl
                    break
            if not target_cluster:
                target_cluster = f"Unmapped_Migrated_{to_year}"
                graph[to_year][target_cluster] = {"theme": "年份迁移导入(待归类)", "papers": []}

        graph[to_year][target_cluster].setdefault("papers", []).append(dst.stem)

        # Remove from source
        clean_old = ''.join(c for c in filepath.stem if c.isalnum())
        if from_year in graph:
            for lbl, data in graph[from_year].items():
                if isinstance(data, dict) and "papers" in data:
                    for i in range(len(data["papers"]) - 1, -1, -1):
                        ct = ''.join(c for c in data["papers"][i] if c.isalnum())
                        if clean_old in ct or ct in clean_old:
                            data["papers"].pop(i)

    def self_check_and_fix(self):
        print("\n====== [阶段 5/5] 自检修复 =====")
        issues = {"赛题类型错误": [], "标题含元数据": [], "无题号赛题": []}

        # 加载图谱（全程复用同一份内存对象；损坏则中止，避免用空图谱覆盖磁盘）
        try:
            g = load_graph()
        except GraphCorruptError as e:
            print(f"  ❌ {e}")
            print("  自检中止：请先修复图谱文件，避免图谱与磁盘失联。")
            return

        # ── 年份迁移：检测误归入错误年份的论文（CUMCM上下文严格匹配）─
        print("\n--- 年份迁移检测 ---")
        year_moved = 0
        year_candidates = []  # 收集候选，等待确认
        for yd in sorted(self.db.iterdir()):
            if not yd.is_dir(): continue
            current_year = yd.name
            for f in list(yd.glob("*.md")):
                if "赛题" in f.name: continue
                c = f.read_text(encoding="utf-8", errors="ignore")
                head = c[:800]

                # 从内容提取真实年份（严格匹配 CUMCM/高教社杯 上下文）
                ym = re.search(r'(?:CUMCM|高教社杯|全国大学生数学建模竞赛)\s*[^\d]*?(19\d{2}|20\d{2})', head)
                if ym and 1990 <= int(ym.group(1)) <= 2025:
                    true_year = ym.group(1)
                    if true_year == current_year:
                        continue  # Already correct

                    # 提取题号
                    lm = re.search(r'([A-E])\s*题', head[:500])
                    label = lm.group(1) if lm else None
                    # label=None → Unmapped兜底
                    # 收集候选（不立即执行）
                    year_candidates.append((f, current_year, true_year, label))
                    print(f"  🔍 [{current_year}→{true_year}/{label}] {f.name[:50]}")

        if year_candidates:
            print(f"\n  ⚠️  发现 {len(year_candidates)} 个候选迁移项。")
            yn = input("  👉 是否执行迁移？(y/n): ").strip().lower() if sys.stdin.isatty() else "n"
            if yn == 'y':
                for f, from_y, to_y, label in year_candidates:
                    if f.exists():
                        self._migrate_paper(f, from_y, to_y, label, g)
                        year_moved += 1
                print(f"  ✅ 已迁移 {year_moved} 篇")
                if year_moved > 0:
                    save_graph(g)  # 迁移后立即落盘，避免内存改动被后续步骤丢弃
                    print("  图谱已同步(迁移)。")
            else:
                print(f"  ⏭  跳过 {len(year_candidates)} 个候选")

        print(f"  年份迁移: {year_moved} 篇")

        for yd in sorted(self.db.iterdir()):
            if not yd.is_dir(): continue
            year = yd.name
            for f in yd.glob("*赛题*.md"):
                try:
                    c = f.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                file_type, label = detect_file_type(c, f.name)

                if file_type == "paper":
                    issues["赛题类型错误"].append((year, f))
                elif not label:
                    issues["无题号赛题"].append((year, f))

        # 修复赛题类型错误
        for year, f in issues["赛题类型错误"]:
            try:
                c = f.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            new_title = extract_title(c, f.name)
            safe = self.sanitize_name(new_title)
            new_path = f.parent / f"{year}_{safe}.md"
            counter = 1
            while new_path.exists() and new_path != f:
                new_path = f.parent / f"{year}_{safe}_v{counter}.md"
                counter += 1
            if new_path != f:
                f.rename(new_path)
                print(f"  ✅ [{year}] {f.name} → {new_path.name}")

                # 更新图谱（内存；勿在此重载 g，否则会丢弃前面的迁移改动）
                clean_old = ''.join(c for c in f.stem if c.isalnum())
                for lbl, data in g.get(year, {}).items():
                    if isinstance(data, dict) and "papers" in data:
                        for i, pt in enumerate(data["papers"]):
                            ct = ''.join(c for c in pt if c.isalnum())
                            if clean_old in ct or ct in clean_old:
                                data["papers"][i] = new_path.stem

        fixed = len(issues["赛题类型错误"])
        if fixed > 0:
            save_graph(g)
        print(f"  赛题误标修复: {fixed} 处")
        print(f"  (A/B共用: {len(issues['无题号赛题'])} 处，保持原样)")

        # ── DeepSeek 批量标题校验 ──
        print("\n--- 批量标题校验 (DeepSeek) ---")
        title_fixed = 0
        years_with_papers = defaultdict(list)

        for yd in sorted(self.db.iterdir()):
            if not yd.is_dir(): continue
            year = yd.name
            for f in yd.glob("*.md"):
                if "赛题" in f.name: continue
                try:
                    c = f.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue
                ab = extract_abstract(c)
                years_with_papers[year].append((f.name, f.stem, ab))

        for year, papers in sorted(years_with_papers.items()):
            if len(papers) < 5:  # 跳过论文太少的年份
                continue

            # 分批，每批最多20篇
            for batch_start in range(0, len(papers), 20):
                batch = papers[batch_start:batch_start + 20]
                corrections = deepseek_validate_titles(year, batch)

                for fname, new_title in corrections:
                    fp = self.db / year / fname
                    if not fp.exists(): continue

                    safe = self.sanitize_name(new_title)
                    np = fp.parent / f"{year}_{safe}.md"
                    c0 = 1
                    while np.exists() and np != fp:
                        np = fp.parent / f"{year}_{safe}_v{c0}.md"
                        c0 += 1
                    if np == fp: continue

                    fp.rename(np)
                    title_fixed += 1
                    print(f"  ✏️ [{year}] {fname[:40]} → {np.name}")

                    # Update JSON
                    clean_old = ''.join(c for c in fp.stem if c.isalnum())
                    for lbl, data in g.get(year, {}).items():
                        if isinstance(data, dict) and "papers" in data:
                            for i, pt in enumerate(data["papers"]):
                                ct = ''.join(c for c in pt if c.isalnum())
                                if clean_old in ct or ct in clean_old:
                                    data["papers"][i] = np.stem

        print(f"\n  标题修正: {title_fixed} 处")

        # Save graph if modified
        if title_fixed > 0:
            save_graph(g)
            print("  JSON已同步。")

        # ── 置信度验证：低分文件全内容送 DeepSeek ──
        print("\n--- 置信度验证 (低分→DeepSeek) ---")
        conf_fixed = 0
        conf_deleted = 0

        for yd in sorted(self.db.iterdir()):
            if not yd.is_dir(): continue
            year = yd.name
            for f in list(yd.glob("*.md")):
                try:
                    c = f.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue

                # Get current title & type
                current_title = f.stem
                # Strip year prefix for fair comparison
                current_title_clean = re.sub(r'^\d{4}_', '', current_title)

                # Determine current type
                is_prob = bool(re.search(r'赛题', f.name))
                _, detected_label = detect_file_type(c, f.name)
                current_type = "problem_statement" if (is_prob or detected_label) else "paper"

                # Score it
                score = score_file_quality(c, current_title_clean, current_type, f.name)
                if score >= 60:
                    continue

                # Low score — full DeepSeek verification
                new_type, new_title, ds_conf = deepseek_full_verify(
                    c, current_title_clean, current_type, year
                )

                if ds_conf < 50:
                    continue  # DeepSeek also uncertain, skip

                # Quarantine "other" type files instead of hard delete
                if new_type == "other":
                    q_dir = DB_DIR / "_deleted" / str(year)
                    q_dir.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(f), str(q_dir / f"{time.strftime('%Y%m%d_%H%M%S')}_{f.name}"))
                    conf_deleted += 1
                    print(f"  🗑 [{year}] {f.name} (DeepSeek: other) → 已隔离")
                    clean_old = ''.join(c for c in f.stem if c.isalnum())
                    for lbl, data in g.get(year, {}).items():
                        if isinstance(data, dict) and "papers" in data:
                            for i in range(len(data['papers'])-1, -1, -1):
                                ct = ''.join(c for c in data['papers'][i] if c.isalnum())
                                if clean_old in ct or ct in clean_old:
                                    data['papers'].pop(i)
                    continue

                # Fix title
                safe_new = self.sanitize_name(new_title)
                if not safe_new or safe_new == current_title_clean:
                    continue

                # For problem statements, use proper naming
                if new_type == "problem_statement" and detected_label:
                    np = f.parent / f"{year}_{detected_label}_赛题.md"
                else:
                    np = f.parent / f"{year}_{safe_new}.md"

                c0 = 1
                while np.exists() and np != f:
                    np = f.parent / f"{year}_{safe_new}_v{c0}.md"
                    c0 += 1
                if np == f: continue

                f.rename(np)
                conf_fixed += 1
                print(f"  🔧 [{year}] {f.name[:40]} -> {np.name} (score={score}, ds_conf={ds_conf})")

                clean_old = ''.join(c for c in f.stem if c.isalnum())
                for lbl, data in g.get(year, {}).items():
                    if isinstance(data, dict) and "papers" in data:
                        for i, pt in enumerate(data['papers']):
                            ct = ''.join(c for c in pt if c.isalnum())
                            if clean_old in ct or ct in clean_old:
                                data['papers'][i] = np.stem

        if conf_fixed > 0 or conf_deleted > 0:
            save_graph(g)  # 置信度段的图谱改动此前从未落盘 — 补上
        print(f"\n  置信度修复: {conf_fixed} 处 | 删除(other): {conf_deleted} 处")

        print(f"\n✅ 自检完成。")


# ════════════════════════════════════
# 入口
# ════════════════════════════════════

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="数学建模论文 PDF→Markdown 入库流水线")
    parser.add_argument("--source", default=str(INBOX_DIR), help="待处理文件根目录")
    parser.add_argument("--database", default=str(DB_DIR), help="Database 根目录")
    parser.add_argument("--competition", default="CUMCM", choices=["CUMCM", "MCMICM"])
    parser.add_argument("--in-place", action="store_true", help="在 source 原位生成并编目 Markdown")
    parser.add_argument("--max-pdfs", type=int, default=None, help="本次最多识别多少份待处理 PDF")
    parser.add_argument("--pdf-pattern", default=None, help="仅处理匹配的 PDF glob，如 *C-6947*.pdf")
    parser.add_argument("--workers", type=int, default=MAX_VLM_WORKERS)
    parser.add_argument("--skip-self-check", action="store_true")
    args = parser.parse_args()

    print(f"🚀 {args.competition} 数字资产·增强处理引擎")
    print(f"   输入目录: {Path(args.source).resolve()}")
    print(f"   文本模型: {PIPELINE_TEXT_MODEL} | PDF识别: {PIPELINE_VISION_MODEL}")
    pipeline = PipelineEngine(
        source_dir=args.source,
        db_dir=args.database,
        competition=args.competition,
        in_place=args.in_place,
        max_pdfs=args.max_pdfs,
        workers=args.workers,
        pdf_pattern=args.pdf_pattern,
    )
    pipeline.convert_docs_to_pdfs()
    pipeline.convert_docs_to_mds()    # DOC/DOCX → MD 直接提取
    pipeline.convert_pdfs_to_mds()
    if args.in_place:
        pipeline.catalog_in_place()
    else:
        pipeline.clean_and_ingest()
    pipeline.build_index()
    if not args.skip_self_check and args.competition == "CUMCM":
        pipeline.self_check_and_fix()
    else:
        print("\n====== [阶段 5/5] 自检 ======")
        print("⏭ 已跳过国赛专属自检。")
    print("\n🌟 全链路执行完毕。")
