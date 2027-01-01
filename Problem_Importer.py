"""
Problem_Importer.py — Import competition problem statements
=============================================================
Converts PDF/DOCX/MD/TXT files into clean Markdown for the modeling workspace.
Reuses Grand_Unified_Pipeline.py's VLM/OCR logic for PDFs.

Usage:
  from Problem_Importer import import_problem
  md_path = import_problem(Path("2026_C_题目.pdf"), 2026, "C")

Supported formats:
  .pdf  → DashScope qwen-vl-max VLM (requires DASHSCOPE_KEY)
  .docx → python-docx text extraction
  .doc  → win32com Word COM (Windows only)
  .md   → direct copy + clean
  .txt  → direct copy
"""

import sys
import re
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import DASHSCOPE_KEY, BASE_DIR


def import_problem(source_path: Path, year: int, label: str) -> Path:
    """
    Import a problem statement file into the workspace for modeling.

    Args:
      source_path: Path to .pdf/.docx/.doc/.md/.txt file
      year: Competition year (e.g. 2026)
      label: Problem label (A/B/C/D/E)

    Returns: Path to workspace/{year}_{label}_赛题.md

    Raises:
      FileNotFoundError: source doesn't exist
      ValueError: unsupported format or missing API key
      RuntimeError: conversion failure
    """
    if not source_path.exists():
        raise FileNotFoundError(f"Source file not found: {source_path}")

    workspace = BASE_DIR / "workspace"
    workspace.mkdir(exist_ok=True)
    dest = workspace / f"{year}_{label}_赛题.md"

    suffix = source_path.suffix.lower()

    if suffix == ".pdf":
        text = _pdf_to_md(source_path)
    elif suffix in (".docx", ".doc"):
        text = _docx_to_text(source_path)
    elif suffix in (".md", ".txt"):
        text = source_path.read_text("utf-8")
    else:
        raise ValueError(
            f"Unsupported format: '{suffix}'. "
            f"Supported: .pdf, .docx, .doc, .md, .txt"
        )

    # Write cleaned MD
    dest.write_text(text, encoding="utf-8")
    print(f"  [Import] 已生成: {dest.name} ({len(text)} chars)")
    return dest


# ═══════════════════════════════════════
# PDF → MD (DashScope VLM, same logic as Grand_Unified_Pipeline)
# ═══════════════════════════════════════

def _pdf_to_md(pdf_path: Path) -> str:
    """Convert PDF to Markdown using DashScope qwen-vl-max VLM."""
    if not DASHSCOPE_KEY:
        raise ValueError(
            "DASHSCOPE_KEY not configured. "
            "Please set DASHSCOPE_KEY=your_key in .env file. "
            "Get a key at: https://dashscope.console.aliyun.com/"
        )

    import dashscope
    from dashscope import MultiModalConversation

    dashscope.api_key = DASHSCOPE_KEY

    all_text = []
    with tempfile.TemporaryDirectory(prefix="problem_pdf_") as temp_dir:
        page_paths = _render_pdf_pages(pdf_path, Path(temp_dir))
        n_pages = len(page_paths)
        print(f"  [Import] PDF → MD (DashScope qwen-vl-max), pages: {n_pages}")
        for page_num, page_path in enumerate(page_paths, 1):
            try:
                resp = MultiModalConversation.call(
                    model="qwen-vl-max",
                    messages=[{
                        "role": "user",
                        "content": [
                            {"image": f"file://{page_path}"},
                            {"text": (
                                "逐字提取这页数学建模题目的标题、正文、编号、LaTeX公式、表格和图示关系，"
                                "输出干净的Markdown。表格必须转换为Markdown表格；流程图必须用简洁的节点与连线文字描述。"
                                "只忽略页眉页脚，不得省略参数、单位、概率、费用或题目条件，严禁联想补写。"
                            )}
                        ]
                    }]
                )
                page_text = resp.output.choices[0].message.content[0].get("text", "")
                all_text.append(page_text.strip())
                print(f"    Page {page_num}/{n_pages}: {len(page_text)} chars")
            except Exception as e:
                print(f"    Page {page_num}/{n_pages}: FAILED — {e}")
                all_text.append(f"(Page {page_num} extraction failed: {e})")
    return "\n\n".join(all_text)


def _render_pdf_pages(pdf_path: Path, output_dir: Path) -> list[Path]:
    """Render PDF pages with PyMuPDF when available, otherwise Poppler."""
    try:
        import fitz
    except ImportError:
        fitz = None

    if fitz is not None:
        doc = fitz.open(str(pdf_path))
        try:
            paths = []
            for page_num, page in enumerate(doc, 1):
                target = output_dir / f"page-{page_num}.png"
                page.get_pixmap(dpi=150).save(str(target))
                paths.append(target)
            return paths
        finally:
            doc.close()

    executable = os.environ.get("PDFTOPPM_EXE") or shutil.which("pdftoppm")
    if not executable:
        raise RuntimeError(
            "PDF rendering requires PyMuPDF or Poppler pdftoppm. "
            "Install one or set PDFTOPPM_EXE to the pdftoppm executable."
        )
    prefix = output_dir / "page"
    completed = subprocess.run(
        [executable, "-png", "-r", "150", str(pdf_path), str(prefix)],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=180, check=False,
    )
    if completed.returncode:
        raise RuntimeError(f"pdftoppm failed: {completed.stderr[-1000:]}")
    paths = sorted(
        output_dir.glob("page-*.png"),
        key=lambda path: int(re.search(r"(\d+)$", path.stem).group(1)),
    )
    if not paths:
        raise RuntimeError("pdftoppm produced no page images")
    return paths


# ═══════════════════════════════════════
# DOCX/DOC → Text
# ═══════════════════════════════════════

def _docx_to_text(doc_path: Path) -> str:
    """Convert DOCX/DOC to plain text using python-docx or standard zipfile parser."""
    suffix = doc_path.suffix.lower()

    if suffix == ".docx":
        try:
            from docx import Document as DocxDocument
            doc = DocxDocument(str(doc_path))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            if paragraphs:
                print(f"  [Import] DOCX: {len(paragraphs)} paragraphs extracted via python-docx")
                return "\n\n".join(paragraphs)
        except ImportError:
            pass

        # Standard library fallback: parse word/document.xml directly from ZIP archive
        import zipfile
        import xml.etree.ElementTree as ET

        try:
            with zipfile.ZipFile(doc_path) as z:
                xml_content = z.read("word/document.xml")
            tree = ET.fromstring(xml_content)
            ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
            paragraphs = []
            for p in tree.findall(".//w:p", ns):
                texts = [node.text for node in p.findall(".//w:t", ns) if node.text]
                p_text = "".join(texts).strip()
                if p_text:
                    paragraphs.append(p_text)
            print(f"  [Import] DOCX: {len(paragraphs)} paragraphs extracted via zipfile standard parser")
            return "\n\n".join(paragraphs)
        except Exception as e:
            raise RuntimeError(f"DOCX extraction failed: {e}")


    elif suffix == ".doc":
        try:
            import win32com.client
            word = win32com.client.Dispatch("Word.Application")
            word.Visible = False
            doc = word.Documents.Open(str(doc_path))
            text = doc.Content.Text
            doc.Close()
            word.Quit()
            print(f"  [Import] DOC: {len(text)} chars extracted")
            return text
        except ImportError:
            raise ImportError(
                "pywin32 not installed. Install with: pip install pywin32\n"
                "Or convert .doc to .docx manually."
            )
        except Exception as e:
            raise RuntimeError(f"DOC conversion failed: {e}")
    else:
        raise ValueError(f"Unsupported document format: {suffix}")
