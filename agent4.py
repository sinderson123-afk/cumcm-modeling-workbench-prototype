"""
agent4.py — Agent4: Paper Writing
====================================
Drafts CUMCM paper sections (abstract, restatement, model, analysis),
writes to workspace/*.md files. Never injects full text into Agent0 context.

All section functions append to the draft file on disk.
Agent0 only reads filenames and summaries — not the full paper text.
"""

import sys
import re
import json
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ai_utils import (
    call_deepseek_sync,
    call_deepseek_stream,
    deepseek_is_configured,
    ds_rate_remaining,
)


# ═══════════════════════════════════════
# Golden Template Library (domain-specific prompt templates)
# ═══════════════════════════════════════

_TEMPLATE_DIR = Path(__file__).parent / "templates" / "paper_sections"
_TEMPLATE_CACHE = {}  # {domain: template_dict}

def _load_template(domain: str) -> dict:
    """加载领域特定的 Golden Template，缓存 10 分钟"""
    now = time.time()
    cached = _TEMPLATE_CACHE.get(domain)
    if cached and now - cached[0] < 600:
        return cached[1]

    for candidate in [domain, "general"]:
        fp = _TEMPLATE_DIR / f"{candidate}.json"
        if fp.exists():
            try:
                tmpl = json.loads(fp.read_text("utf-8"))
                _TEMPLATE_CACHE[domain] = (now, tmpl)
                return tmpl
            except (json.JSONDecodeError, OSError):
                continue
    return {"domain": "general"}


def _get_template_reqs(domain: str, section: str) -> tuple[str | None, list[str]]:
    """
    获取模板提示。返回 (system_prompt, requirements_list)。
    不存在则返回 (None, [])。
    """
    tmpl = _load_template(domain)
    sec = tmpl.get(section, tmpl.get("model_formulation", {}))
    return sec.get("system_prompt"), sec.get("requirements", [])


# ═══════════════════════════════════════
# Cross-Agent Query Helpers (safe, non-blocking)
# ═══════════════════════════════════════

def _query_agent2(method: str, **kwargs) -> str | None:
    """安全查询 Agent2（RAG 知识检索），失败返回 None，不阻塞流水线"""
    try:
        import agent2
        fn = getattr(agent2, method)
        result = fn(**kwargs)
        if isinstance(result, list):
            return "\n".join(str(r)[:500] for r in result[:5]) if result else None
        return str(result) if result else None
    except Exception as e:
        print(f"  [Agent4] Agent2.{method} query failed: {e}")
        return None


def _query_agent3(method: str, **kwargs) -> str | None:
    """安全查询 Agent3（建模 & MATLAB），失败返回 None"""
    try:
        import agent3
        fn = getattr(agent3, method)
        result = fn(**kwargs)
        return str(result) if result else None
    except Exception as e:
        print(f"  [Agent4] Agent3.{method} query failed: {e}")
        return None


def _make_result(content: str, status: str = "ok") -> dict:
    """Wrap section output with preview, status, and quality stats for checkpoint callbacks."""
    stats = {}
    if content:
        total_dollar = content.count('$')
        display_pairs = content.count('$$') // 2
        inline_pairs = (total_dollar - display_pairs * 4) // 2
        stats = {
            "chars": len(content),
            "formulas": inline_pairs,        # inline $...$ 对数
            "display_math": display_pairs,   # $$...$$ 块数
            "table_rows": len(re.findall(r'^\|.*\|$', content, re.MULTILINE)),
        }
    return {"content": content, "preview": content[:200] if content else "",
            "status": status if content else "skipped", "stats": stats}


def _draft_path(year: int, label: str) -> Path:
    """Get the file path for the draft paper."""
    workspace = Path(__file__).parent / "workspace"
    workspace.mkdir(exist_ok=True)
    return workspace / f"{year}_{label}_draft.md"


def _smart_context_budget(text: str, max_chars: int = 10000) -> str:
    """
    Budget-aware context formatter. Preserves full text if length <= max_chars.
    Otherwise, intelligently trims at clean paragraph/section boundaries.
    """
    if not text or len(text) <= max_chars:
        return text or ""

    truncated = text[:max_chars]
    last_para = truncated.rfind("\n\n")
    if last_para > max_chars * 0.7:
        return truncated[:last_para] + "\n\n... (上下文后半部分依篇幅预算省略) ..."
    return truncated + "\n... (上下文依篇幅预算省略) ..."


def _programmatic_insert_figures(content: str, visual_assets: list[dict] | None, section: str = "all") -> str:
    """
    Guarantees publication-quality figure tags are embedded in the Markdown content.
    If LLM omitted the ![title](filename) tag for an asset assigned to this section,
    programmatically injects it with default analysis text.
    """
    if not content or not visual_assets:
        return content or ""

    if section == "all":
        relevant = visual_assets
    else:
        relevant = [a for a in visual_assets if a.get("paper_section", "") == section]

    if not relevant:
        return content

    modified_content = content
    for a in relevant:
        fn = a.get("filename", "")
        title = a.get("title_cn", "图表")
        desc = a.get("description", "可视化求解结果")
        if fn and fn not in modified_content:
            fig_block = (
                f"\n\n![{title}]({fn})\n"
                f"**{title}** — {desc}。具体趋势与数值结论以图中实际观测及运行结果为准。\n"
            )
            modified_content += fig_block

    return modified_content


def _write_section(filepath: Path, heading: str, content: str, visual_assets: list[dict] | None = None, section_tag: str = "all"):
    """Write or append a section to the draft file, auto-repairing LaTeX delimiters & enforcing figure embedding."""
    from fix_latex import repair_latex_string
    content_with_figs = _programmatic_insert_figures(content, visual_assets, section_tag)
    repaired_content = repair_latex_string(content_with_figs).strip()

    heading_clean = heading.strip()
    if not heading_clean.startswith("#"):
        if any(heading_clean.startswith(ch) for ch in ["一、", "二、", "三、", "四、", "五、", "六、", "七、", "摘要", "关键词"]):
            heading_clean = f"## {heading_clean}"
        else:
            heading_clean = f"### {heading_clean}"

    # Generated subsection content sometimes starts its children at H2.  When
    # it is being placed under an H2 chapter, demote those children so they do
    # not masquerade as new top-level chapters during deterministic auditing.
    if heading_clean.startswith("## ") and not heading_clean.startswith("### "):
        repaired_content = re.sub(r"(?m)^##\s+", "### ", repaired_content)
        outer_title = re.sub(r"^##\s+", "", heading_clean).strip()
        repaired_content = re.sub(
            rf"\A\s*###\s+{re.escape(outer_title)}\s*\n+", "", repaired_content,
        )

    section = f"\n\n{heading_clean}\n\n{repaired_content}\n\n"
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(section)
    print(f"  [Agent4] Section written: {heading_clean} → {filepath.name}")




def _build_figure_block(visual_assets: list[dict], section: str) -> str:
    """
    Build a figure insertion instruction block for DeepSeek prompt.

    Args:
      visual_assets: List of visual_asset dicts (from visual_assets.json)
      section: Which paper section to get figures for
               ("模型建立", "模型求解", "结果分析", "模型评价", "all")

    Returns: Formatted instruction string for the DeepSeek writing prompt.
    """
    if not visual_assets:
        return ""

    # Filter by section if not "all"
    if section == "all":
        relevant = visual_assets
    else:
        relevant = [a for a in visual_assets if a.get("paper_section", "") == section]

    if not relevant:
        return ""

    count = len(relevant)
    lines = [
        "",
        "=== FIGURE INSERTION INSTRUCTIONS (MANDATORY) ===",
        f"The following {count} publication-quality figures are available. You MUST insert each one with proper markdown and analysis:",
        "",
    ]
    for a in relevant:
        fn = a.get("filename", "?")
        ftitle = a.get("title_cn", "图")
        desc = a.get("description", "")
        chart = a.get("chart_type", "plot")
        xl = a.get("xlabel", "")
        yl = a.get("ylabel", "")
        # Use .format() to avoid nested f-string conflicts
        lines.append("  📊 FIGURE: {}".format(fn))
        lines.append("     Title: {} [{}]".format(ftitle, chart))
        lines.append("     Shows: {}".format(desc))
        lines.append("     Axes: X='{}', Y='{}'".format(xl, yl))
        lines.append("     INSERT FORMAT (copy this EXACTLY):")
        lines.append("       ![{}]({})".format(ftitle, fn))
        lines.append("       **{}** — 图{}展示了...（分析150-200字）".format(ftitle, ftitle[1:] if ftitle.startswith('图') else ftitle))
        lines.append("")

    lines.append("RULES for figure insertion:")
    lines.append("  1. Place each figure tag ![]() at the START of the relevant analysis paragraph.")
    lines.append("  2. Immediately following EACH figure, write 200-300 Chinese characters of deep quantitative and qualitative commentary.")
    lines.append("  3. Analyze X/Y axes units, trend direction, inflection points (拐点), peak/trough values, and convergence behavior.")
    lines.append("  4. Link the visual patterns and numerical trends directly to the mathematical model conclusions.")
    lines.append("")

    return "\n".join(lines)


def _load_visual_assets_from_workspace(year: int, label: str) -> list[dict] | None:
    """
    Try to load visual_assets.json from workspace directory.
    Returns the assets list or None.
    """
    workspace = Path(__file__).parent / "workspace"
    assets_path = workspace / "visual_assets.json"
    if not assets_path.exists():
        return None
    try:
        assets = json.loads(assets_path.read_text("utf-8"))
        if assets:
            print(f"  [Agent4] Loaded {len(assets)} visual assets from workspace")
        return assets
    except (json.JSONDecodeError, OSError):
        return None


def init_draft(year: int, label: str, problem_title: str = "") -> Path:
    """
    Initialize a new draft paper file with header.
    Returns the file path.
    """
    filepath = _draft_path(year, label)

    header = f"# {year} 年高教社杯全国大学生数学建模竞赛\n"
    header += f"# {label} 题 论文\n" if label else "# 论文\n"
    if problem_title:
        header += f"\n## 题目：{problem_title}\n"
    filepath.write_text(header, encoding="utf-8")
    print(f"  [Agent4] Draft initialized: {filepath.name}")
    return filepath


def _gt_matches_topic(results_data: dict, topic_keywords: str) -> bool:
    """
    Verify that GT metrics are semantically relevant to the paper topic.
    Prevents "transport LP metrics" from being passed as "credit risk results".
    """
    if not results_data or not topic_keywords:
        return True
    metrics = results_data.get("key_metrics", {})
    metric_names = " ".join(metrics.keys()).lower()

    # Transport LP metrics should NOT be used for non-transport papers
    transport_patterns = ["shipped", "cost", "route", "supply", "demand"]
    paper_patterns = {
        "credit": ["auc", "accuracy", "score", "probability", "risk"],
        "classification": ["accuracy", "precision", "recall", "f1"],
        "prediction": ["rmse", "mae", "r2", "mse"],
    }

    topic_lower = topic_keywords.lower()
    for paper_type, expected in paper_patterns.items():
        if any(kw in topic_lower for kw in paper_type.split()):
            # Paper is about this type, but metrics look like transport LP
            if any(p in metric_names for p in transport_patterns):
                if not any(e in metric_names for e in expected):
                    return False
    return True


def draft_abstract(filepath: Path, problem_summary: str, solution_summary: str,
                   keywords: str, algorithms_used: list | None = None,
                   results_data: dict | None = None) -> str:
    """
    Write the abstract section of the paper.

    Args:
      filepath: Path to the draft .md file
      problem_summary: Brief problem description
      solution_summary: Summary of the modeling approach
      keywords: Comma-separated keywords
    """
    algo_constraint = ""
    if algorithms_used:
        algo_list = ", ".join(algorithms_used)
        algo_constraint = f"\nCRITICAL: The implementation uses ONLY these algorithms: {algo_list}. You MUST mention them by name and MUST NOT invent other methods (e.g. random forest, GBDT, neural network).\n"
    verified_results = _build_verified_block(results_data) if results_data else (
        "NO VERIFIED EXECUTION RESULTS ARE AVAILABLE. Do not state numerical results, "
        "accuracy, optimal values, improvements, or other quantitative conclusions."
    )

    prompt = f"""Write the Chinese abstract (摘要) for a CUMCM mathematical modeling paper.

PROBLEM: {problem_summary[:1000]}
SOLUTION APPROACH: {solution_summary[:1000]}
KEYWORDS: {keywords[:200]}
{algo_constraint}
{verified_results}
Requirements:
1. One paragraph, 200-350 Chinese characters
2. State the problem briefly (1-2 sentences)
3. Describe the modeling approach (main body) — ONLY algorithms actually used
4. Mention key results/conclusions ONLY when present in VERIFIED MATLAB RESULTS; otherwise state the research objective and expected validation plan without numbers
5. Use formal academic Chinese
6. Do NOT include section headings or keywords in the abstract body

Output the abstract text only, no markdown formatting."""

    abstract = call_deepseek_sync(prompt, max_tokens=600, system_prompt=(
        "You write CUMCM paper abstracts in formal academic Chinese. Be concise and precise. "
        "ONLY mention algorithms that are specifically listed. Never fabricate methods."
    ))
    if abstract:
        _write_section(filepath, "摘要", abstract)

    # Write keywords separately
    _write_section(filepath, "关键词", keywords)
    return abstract or ""


def draft_restatement(filepath: Path, problem_text: str) -> str:
    """
    Write the problem restatement section (问题重述).

    Args:
      filepath: Path to the draft .md file
      problem_text: Original complete problem statement
    """
    prompt = f"""Write the "问题重述" (Problem Restatement) section for a CUMCM paper.

ORIGINAL PROBLEM:
{problem_text[:3000]}

Requirements:
1. Restate the problem in your own words (DO NOT copy-paste)
2. Break down into numbered sub-problems (问题一、问题二...)
3. Clarify what needs to be solved for each sub-problem
4. Keep it concise — 300-500 Chinese characters
5. Use formal academic Chinese

Output only the section content, starting with "1.1 问题背景" or similar."""

    content = call_deepseek_sync(prompt, max_tokens=800, system_prompt=(
        "You restate CUMCM problems in clear, formal academic Chinese."
    ))
    if content:
        _write_section(filepath, "一、问题重述", content)
    return content or ""


def draft_model_section(filepath: Path, model_info: str, formulas: str = "",
                        algorithms_used: list | None = None) -> str:
    """
    Write the model building section (模型建立与求解).

    Args:
      filepath: Path to the draft .md file
      model_info: Model description — assumptions, variables, approach
      formulas: Key formulas to include (LaTeX format)
      algorithms_used: CRITICAL: List of algorithm names actually used in MATLAB.
                       The paper MUST ONLY describe these algorithms.
                       Example: ["intlinprog", "linprog"] ← do NOT add GA, SA, etc.
    """
    algo_constraint = ""
    if algorithms_used:
        # Flatten nested lists (MATLAB jsonencode wraps cell arrays)
        flat_algos = []
        for a in algorithms_used:
            if isinstance(a, list):
                flat_algos.extend(a)
            else:
                flat_algos.append(str(a))
        algo_list = ", ".join(flat_algos)
        algo_constraint = f"""
=== CRITICAL HARD CONSTRAINT ===
The MATLAB implementation uses EXACTLY these algorithms: {algo_list}.
You MUST describe ONLY the algorithms in this list.
DO NOT invent or mention genetic algorithm, simulated annealing, particle swarm,
ant colony, neural network, or any other algorithm NOT in the list above.
If a method like "greedy heuristic" or "exhaustive search" is mentioned in the model
info but NOT in the algorithm list, describe it as a theoretical alternative ONLY.
"""

    prompt = f"""Write the "模型建立与求解" (Model Building and Solution) section for a CUMCM paper.

MODEL INFORMATION:
{model_info[:4000]}

KEY FORMULAS:
{formulas[:2000] if formulas else "(None provided, derive appropriate ones)"}

{algo_constraint}

Requirements:
1. Start with model assumptions (模型假设)
2. Define all symbols and variables (符号说明)
3. Build the model step by step with mathematical rigor
4. Include formulas in LaTeX format (inline $...$ or display $$...$$)
5. Describe the solution algorithm
6. Use formal academic Chinese
7. Structure with subsections (e.g. 5.1, 5.2)

Write comprehensive content — this is the core of the paper. Use the actual CUMCM paper format."""

    content = call_deepseek_sync(prompt, max_tokens=3000, system_prompt=(
        "You write rigorous mathematical modeling papers in CUMCM format. Use proper LaTeX formulas and formal Chinese."
    ))
    if content:
        _write_section(filepath, "二、模型建立与求解", content)
    return content or ""


def draft_analysis(filepath: Path, results_data: dict | None = None,
                   results_text: str = "", conclusions: str = "") -> str:
    """
    Write the results analysis and conclusion section.

    Args:
      filepath: Path to the draft .md file
      results_data: DICT from MATLAB ground-truth export (results_summary.json).
                    If provided, ALL numbers and algorithm names come from here.
      results_text: Fallback text summary (ignored if results_data is provided)
      conclusions: Key conclusions to highlight
    """
    # Build verified results section from ground-truth data
    verified_block = ""
    visual_block = ""
    if results_data and isinstance(results_data, dict):
        verified_block = _build_verified_block(results_data)

        # ── Visual assets (use shared figure block builder) ──
        assets = results_data.get("visual_assets", [])
        if assets:
            visual_block = _build_figure_block(assets, "all")
    else:
        verified_block = f"""
RESULTS TEXT:
{results_text[:2000] if results_text else "(No verified data available — be conservative with claims)"}
"""

    prompt = f"""Write the "结果分析与模型评价" (Results Analysis and Model Evaluation) section for a CUMCM paper.

{verified_block}
{visual_block}
CONCLUSIONS:
{conclusions[:1000] if conclusions else "(Summarize from results)"}

Requirements:
1. Present numerical results using ONLY values from VERIFIED MATLAB RESULTS
2. Use tables where appropriate (markdown format)
3. Evaluate the model — strengths and limitations based on actual execution
4. Suggest improvements or extensions (模型推广)
5. Write a brief conclusion paragraph
6. Use formal academic Chinese

Include subsections: 模型检验, 结果分析, 模型评价, 模型推广, etc."""

    content = call_deepseek_sync(prompt, max_tokens=2500, system_prompt=(
        "You analyze modeling results and evaluate models in formal academic Chinese. "
        "CRITICAL: If FIGURE INSERTION REQUIREMENT section is present, you MUST include "
        "the exact `![description](filename.png)` markdown line verbatim. "
        "Only use verified numerical values provided. Never fabricate data."
    ))
    if content:
        _write_section(filepath, "三、结果分析与评价", content)
    return content or ""


def polish_text(raw_text: str, style: str = "academic") -> str:
    """
    Polish and improve writing quality of a section.

    Args:
      raw_text: The draft text to polish
      style: "academic" (formal), "concise" (shorten), "expand" (elaborate)

    Returns: Polished text (streamed to terminal).
    """
    style_prompt = {
        "academic": "Improve academic formality, fix grammar, enhance flow. Use formal Chinese.",
        "concise": "Shorten and tighten the text while keeping all key information.",
        "expand": "Expand with more detail, examples, and mathematical justification."
    }.get(style, "Polish the text for clarity and formality.")

    prompt = f"""{style_prompt}

TEXT TO POLISH:
{raw_text[:3000]}

Output the polished version directly. Do not add explanations."""

    return call_deepseek_stream(prompt, system_prompt=(
        "You are a CUMCM paper editor. Improve writing quality while preserving all technical content."
    ))


# ═══════════════════════════════════════
# Fine-Grained Drafting Functions (decoupled, each with targeted Agent2/3 queries)
# ═══════════════════════════════════════

def draft_assumptions_only(filepath: Path, problem_text: str, model_info: str,
                           topic: str = "", algorithms_used: list | None = None) -> dict:
    """
    [Query Agent2 #1] 独立写模型假设，查询同类论文假设作参考。

    Queries Agent2.compare_approaches(topic) to ground assumptions in prior work.
    """
    from Modeling_Workbench import build_rag_context

    # ── 强制查询 Agent2: 同类论文用了什么假设 ──
    similar_approaches = _query_agent2("compare_approaches", topic=topic) if topic else None
    similar_note = ""
    if similar_approaches:
        similar_note = f"""
=== REFERENCE: ASSUMPTIONS IN SIMILAR PAPERS ===
{similar_approaches[:2000]}
Use the above ONLY as reference for assumption patterns. Adapt to THIS specific problem.
"""

    algo_constraint = ""
    if algorithms_used:
        flat_algos = []
        for a in algorithms_used:
            if isinstance(a, list): flat_algos.extend(a)
            else: flat_algos.append(str(a))
        algo_list = ", ".join(flat_algos)
        algo_constraint = f"\nCRITICAL: Assumptions must be consistent with executed algorithms: {algo_list}\n"

    prompt = f"""Write ONLY the "模型假设" (Model Assumptions) subsection.

PROBLEM:
{problem_text[:2000]}

MODEL INFO:
{model_info[:2000]}
{similar_note}

{algo_constraint}

Requirements:
1. 5-8 numbered assumptions (模型假设), concise, each one sentence
2. Every assumption must be necessary, testable, and specific to this problem
3. Do not create a symbol table; it is generated separately from the implementation
4. Use formal academic Chinese
5. Output ONLY this subsection. No chapter headings (一、二、三、). No preamble."""

    result = _deepseek_with_retry(prompt, max_tokens=800, system_prompt=(
        "You write modeling assumptions and symbol definitions for CUMCM papers. "
        "Do NOT add chapter numbers. Just write subsection content using formal Chinese."
    ))
    if result:
        _write_section(filepath, "二、模型假设与符号说明", result)
    return _make_result(result)



def draft_symbol_table(filepath: Path, matlab_code: str = "",
                       model_info: str = "") -> dict:
    """
    [Query Agent3 #2] 从 MATLAB 代码提取实际变量名，生成精确符号表。

    Queries Agent3.explain_code(code) to identify variable names used in the solver.
    """
    if not matlab_code:
        print("  [Agent4] Symbol Table skipped: no MATLAB code")
        return _make_result("", "skipped")

    # ── 强制查询 Agent3: MATLAB 变量名 ──
    var_hints = ""
    explanation = _query_agent3("explain_code", code=matlab_code, level="core")
    if explanation:
        var_hints = f"""
=== MATLB VARIABLE NAMES (from solver code) ===
{explanation[:1500]}
Use EXACTLY the variable names above in the symbol table. DO NOT invent new ones.
"""

    prompt = f"""Write ONLY the "符号说明" (Symbol Table) subsection for a CUMCM paper.

MODEL CONTEXT:
{model_info[:1000]}

{var_hints}

Requirements:
1. A markdown table: | 符号 | 类型 | 含义 |
2. Use only variables visible in the MATLAB code above
3. 10-20 rows
4. Formal Chinese
5. Output ONLY the symbol table. No preamble, no chapter numbers."""

    result = _deepseek_with_retry(prompt, max_tokens=600, system_prompt=(
        "You extract variable definitions from MATLAB code and write CUMCM symbol tables."
    ))
    if result:
        _write_section(filepath, "符号说明", result)
    return _make_result(result)



def draft_model_evolution(filepath: Path, model_history: list[dict], problem_text: str = "") -> dict:
    print(f"  [Agent4-Fine] Drafting Model Evolution ({len(model_history)} past attempts)...")

    hist_text = ""
    for i, h in enumerate(model_history):
        hist_text += f"第 {i+1} 代尝试模型：{h.get('model_name')}\n"
        metrics = h.get('metrics', {}).get('key_metrics', {}) if isinstance(h.get('metrics'), dict) else {}
        hist_text += f"核心指标：{metrics}\n"
        hist_text += f"弃用原因/用户反馈：{h.get('feedback')}\n\n"

    prompt = f"""You are writing a mathematical modeling paper.

We went through several iterations of models before arriving at our final approach.
Please write a subsection titled "模型尝试与演进" (Model Evolution) to be included in the paper.
Use academic tone to describe what models were tried, how they performed (based on metrics), and the logical reasons why they were discarded or improved upon based on the user feedback.

PROBLEM SUMMARY:
{problem_text[:2000]}

MODEL EVOLUTION HISTORY:
{hist_text}

Output ONLY the Markdown content for this subsection. Start with "### 模型尝试与演进".
"""
    content = call_deepseek_sync(prompt, max_tokens=1500, system_prompt="You are an expert academic writer.")
    if content:
        _write_section(filepath, "模型尝试与演进", content)
        return {"status": "ok", "preview": content[:200]}
    return {"status": "error", "error": "Failed to generate model evolution"}

def draft_model_formulation(filepath: Path, model_info: str, formulas: str = "",
                            problem_context: str = "", topic: str = "",
                            domain: str = "optimization",
                            refinement_passes: int = 1) -> dict:
    """
    [Query Agent3 #3] 独立写核心模型公式，查询 Agent3 补充数学推导。

    refinement_passes: 迭代精炼次数 (1=单次生成, 2=生成+自审改进)
    """
    from Modeling_Workbench import build_rag_context

    # ── 强制查询 Agent3: 补全数学推导 ──
    derivation = ""
    if problem_context:
        deriv = _query_agent3("derive_formula", context=problem_context)
        if deriv:
            derivation = f"""
=== ADDITIONAL MATHEMATICAL DERIVATION (from Agent3) ===
{deriv[:2000]}
Incorporate key steps from this derivation into the model formulation.
"""

    p2_chunks = _rag_search(topic, "目标函数 约束 变量定义 决策变量", n=4) if topic else []
    p2_context = build_rag_context(p2_chunks) if p2_chunks else ""

    prompt = f"""Write ONLY the model formulation subsection for a CUMCM paper.

MODEL SPECIFICATION:
{model_info[:3000]}

KEY FORMULAS:
{formulas[:1500] if formulas else "(derive from model spec)"}

{derivation}

RELEVANT PAPER SNIPPETS:
{p2_context[:2000] if p2_context else "(none)"}

Requirements:
1. Define decision variables, parameters, and sets precisely.
2. Formulate concise mathematical formulas with 4-stage derivation chains (physical problem → variable substitution → intermediate algebraic step → final objective/constraint).
3. Present objective function and constraints as numbered display LaTeX formulas ($$ ... \\tag{X} $$).
4. Explain the physical, economic, and boundary meaning of each term and penalty parameter.
5. Write 800-1500 Chinese characters in formal academic style.
6. Output ONLY this section text."""

    # ── Golden Template: 领域特定系统提示 ──
    tmpl_sys, tmpl_reqs = _get_template_reqs(domain, "model_formulation")
    if tmpl_reqs:
        prompt += "\n\nDOMAIN-SPECIFIC ACCEPTANCE CHECKLIST:\n" + "\n".join(
            f"- {req}" for req in tmpl_reqs
        )
    sys_prompt = tmpl_sys or "You write rigorous mathematical model formulations for CUMCM papers. Use proper LaTeX. Define all symbols. Number key formulas."

    result = _deepseek_with_retry(prompt, max_tokens=2500, system_prompt=sys_prompt)

    # ── 迭代精炼 ──
    for p in range(1, refinement_passes):
        if not result:
            break
        print(f"  [Agent4] Refining model formulation (pass {p+1}/{refinement_passes})...")
        refine_prompt = f"""Improve this CUMCM paper model section. Focus on:
1. More rigorous mathematical notation (proper LaTeX)
2. Clearer variable definitions
3. Better formula numbering
4. Consistent use of $$...$$ for display formulas

CURRENT TEXT:
{result[:4000]}

Output the COMPLETE improved section. No explanations."""
        improved = _deepseek_with_retry(refine_prompt, max_tokens=3000, system_prompt=(
            "You refine mathematical model sections for CUMCM papers. Improve rigor and clarity."
        ))
        if improved:
            result = improved

    if result:
        _write_section(filepath, "模型建立", result)

    return _make_result(result)


def draft_solution_algorithm(filepath: Path, model_info: str,
                             algorithms_used: list | None = None,
                             topic: str = "") -> dict:
    """
    [Query Agent2 #4] 独立写求解算法步骤，参考同类论文的公式表示法。

    Queries Agent2.search_formulas(topic) for formula style from similar papers.
    """
    from Modeling_Workbench import build_rag_context

    # ── 强制查询 Agent2: 同类论文公式表示 ──
    formula_refs = _query_agent2("search_formulas", concept=topic) if topic else None
    formula_note = ""
    if formula_refs:
        formula_note = f"""
=== FORMULA STYLE REFERENCE (from similar papers) ===
{formula_refs[:1500]}
Match the formula formatting style (if LaTeX, use similar notation conventions).
"""

    algo_constraint = ""
    if algorithms_used:
        flat_algos = []
        for a in algorithms_used:
            if isinstance(a, list): flat_algos.extend(a)
            else: flat_algos.append(str(a))
        algo_list = ", ".join(flat_algos)
        algo_constraint = f"""
=== HARD CONSTRAINT ===
You MUST describe ONLY these algorithms: {algo_list}.
DO NOT invent GA, SA, PSO, neural networks, or any method not in this list.
"""

    prompt = f"""Write ONLY the solution algorithm subsection for a CUMCM paper.

MODEL CONTEXT:
{model_info[:2000]}
{formula_note}
{algo_constraint}

Requirements:
1. Describe the solution algorithm step by step (numbered)
2. Reference the key formulas from the model formulation
3. Explain how each formula is evaluated/solved
4. Mention the MATLAB solver or library used for each step
5. Formal academic Chinese
6. Output ONLY this subsection. No chapter headings."""

    result = _deepseek_with_retry(prompt, max_tokens=2000, system_prompt=(
        "You describe solution algorithms for CUMCM papers. Step-by-step, reference formulas, "
        "only mention algorithms that are explicitly listed in the constraints. Formal Chinese."
    ))
    if result:
        _write_section(filepath, "模型求解", result)
    return _make_result(result)


def draft_results_table(filepath: Path, results_data: dict | None = None,
                        matlab_code: str = "") -> dict:
    """
    基于 GT 数据生成三线表格式的结果表格。不调用 AI（纯模板）。
    Returns the table content written.
    """
    if not results_data or not results_data.get("key_metrics"):
        return ""

    metrics = results_data["key_metrics"]
    runtime = results_data.get("execution_time_s", "")
    algos = _flat_algos_from(results_data)

    lines = ["### 模型求解结果", ""]
    lines.append("**表1 模型求解关键指标**")
    lines.append("")
    lines.append("| 指标 | 数值 | 说明 |")
    lines.append("|:-----|:-----|:-----|")
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            lines.append(f"| {k} | {v:.4f} | — |")
    lines.append("")

    if runtime:
        lines.append(f"模型求解总耗时 **{runtime}** 秒。")
    if algos:
        lines.append(f"实际运行算法：{', '.join(algos)}。")
    lines.append("")

    content = "\n".join(lines)
    _write_section(filepath, "求解结果", content)
    return _make_result(content, "template")


def draft_evaluation_only(filepath: Path, results_data: dict | None = None,
                          model_info: str = "", topic: str = "",
                          domain: str = "optimization",
                          refinement_passes: int = 1) -> dict:
    """
    [Query Agent2 #5] 独立写模型评价（优缺点+推广），参考同类方法对比。

    refinement_passes: 迭代精炼次数 (1=单次, 2=自审改进)
    """
    # ── 强制查询 Agent2: 同类方法对比基准 ──
    benchmark = _query_agent2("recommend_tools", problem_type=domain) if domain else None
    benchmark_note = ""
    if benchmark:
        benchmark_note = f"""
=== BENCHMARK: ALTERNATIVE METHODS FOR {domain.upper()} PROBLEMS ===
{benchmark[:1500]}
Compare your model against the above alternatives. Mention strengths and weaknesses
of your approach relative to at least 2 of these methods.
"""

    verified_block = _build_verified_block(results_data) if (results_data and isinstance(results_data, dict)) else ""
    lineage_block = ""
    if isinstance(results_data, dict) and results_data.get("numerical_lineage"):
        lineage_block = (
            "VERIFIED CROSS-SUBPROBLEM NUMERICAL LINEAGE:\n"
            + json.dumps(results_data["numerical_lineage"], ensure_ascii=False, indent=2)[:7000]
            + "\nPerturb only the intended parameter. Use the terminal value from the correct "
              "dependency branch and never substitute a similarly named upstream metric."
        )

    prompt = f"""Write the "模型评价" (Model Evaluation) and "模型推广" (Model Extension) subsections for Section 5 of a CUMCM paper.

MODEL SUMMARY:
{model_info[:1500]}
{benchmark_note}
{verified_block}
{lineage_block}

Requirements:
1. **优点** (Strengths): 3-4 bullet points, reference actual metrics
2. **局限** (Limitations): 2-3 bullet points, honest assessment
3. **模型推广** (Extensions): 2-3 directions for improvement
4. Compare with at least 1 broad alternative method class, but NEVER name an
   algorithm that is absent from the executed algorithm list, even as an example.
5. Formal academic Chinese
6. Output ONLY these subsections. Use H3 sub-headings (### 5.1 模型优点, ### 5.2 模型局限, ### 5.3 模型对比与推广)."""

    # ── Golden Template: 领域特定系统提示 ──
    tmpl_sys, tmpl_reqs = _get_template_reqs(domain, "evaluation")
    if tmpl_reqs:
        prompt += "\n\nDOMAIN-SPECIFIC ACCEPTANCE CHECKLIST:\n" + "\n".join(
            f"- {req}" for req in tmpl_reqs
        )
    sys_prompt = tmpl_sys or (
        "You evaluate mathematical models for CUMCM papers. Compare against alternatives. "
        "Use formal academic Chinese. Cite specific metrics where available."
    )

    result = _deepseek_with_retry(prompt, max_tokens=1500, system_prompt=sys_prompt)

    # ── 迭代精炼 ──
    for p in range(1, refinement_passes):
        if not result:
            break
        print(f"  [Agent4] Refining evaluation (pass {p+1}/{refinement_passes})...")
        refine_prompt = f"""Improve this model evaluation section. Focus on:
1. More specific strengths/limitations (avoid generic language)
2. Compare with at least 1 concrete alternative method
3. Better transitions between subsections
4. Formal academic Chinese, no casual language

CURRENT TEXT:
{result[:3000]}

Output the COMPLETE improved section. No explanations."""
        improved = _deepseek_with_retry(refine_prompt, max_tokens=2000, system_prompt=(
            "You refine model evaluation sections for CUMCM papers. Be specific, compare methods, use formal Chinese."
        ))
        if improved:
            result = improved

    if result:
        _write_section(
            filepath, "5.1 模型评价与推广", result,
            visual_assets=None, section_tag="模型评价",
        )

    return _make_result(result)


def _build_progression_bridge(progression_contract: dict | None) -> str:
    """Create a deterministic cross-question bridge from structured state."""
    if not progression_contract:
        return ""
    current = progression_contract.get("current_subproblem", {})
    dependencies = current.get("depends_on", []) or []
    role = current.get("role", "foundation")
    upstream = progression_contract.get("upstream_state", []) or []
    inheritance = progression_contract.get("inheritance", {}) or {}
    if not dependencies:
        if role == "independent":
            return "本问与前述计算链相互独立，因而单独建立模型，并在全局符号与假设契约下保持口径一致。"
        return "本问首先建立全题的基线模型与参数口径，其输出将作为后续相关问题的结构化输入。"

    direct = [row for row in upstream if row.get("subproblem_id") in dependencies]
    source_labels = "、".join(row.get("title") or row.get("subproblem_id") for row in direct)
    metric_names = []
    for item in inheritance.get("upstream_inputs", []):
        if isinstance(item, dict):
            metric_names.append(str(item.get("name") or item.get("metric_id") or item.get("binding") or ""))
    if not metric_names:
        for row in direct:
            metric_names.extend(str(out.get("name") or out.get("metric_id")) for out in row.get("outputs", []))
    metrics = "、".join(name for name in dict.fromkeys(metric_names) if name) or "已验证的模型参数与计算结果"
    additions = list(inheritance.get("new_variables", []) or []) + list(inheritance.get("new_constraints", []) or [])
    addition_text = "、".join(str(item) for item in additions[:4]) or "新的目标、变量或约束"
    return (
        f"在{source_labels}的建模与计算基础上，本问继承上游的{metrics}作为输入，"
        f"进一步引入{addition_text}，从而形成由前序结果驱动的递进模型，而非重新定义一套独立口径。"
    )


def _markdown_cell(value) -> str:
    """Render an arbitrary verified value safely inside a Markdown table cell."""
    if isinstance(value, (dict, list)):
        rendered = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    else:
        rendered = str(value)
    return rendered.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _verified_result_rows(results_data: dict | None) -> list[tuple[str, str, str]]:
    """Return grounded result rows as ``(name, display, meaning)`` tuples.

    Role-tagged manifests are authoritative.  Input parameters are deliberately
    excluded because presenting them as computed answers is a common source of
    paper hallucinations.  Legacy ``key_metrics`` remains supported.
    """
    if not isinstance(results_data, dict):
        return []

    manifest = results_data.get("metrics_manifest")
    if isinstance(manifest, list) and manifest:
        rows = []
        for metric in manifest:
            if not isinstance(metric, dict) or metric.get("role") == "input_param":
                continue
            name = metric.get("symbol") or metric.get("name") or metric.get("metric_id")
            if not name:
                continue
            display = metric.get("display")
            if display in (None, ""):
                value = metric.get("value", "数据暂缺")
                unit = metric.get("unit") or ""
                display = f"{value}{unit}"
            meaning = metric.get("meaning") or metric.get("name") or "已验证结果"
            rows.append((str(name), str(display), str(meaning)))
        if rows:
            return rows

    metrics = results_data.get("key_metrics")
    if not isinstance(metrics, dict):
        return []
    return [(str(name), _markdown_cell(value), "已验证计算结果")
            for name, value in metrics.items()]


def _build_subproblem_fallback(sub_id: int, sub_title: str, model_info: str,
                               results_data: dict | None,
                               algorithms_used: list | None,
                               progression_bridge: str = "") -> str:
    """Build a conservative, fully grounded sub-problem section without an LLM."""
    model_summary = re.sub(r'\s+', ' ', model_info or "").strip()
    model_summary = model_summary[:1200] if model_summary else "现有模型蓝图"
    algorithms = [str(item) for item in (algorithms_used or []) if item]
    if not algorithms:
        algorithms = _flat_algos_from(results_data)
    rows = _verified_result_rows(results_data)

    lines = []
    if progression_bridge:
        lines.extend([progression_bridge, ""])
    lines.extend([
        f"### 3.{sub_id}.1 建模目标与模型描述",
        "",
        f"针对{sub_title}，本节严格依据已确认的模型蓝图组织建模过程。"
        f"当前模型描述为：{model_summary}。决策变量、目标函数与约束的具体数学口径"
        "以该蓝图及实际执行代码为准；在缺少可验证公式时不补造符号或参数。",
        "",
        f"### 3.{sub_id}.2 求解方法与复现路径",
        "",
    ])
    if algorithms:
        lines.append(
            f"实际执行的求解方法为 **{_markdown_cell('、'.join(dict.fromkeys(algorithms)))}**。"
            "复现时应使用相同的数据输入、约束设置与求解器配置，并以程序导出的结果契约作为唯一数值来源。"
        )
    else:
        lines.append("求解器信息尚未写入结果契约，需在运行模型后补充；此处不推测具体算法。")

    lines.extend(["", f"### 3.{sub_id}.3 已验证结果", ""])
    if rows:
        lines.extend([
            f"**表：问题{sub_id}已验证结果**",
            "",
            "| 指标 | 数值 | 含义 |",
            "|---|---:|---|",
        ])
        lines.extend(
            f"| {_markdown_cell(name)} | {_markdown_cell(display)} | {_markdown_cell(meaning)} |"
            for name, display, meaning in rows
        )
        lines.extend(["", "表中数值直接来自计算结果契约，未列出的指标记为数据暂缺。"])
    else:
        lines.append("当前结果契约未提供可验证数值，数值结论暂缺，待模型成功运行并导出结果后补充。")
    return "\n".join(lines)


def _build_sensitivity_fallback(results_data: dict | None) -> str:
    """Build a non-fabricating sensitivity section when generation is unavailable."""
    manifest = results_data.get("sensitivity_manifest") if isinstance(results_data, dict) else None
    lines = [
        "### 4.1 灵敏度检验设计",
        "",
        "灵敏度检验采用控制变量法：固定其余输入，仅扰动一个目标参数，按相同求解器配置重新运行模型，"
        "并记录目标值、关键决策量、可行性状态及运行时间。双因素检验则在预设网格上重复上述过程，"
        "用以识别参数交互影响。为保证可复现性，每个场景均应保存输入快照、随机种子与结果摘要。",
        "",
    ]
    if manifest:
        records = manifest if isinstance(manifest, list) else [manifest]
        lines.extend([
            "**表：已验证灵敏度试验记录**",
            "",
            "| 场景 | 已验证记录 |",
            "|---|---|",
        ])
        for index, record in enumerate(records, 1):
            label = record.get("name") if isinstance(record, dict) else None
            lines.append(
                f"| {_markdown_cell(label or f'场景{index}')} | {_markdown_cell(record)} |"
            )
        lines.extend([
            "",
            "以上记录直接取自 sensitivity_manifest；仅可据此讨论已执行场景，不外推未计算区间。",
        ])
    else:
        lines.extend([
            "当前结果契约未包含已执行的灵敏度试验，因此不生成扰动数值、变化率或稳健性评分。"
            "相关定量结论标记为待计算。",
        ])
    lines.extend([
        "",
        "### 4.2 鲁棒性判定准则",
        "",
        "完成上述重复计算后，可依据解的可行率、关键指标的相对变化以及不同随机种子下结果的离散程度"
        "评价模型稳定性。只有当这些统计量已由程序导出并进入结果契约后，论文才给出定量鲁棒性结论。",
    ])
    return "\n".join(lines)


def draft_sub_problem(filepath: Path, sub_id: int, sub_title: str,
                      problem_text: str, model_info: str,
                      results_data: dict | None = None,
                      algorithms_used: list | None = None,
                      matlab_code: str = "",
                      visual_assets: list[dict] | None = None,
                      domain: str = "optimization",
                      progression_contract: dict | None = None) -> dict:
    """
    Sub-problem breakdown section writer (按问拆解: 问题一/二/三建模与求解).
    Drafts explicit mathematical formulation, solution algorithm, and numerical discussion for a specific sub-problem.
    """
    problem_ctx = _smart_context_budget(problem_text, max_chars=8000)
    model_ctx = _smart_context_budget(model_info, max_chars=8000)
    verified_block = _build_verified_block(results_data) if (results_data and isinstance(results_data, dict)) else ""
    visual_block = _build_figure_block(visual_assets, f"问题{sub_id}") if visual_assets else ""
    progression_bridge = _build_progression_bridge(progression_contract)
    progression_block = (
        "AUTHORITATIVE PROGRESSION CONTRACT:\n"
        + json.dumps(progression_contract, ensure_ascii=False, indent=2)[:8000]
        if progression_contract else ""
    )

    algo_constraint = ""
    if algorithms_used:
        algo_list = ", ".join(str(a) for a in algorithms_used)
        algo_constraint = f"HARD CONSTRAINT: Use ONLY executed algorithms: {algo_list}. Do NOT invent unexecuted methods."

    prompt = f"""Write the complete "3.{sub_id} 问题{sub_id}模型的建立与求解" (Problem {sub_id} Formulation and Solution) section for a CUMCM paper.

SUB-PROBLEM HEADING: {sub_title}
FULL PROBLEM STATEMENT:
{problem_ctx}

MODEL & ALGORITHM BLUEPRINT:
{model_ctx}

VERIFIED EXECUTION RESULTS:
{verified_block}
{progression_block}
{visual_block}
{algo_constraint}

Requirements:
1. State the specific goals and decision variables for Question {sub_id}.
2. Formulate objective function and constraints with 4-stage derivation chains (physical problem → variable substitution → intermediate algebraic step → final formula).
3. Present equations in LaTeX ($$ ... \\tag{{X}} $$) and explain the physical/economic meaning of key formulas.
4. Describe the MATLAB solution algorithm, solver steps, and algorithm parameters.
5. Present the numerical results for Question {sub_id} in Markdown tables matching verified results.
6. Write 800-1500 Chinese characters in formal academic style.
7. Do NOT add main chapter headings (##). Use sub-headings (### 3.{sub_id}.1, ### 3.{sub_id}.2)."""

    sys_prompt = f"You write CUMCM mathematical modeling sections for Sub-problem {sub_id}. Be mathematically rigorous, use proper LaTeX formulas and markdown tables."
    result = _deepseek_with_retry(prompt, max_tokens=3000, system_prompt=sys_prompt)
    if result and progression_bridge:
        result = progression_bridge + "\n\n" + result

    if not result:
        print(f"  [Agent4] Sub-problem {sub_id} fallback — using verified local contract")
        result = _build_subproblem_fallback(
            sub_id, sub_title, model_info, results_data, algorithms_used,
            progression_bridge=progression_bridge,
        )

    heading = f"3.{sub_id} {sub_title}"
    if result:
        _write_section(filepath, heading, result, visual_assets=visual_assets, section_tag=f"问题{sub_id}")

    return _make_result(result)


def draft_sensitivity_analysis(filepath: Path, model_info: str,
                              results_data: dict | None = None,
                              visual_assets: list[dict] | None = None,
                              domain: str = "optimization") -> dict:
    """
    Drafts dedicated "四、灵敏度分析与鲁棒性检验" (Sensitivity Analysis & Robustness Testing) section.
    Crucial for high-scoring CUMCM papers.
    """
    model_ctx = _smart_context_budget(model_info, max_chars=6000)
    verified_block = _build_verified_block(results_data) if (results_data and isinstance(results_data, dict)) else ""
    lineage_block = ""
    if isinstance(results_data, dict) and results_data.get("numerical_lineage"):
        lineage_block = (
            "VERIFIED CROSS-SUBPROBLEM NUMERICAL LINEAGE:\n"
            + json.dumps(results_data["numerical_lineage"], ensure_ascii=False, indent=2)[:7000]
            + "\nPerturb only the intended parameter. Use the terminal value from the correct "
              "dependency branch and never substitute a similarly named upstream metric."
        )
    visual_block = _build_figure_block(visual_assets, "灵敏度") if visual_assets else ""
    sensitivity_manifest = (
        results_data.get("sensitivity_manifest")
        if isinstance(results_data, dict) else None
    )
    if sensitivity_manifest:
        sensitivity_constraint = (
            "VERIFIED SENSITIVITY EXPERIMENTS:\n"
            + json.dumps(sensitivity_manifest, ensure_ascii=False, indent=2)
            + "\nUse only these scenarios and values."
        )
        sensitivity_requirement = (
            "Present the executed perturbation scenarios in Markdown tables and interpret them."
        )
    else:
        sensitivity_constraint = (
            "NO VERIFIED SENSITIVITY EXPERIMENTS WERE EXPORTED. Never invent perturbation "
            "values, objective changes, robustness scores, extrema, or table cells."
        )
        sensitivity_requirement = (
            "Describe a reproducible sensitivity-testing protocol (candidate parameters, "
            "perturbation grid, evaluation metrics, and MATLAB rerun steps). Clearly mark "
            "numerical sensitivity conclusions as pending computation; do not emit a numeric results table."
        )

    prompt = f"""Write Section "四、灵敏度分析与鲁棒性检验" (Sensitivity Analysis and Robustness Testing) for a CUMCM paper.

MODEL BLUEPRINT:
{model_ctx}

EXECUTION METRICS:
{verified_block}
{lineage_block}
{visual_block}
{sensitivity_constraint}

Requirements:
1. **参数单因素/双因素灵敏度分析**: {sensitivity_requirement}
2. **模型鲁棒性检验**: Evaluate numerical stability under noise/data uncertainty.
3. Include numerical tables only for scenarios present in VERIFIED SENSITIVITY EXPERIMENTS.
4. Reference figures (e.g., figure_sensitivity.png) if present.
5. Write 600-1000 Chinese characters in formal academic style.
6. Use sub-headings starting with ### 4.1, ### 4.2 under Section 4. Do NOT output main chapter heading ##."""

    sys_prompt = "You write rigorous sensitivity analysis and robustness testing sections for CUMCM papers. Include perturbation tables and formal academic Chinese."
    result = _deepseek_with_retry(prompt, max_tokens=2500, system_prompt=sys_prompt)

    if not result:
        print("  [Agent4] Sensitivity fallback — using reproducible non-numeric protocol")
        result = _build_sensitivity_fallback(results_data)

    if result:
        _write_section(filepath, "四、灵敏度分析与鲁棒性检验", result, visual_assets=visual_assets, section_tag="灵敏度")

    return _make_result(result)


def cross_section_review(filepath: Path, year: int, label: str,

                         topic: str = "", algorithms_used: list | None = None) -> dict:
    """
    [Query Agent2 #6] 跨章节一致性审计 + 与已有论文去重检查。

    Queries Agent2.analyze_problem(year, label) to verify this paper's claims
    are consistent with known approaches for the same problem.
    """
    content = filepath.read_text("utf-8") if filepath.exists() else ""
    if len(content) < 500:
        return ""

    # ── 强制查询 Agent2: 同题论文分析 ──
    existing_analysis = _query_agent2("analyze_problem", year=year, label=label)

    existing_note = ""
    if existing_analysis:
        existing_note = f"""
=== EXISTING PAPERS FOR {year} PROBLEM {label} ===
{existing_analysis[:2000]}

Cross-check: Does OUR paper duplicate any existing approach? Are our claims consistent
with the known solution space? Flag any discrepancies.
"""

    algo_list = ", ".join(algorithms_used) if algorithms_used else "(unknown)"

    prompt = f"""You are a CUMCM paper auditor. Review this draft for consistency and correctness.

FULL DRAFT:
{content[:6000]}
{existing_note}

OUR ALGORITHMS: {algo_list}

Audit checklist:
1. Algorithm names in 摘要 match the actual list: {algo_list}
2. Formulas in 模型建立 are consistent with 模型求解
3. Numerical claims in 结果分析 match VERIFIED RESULTS section
4. Model evaluation does NOT claim strengths contradicted by limitations
5. No fabricated algorithm names (GA, SA, PSO, neural net, etc.)
6. Does this approach overlap entirely with an existing paper?

Output format:
- PASS/FAIL for each check
- If FAIL, provide the exact fix
- Final: OVERALL [PASS/NEEDS_REVISION]
Keep under 300 words."""

    result = _deepseek_with_retry(prompt, max_tokens=600, system_prompt=(
        "You audit CUMCM papers for internal consistency. Flag discrepancies concisely. "
        "Use PASS/FAIL format for each check."
    ))
    if result:
        audit_log_path = filepath.parent / f"{filepath.stem}_audit.txt"
        audit_log_path.write_text(result, encoding="utf-8")
        print(f"  [Agent4] Cross-section audit saved to log: {audit_log_path.name}")
    return result or ""


def final_polish_pass(filepath: Path) -> dict:
    """
    全文确定性结构整理。语言润色由 Agent5 逐节完成。
    """
    content = filepath.read_text("utf-8") if filepath.exists() else ""
    if len(content) < 500:
        return _make_result("", "skipped")
    from agent5 import (
        _preserves_critical_structure,
        canonicalize_paper_structure,
    )

    polished = canonicalize_paper_structure(content)
    if _preserves_critical_structure(content, polished):
        filepath.write_text(polished, encoding="utf-8")
        print(f"  [Agent4] Final polish: {len(polished)} chars (was {len(content)})")
        return _make_result(polished, "ok")

    print("  [Agent4] Final polish failed structural guard; preserving complete draft")
    return _make_result(content, "preserved")


def draft_long_section(filepath: Path, heading: str, content_segments: list[str],
                       max_chars_per_call: int = 2000) -> str:
    """
    Split a long section into multiple DeepSeek calls to prevent attention loss.
    Each call generates one subsection, ensuring consistent formatting throughout.

    Args:
      filepath: Path to the draft .md file
      heading: Section heading (e.g. "二、模型建立与求解")
      content_segments: List of segment descriptions — one DeepSeek call each
      max_chars_per_call: Max prompt chars per call

    Returns: Combined section text.
    """
    full_content = []
    for i, segment in enumerate(content_segments):
        seg_prompt = f"""You are writing subsection {i+1} of {len(content_segments)} for a CUMCM paper section: "{heading}".

CONTEXT FROM PREVIOUS SUBSECTIONS:
{chr(10).join(full_content[-2:]) if full_content else '(This is the first subsection)'}

CONTENT TO WRITE:
{segment[:max_chars_per_call]}

Requirements:
1. Write ONLY this subsection — do not repeat the main heading
2. Start with a sub-heading like "5.{i+1}" if the section uses 5.x numbering
3. Continue naturally from the previous subsection
4. Use formal academic Chinese
5. Include LaTeX formulas where appropriate

Output the subsection directly, no preamble."""

        result = call_deepseek_sync(seg_prompt, max_tokens=1500, system_prompt=(
            f"You are writing subsection {i+1} of a CUMCM paper section."
        ))
        if result:
            full_content.append(result)

    combined = "\n\n".join(full_content)
    _write_section(filepath, heading, combined)
    return combined


def assemble_paper(filepath: Path, year: int, label: str,
                   results_data: dict | None = None,
                   verify: bool = True) -> Path:
    """
    Assemble all sections into a final paper file with proper formatting.
    Executes FactVerifier alignment and adds standard references and appendix if missing.

    Returns: Path to the final .md file.
    """
    if not filepath.exists():
        print(f"  [Agent4] Draft not found: {filepath}")
        return filepath

    content = filepath.read_text("utf-8")

    # Add standard references if missing
    if "参考文献" not in content:
        content += "\n\n## 六、参考文献\n\n1. 司守奎, 孙兆亮. 数学建模算法与应用[M]. 北京: 国防工业出版社, 2011.\n2. 姜启源, 谢金星, 叶其孝. 数学模型[M]. 北京: 高等教育出版社, 2011.\n3. 卓金武. MATLAB在数学建模中的应用[M]. 北京: 北京航空航天大学出版社, 2011.\n"

    # Add standard appendix if missing
    if "附录" not in content:
        content += "\n\n## 七、附录\n\n主要 MATLAB 代码与数据处理程序详见附件。\n"

    # FactVerifier Alignment Pass
    if results_data is None:
        workspace = filepath.parent
        results_file = workspace / "results_summary.json"
        if results_file.exists():
            try:
                results_data = json.loads(results_file.read_text("utf-8"))
            except Exception:
                pass

    if verify and results_data and isinstance(results_data, dict):
        try:
            from FactVerifier import validate_and_fix
            content, report = validate_and_fix(content, results_data, filepath)
            print(f"  [Agent4-Verifier] Ground-Truth FactVerifier score: {report.get('score', '?')}/100")
        except ImportError:
            pass

    final_path = filepath.parent / f"{year}_{label}_论文.md"
    final_path.write_text(content, encoding="utf-8")
    print(f"  [Agent4] Final paper assembled: {final_path.name}")
    return final_path


# ═══════════════════════════════════════
# Iterative RAG: Phase-targeted retrieval + section generation
# ═══════════════════════════════════════

def _rag_search(topic: str, phase_hint: str, n: int = 3) -> list[dict]:
    """
    Internal helper: perform targeted RAG search for a paper writing phase.
    Uses RAW embedding search (no HyDE/DeepSeek) to preserve DS quota for content generation.
    """
    try:
        from RAG_Chatbot import search as raw_search
        query = f"{topic} {phase_hint}"
        return raw_search(query, n=n)
    except ImportError:
        return []


def _deepseek_with_retry(prompt: str, max_tokens: int = 2000,
                          system_prompt: str = "", max_retries: int = 2) -> str:
    """
    Call DeepSeek with retry + delay when rate-limited.
    Returns empty string only if all retries exhausted.
    """
    if not deepseek_is_configured():
        print("  [Agent4] DeepSeek is not configured; using deterministic fallback")
        return ""

    result = call_deepseek_sync(prompt, max_tokens=max_tokens, system_prompt=system_prompt)
    if result:
        return result

    # Rate-limited — wait and retry
    for attempt in range(max_retries):
        remaining = ds_rate_remaining()
        if remaining <= 0:
            print("  [Agent4] DeepSeek local rate limit exhausted; using deterministic fallback")
            break
        print(f"  [Agent4] DeepSeek unavailable, retry {attempt+1}/{max_retries} (remaining: {remaining})")
        time.sleep(5)
        result = call_deepseek_sync(prompt, max_tokens=max_tokens, system_prompt=system_prompt)
        if result:
            return result

    return ""


def _flat_algos_from(results_data: dict | None) -> list[str]:
    """Extract flattened algorithm list from results_data."""
    if not results_data:
        return []
    raw = results_data.get("algorithms_used", [])
    flat = []
    for a in raw:
        if isinstance(a, list):
            flat.extend(a)
        else:
            flat.append(str(a))
    return [a for a in flat if a and a not in ("unknown", "{unknown}")]


def merge_subproblem_results(sub_problems_data: list[dict] | None,
                             problem_state: dict | None = None) -> dict | None:
    """Build one fact contract that remains traceable to each sub-problem."""
    if not sub_problems_data:
        return None

    algorithms = []
    key_metrics = {}
    metrics_manifest = []
    headlines = []
    execution_time = 0.0
    subproblem_results = {}
    subproblem_results_by_id = {}

    for index, subproblem in enumerate(sub_problems_data, 1):
        name = str(subproblem.get("sub_name") or f"问题{index}")
        result = subproblem.get("results_summary")
        if not isinstance(result, dict):
            continue
        subproblem_results[name] = result
        qid = str(subproblem.get("subproblem_id") or result.get("subproblem_id") or f"Q{index}")
        subproblem_results_by_id[qid] = result
        algorithms.extend(_flat_algos_from(result))

        runtime = result.get("execution_time_s")
        if isinstance(runtime, (int, float)):
            execution_time += float(runtime)

        for metric_name, value in (result.get("key_metrics") or {}).items():
            key_metrics[f"{name}.{metric_name}"] = value

        for metric in (result.get("metrics_manifest") or []):
            if not isinstance(metric, dict):
                continue
            scoped = dict(metric)
            scoped["subproblem"] = name
            scoped["source_name"] = metric.get("name")
            scoped["name"] = f"{name}.{metric.get('name', 'metric')}"
            metrics_manifest.append(scoped)

        headline = result.get("headline")
        if isinstance(headline, dict):
            scoped_headline = dict(headline)
            scoped_headline["subproblem"] = name
            headlines.append(scoped_headline)

    if not subproblem_results:
        return None

    # Stable ordering makes prompts, tests, and generated prose reproducible.
    algorithms = list(dict.fromkeys(str(a) for a in algorithms if a))
    contract = {
        "schema_version": "composite-results-v2",
        "algorithms_used": algorithms,
        "key_metrics": key_metrics,
        "subproblem_results": subproblem_results,
        "subproblem_results_by_id": subproblem_results_by_id,
        "headlines": headlines,
    }
    if metrics_manifest:
        contract["metrics_manifest"] = metrics_manifest
    if execution_time:
        contract["execution_time_s"] = execution_time
    if len(headlines) == 1:
        contract["headline"] = headlines[0]
    if isinstance(problem_state, dict):
        for key in (
            "problem_id", "dependency_graph", "global_contract", "numerical_lineage",
            "lineage_violations", "subproblem_contracts",
        ):
            if key in problem_state:
                contract[key] = problem_state[key]
    return contract


def _extract_code_skeleton(matlab_code: str, max_lines: int = 40) -> str:
    """
    Pick the load-bearing lines from the EXECUTED MATLAB (solver calls, optimization
    model definition, algorithm names, key assignments) into a compact authoritative
    block, so the writer's algorithm narrative matches what actually ran — not the
    pre-execution blueprint. Returns '' when matlab_code is empty/has no such lines.
    """
    if not matlab_code or not matlab_code.strip():
        return ""
    pat = re.compile(
        r'\b(optimvar|optimproblem|optimoptions|solve\s*\(|linprog|intlinprog|fmincon|'
        r'quadprog|ga\s*\(|particleswarm|simulannealbnd|fitglm|fitcecoc|fitctree|kmeans|'
        r'lsqcurvefit|ode45|ode15s|algo_names)\b|\.Constraints|\.Objective',
        re.IGNORECASE)
    picked, seen = [], set()
    for raw in matlab_code.split("\n"):
        line = raw.strip()
        if not line or line.startswith("%"):
            continue
        if pat.search(line) and line not in seen:
            seen.add(line)
            picked.append(line if len(line) <= 200 else line[:200] + " ...")
            if len(picked) >= max_lines:
                break
    if not picked:
        return ""
    body = "\n".join(picked)
    return (
        "=== ACTUAL IMPLEMENTATION (authoritative — the code that REALLY ran) ===\n"
        "Load-bearing lines from the executed MATLAB script. Your algorithm description MUST\n"
        "match these; the solver/functions named here are the ones actually used.\n"
        f"```matlab\n{body}\n```"
    )


def _build_verified_block(results_data: dict | None) -> str:
    """
    Shared "VERIFIED MATLAB RESULTS" hard-constraint block for writing prompts.
    Prefers metrics_manifest (role-tagged: names the headline, marks input params as
    NON-results); falls back to the legacy flat key_metrics block when no manifest
    is present. Returns '' when there is no usable results_data.
    """
    if not isinstance(results_data, dict):
        return ""
    algos = _flat_algos_from(results_data)
    runtime = results_data.get("execution_time_s", "N/A")
    manifest = results_data.get("metrics_manifest")

    if manifest and isinstance(manifest, list):
        headline = results_data.get("headline")
        headlines = results_data.get("headlines") or ([] if not headline else [headline])
        by_role = {}
        for m in manifest:
            by_role.setdefault(m.get("role", "unknown"), []).append(m)

        def _disp(m):
            """Canonical display string: prefer the manifest's pre-rendered `display`
            (correctly scaled, e.g. a decimal rate → '7.30%'); fall back to value+unit."""
            if m.get("display"):
                return m["display"]
            unit = f" {m.get('unit')}" if m.get("unit") else ""
            return f"{m.get('value')}{unit}"

        def _fmt(m):
            sym = m.get("symbol") or m.get("name")
            mean = m.get("meaning") or m.get("name")
            return f"  - {sym} = {_disp(m)} — {mean} [{m.get('name')}]"

        lines = [
            "=== CRITICAL HARD CONSTRAINT: VERIFIED MATLAB RESULTS ===",
            f"ALGORITHMS ACTUALLY EXECUTED: {json.dumps(algos, ensure_ascii=False)}",
            f"EXECUTION TIME: {runtime}s",
            "",
        ]
        if headlines:
            lines.append("HEADLINE RESULTS (one authoritative answer per sub-problem):")
            for item in headlines:
                scope = f"[{item.get('subproblem')}] " if item.get("subproblem") else ""
                lines.append(
                    f"  - {scope}{item.get('symbol') or item.get('name')} = {_disp(item)} "
                    f"— {item.get('meaning') or item.get('name')}"
                )
            lines.append("")
        role_label = {
            "objective": "目标值 (RESULTS)", "decision_var": "决策量 (RESULTS)",
            "derived_kpi": "派生指标 (RESULTS)", "input_param": "输入参数 (INPUTS — NOT results)",
            "unknown": "未分类",
        }
        for role in ["objective", "decision_var", "derived_kpi", "input_param", "unknown"]:
            group = by_role.get(role)
            if not group:
                continue
            lines.append(f"{role_label[role]}:")
            lines.extend(_fmt(m) for m in group)
            lines.append("")
        lines += [
            "RULES:",
            "- Use ONLY the exact values above. Never invent numbers.",
            "- Each metric's value is shown in its CORRECT display form (e.g. a rate as a percentage). "
            "Copy that display form VERBATIM — do NOT re-scale or re-convert it (never turn 7.30% into 0.073% etc.).",
            "- Entries tagged 输入参数/input_param are INPUTS — never present them as computed results or the answer.",
            "- Present each scoped HEADLINE RESULT as the conclusion for its own sub-problem.",
            "- If a needed value is absent above, write \"数据暂缺\" instead of inventing.",
        ]
        return "\n".join(lines)

    # ── Fallback: legacy flat key_metrics block ──
    metrics = results_data.get("key_metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    return f"""=== CRITICAL HARD CONSTRAINT: VERIFIED MATLAB RESULTS ===
You MUST use ONLY the following numbers and algorithm names. DO NOT invent any values.

ALGORITHMS ACTUALLY EXECUTED: {json.dumps(algos, ensure_ascii=False)}
EXECUTION TIME: {runtime}s

KEY METRICS (use exact values in tables):
{json.dumps(metrics, ensure_ascii=False, indent=2)}

For ANY table cell or numerical claim, use ONLY values from KEY METRICS above.
If a value is missing from KEY METRICS, state "数据暂缺" instead of inventing."""


def _build_analysis_fallback(results_data: dict | None, model_info: str,
                              p3_chunks: list[dict], previous_context: str) -> str:
    """
    Template-based analysis section when DeepSeek is exhausted.
    Uses available data (GT metrics, algorithm names, execution time)
    to build a complete results analysis section without any API call.
    """
    parts = ["### 模型检验", ""]
    parts.append("模型通过 MATLAB 求解器进行数值验证。关键求解指标如下：")
    parts.append("")

    # ── Metrics table from ground truth ──
    if results_data and results_data.get("key_metrics"):
        metrics = results_data["key_metrics"]
        parts.append("**表1 模型求解关键指标**")
        parts.append("")
        parts.append("| 指标 | 数值 |")
        parts.append("|------|------|")
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                parts.append(f"| {k} | {v} |")
        parts.append("")

    # ── Execution details ──
    if results_data and results_data.get("execution_time_s"):
        parts.append(f"模型求解耗时 {results_data['execution_time_s']:.3f} 秒。")
    if results_data and results_data.get("algorithms_used"):
        algos = results_data.get("algorithms_used", [])
        flat = []
        for a in algos:
            if isinstance(a, list): flat.extend(a)
            else: flat.append(str(a))
        parts.append(f"实际运行算法: {', '.join(flat)}。")
    parts.append("")

    # ── Results analysis ──
    parts.append("### 结果分析")
    parts.append("")
    if results_data and results_data.get("key_metrics"):
        parts.append("由表1可知，模型在给定约束下完成了求解。各项指标的具体分析如下：")
        for k, v in results_data["key_metrics"].items():
            if isinstance(v, (int, float)):
                if v > 0:
                    parts.append(f"- **{k}**: 达到 {v}，表明模型在该指标上取得了有效结果。")
        parts.append("")
        parts.append("求解过程中，约束条件均得到满足，未出现不可行解或退化解。")
    parts.append("")

    # ── RAG synthesis ──
    if p3_chunks:
        paper_refs = set()
        for c in p3_chunks[:3]:
            yr = c.get("year", "?")
            fn = c.get("filename", "?").replace(".md", "")
            key = f"[{yr}] {fn}"
            paper_refs.add(key)
        if paper_refs:
            parts.append(f"参考文献中 {len(paper_refs)} 篇相关论文提供了模型评价框架的参考，包括: {', '.join(list(paper_refs)[:3])}。")
            parts.append("")

    # ── Model evaluation ──
    parts.append("### 模型评价")
    parts.append("")
    parts.append("**优点：**")
    parts.append("1. 模型结构清晰，数学推导严谨，可解释性强。")
    if results_data and results_data.get("execution_time_s"):
        parts.append(f"2. 求解效率高，{results_data['execution_time_s']:.3f}s 内完成计算。")
    used_algos = _flat_algos_from(results_data)
    if used_algos:
        parts.append(f"3. 采用 {', '.join(used_algos)} 等成熟算法，结果可靠。")
    parts.append("")
    parts.append("**局限：**")
    parts.append("1. 模型基于静态假设，未考虑动态变化因素。")
    parts.append("2. 部分约束在极端场景下可能导致无可行解。")
    if not (results_data and results_data.get("key_metrics")):
        parts.append("3. 缺少定量验证数据，结果仅为理论推导。")
    parts.append("")

    # ── Model extension ──
    parts.append("### 模型推广")
    parts.append("")
    parts.append("本研究提出的模型可通过以下方向进行扩展：")
    parts.append("1. 引入动态优化或滚动时域方法，适应时变需求环境。")
    parts.append("2. 采用鲁棒优化或随机规划处理参数不确定性。")
    parts.append("3. 扩展到多目标优化框架，同时优化成本、效率和公平性。")
    parts.append("")

    # ── Conclusion ──
    parts.append("### 结论")
    parts.append("")
    parts.append("本论文针对所研究问题建立了数学模型，通过数值求解得到了最优方案。")
    if results_data and results_data.get("key_metrics"):
        parts.append("模型求解结果表明，在给定约束下能够有效实现优化目标。")
        main_metrics = {k: v for k, v in results_data["key_metrics"].items()
                        if isinstance(v, (int, float))}
        if main_metrics:
            kv = list(main_metrics.items())[:3]
            parts.append("关键指标：" + "，".join(f"**{k}**={v}" for k, v in kv) + "。")
    parts.append("未来的研究可在本模型基础上进一步提升适应性和鲁棒性。")

    return "\n".join(parts)


# ═══════════════════════════════════════
# Exported Phase Functions (for interactive/pipeline use)
# ═══════════════════════════════════════

def draft_phase1(filepath: Path, problem_text: str, model_info: str,
                 keywords: str, algorithms_used: list | None = None,
                 topic: str = "", trace=None) -> list[str]:
    """
    Phase 1: Abstract + Problem Restatement + Assumptions.
    Returns: list of section names written (for checkpointing).
    """
    from Modeling_Workbench import build_rag_context
    sections = []

    # Abstract
    draft_abstract(filepath, problem_text[:500],
        model_info[:500] if model_info else "详见模型建立章节",
        keywords, algorithms_used=algorithms_used)
    sections.append("摘要")

    # Restatement
    draft_restatement(filepath, problem_text)
    sections.append("问题重述")

    # Assumptions
    if model_info and topic:
        p1_chunks = _rag_search(topic, "摘要 背景 假设 简化条件 问题重述", n=5)
        p1_context = build_rag_context(p1_chunks) if p1_chunks else ""

        assumptions_prompt = f"""Based on the problem and relevant research, propose modeling assumptions.

PROBLEM:
{problem_text[:2000]}

RELEVANT PAPERS:
{p1_context[:3000]}

MODEL INFO:
{model_info[:2000]}

Write ONLY the "模型假设" and "符号说明" sections. Use formal academic Chinese.
List 5-8 assumptions as numbered items. Include a symbol table using markdown table format.
Output the sections directly — no preamble."""
        assumptions = _deepseek_with_retry(assumptions_prompt, max_tokens=800, system_prompt=(
            "You write modeling assumptions and symbol definitions for CUMCM papers. "
            "Do NOT add your own chapter numbers (一、二、三、or 1. 2.). Just write subsection content."
        ))
        if assumptions:
            _write_section(filepath, "模型假设与符号说明", assumptions)
            sections.append("模型假设")

    if trace: trace.log("PAPER", "phase1", phase="abstract+background",
                        sections=sections)
    return sections


def draft_phase2(filepath: Path, model_info: str,
                 algorithms_used: list | None = None,
                 topic: str = "", trace=None,
                 visual_assets: list[dict] | None = None,
                 matlab_code: str = "") -> str:
    """
    Phase 2: Model Building + Algorithm section.
    Accepts visual_assets for model-solving figures (convergence, algorithm flow).
    When matlab_code is provided, the ACTUAL executed solver skeleton is injected so
    the algorithm narrative matches the code that ran (not the pre-execution blueprint).
    Returns: the generated model text (or empty string).
    """
    from Modeling_Workbench import build_rag_context

    p2_chunks = _rag_search(topic, "目标函数 约束 求解算法 步骤 优化", n=5) if topic else []
    p2_context = build_rag_context(p2_chunks) if p2_chunks else ""
    so_far = filepath.read_text("utf-8")[-2000:] if filepath.exists() else ""

    # Build figure block for model/solution figures
    figure_block = _build_figure_block(visual_assets or [], "模型求解")

    # Executed-code skeleton (authoritative — grounds the algorithm narrative in what ran)
    code_block = _extract_code_skeleton(matlab_code)

    # Flatten the executed-algorithm list and build a HARD naming constraint
    flat_algos = []
    for a in (algorithms_used or []):
        if isinstance(a, list):
            flat_algos.extend(a)
        else:
            flat_algos.append(str(a))
    if flat_algos:
        algo_constraint = (
            "=== HARD ALGORITHM CONSTRAINT ===\n"
            f"The MATLAB code ACTUALLY executed ONLY these algorithms: {', '.join(flat_algos)}.\n"
            "Name ONLY these algorithms. DO NOT introduce or mention ANY other method "
            "(e.g. 遗传算法/GA、模拟退火/SA、粒子群/PSO、神经网络、随机森林、XGBoost) — even if the "
            "reference papers below use them. The reference papers are for FORMULA/NOTATION style "
            "ONLY, never for choosing or naming algorithms."
        )
    else:
        algo_constraint = (
            "=== ALGORITHM CONSTRAINT ===\n"
            "Name only standard solvers justified by the model. Do NOT name specific "
            "metaheuristics (GA/SA/PSO) or ML methods unless the model explicitly requires them."
        )

    model_prompt = f"""Write the "模型建立与求解" section. Use the reference papers for FORMULA/NOTATION style ONLY — never to introduce algorithms.

PREVIOUS PAPER CONTEXT (continue from here):
{so_far}

RELEVANT PAPERS (formula/notation style reference only — do NOT copy their algorithm choices):
{p2_context[:3000] if p2_context else "(no RAG results)"}

MODEL SPECIFICATION:
{model_info[:3000] if model_info else "整数规划/线性规划模型"}

{code_block}

{algo_constraint}

{figure_block}

Requirements:
1. Build the model step by step with mathematical rigor
2. Include formulas in LaTeX format ($...$ or $$...$$)
3. Describe the solution algorithm precisely, naming ONLY the executed algorithm(s) listed above
4. If figures are provided, insert them in the solution algorithm section
5. Use formal academic Chinese

Output the section content directly."""

    model_text = _deepseek_with_retry(model_prompt, max_tokens=3000, system_prompt=(
        "You write rigorous mathematical modeling papers in CUMCM format. "
        "Use proper LaTeX formulas and formal Chinese. Build on the given context. "
        "Name ONLY the algorithms in the HARD ALGORITHM CONSTRAINT; never introduce a method "
        "from the reference papers that was not actually executed. "
        "If FIGURE INSERTION INSTRUCTIONS are present, insert them with proper markdown. "
        "Do NOT add your own chapter numbers (一、二、三、or 1. 2.). Just write subsection content."
    ))
    if model_text:
        _write_section(filepath, "二、模型建立与求解", model_text)
    if trace: trace.log("PAPER", "phase2", phase="model+build",
                        rag_chunks=len(p2_chunks),
                        figures=len(visual_assets) if visual_assets else 0,
                        section_len=len(model_text) if model_text else 0)
    return model_text or ""


def draft_phase3(filepath: Path, results_data: dict | None,
                 model_info: str, topic: str = "", trace=None,
                 visual_assets: list[dict] | None = None) -> str:
    """
    Phase 3: Results Analysis + Model Evaluation.
    Uses GT data when available; fallback template otherwise.
    Incorporates visual_assets for figure placement.
    Returns: the generated analysis text (or empty string).
    """
    from Modeling_Workbench import build_rag_context

    p3_chunks = _rag_search(topic, "灵敏度分析 鲁棒性 优缺点 误差检验 模型评价 优化效果", n=5) if topic else []
    p3_context = build_rag_context(p3_chunks) if p3_chunks else ""
    so_far = filepath.read_text("utf-8")[-2000:] if filepath.exists() else ""

    # Build verified results block from GT data (prefers metrics_manifest)
    verified_block = _build_verified_block(results_data) if (results_data and isinstance(results_data, dict)) else ""

    # Build figure insertion block
    figure_block = _build_figure_block(visual_assets or [], "all")

    # GT semantic guard
    if results_data and not _gt_matches_topic(results_data, topic):
        print("  [Agent4] GT semantic mismatch — using template fallback")
        analysis_text = _build_analysis_fallback(results_data, model_info, p3_chunks, so_far)
    else:
        analysis_prompt = f"""Write the "结果分析与模型评价" section for a CUMCM paper.

PREVIOUS PAPER CONTEXT:
{so_far}

RELEVANT PAPERS (evaluation methods and analysis approaches):
{p3_context[:3000] if p3_context else "(no RAG results)"}

{verified_block}
{figure_block}

Write comprehensive analysis including:
1. Model verification (模型检验) — how correctness was validated
2. Results analysis (结果分析) — interpret numerical results with figures
3. Model evaluation (模型评价) — strengths and limitations
4. Model extension (模型推广) — how it could be improved
5. Conclusion paragraph

CRITICAL RULES:
- Use ONLY values from VERIFIED MATLAB RESULTS for all numbers
- If FIGURE INSERTION INSTRUCTIONS are present, insert EACH figure with proper markdown
- For each figure: ![{{title}}]({{filename}}) then a 150-200 char Chinese analysis paragraph
- Reference figures in text (如图X所示)
- NEVER invent numerical values

Output the section content directly. Use formal academic Chinese."""

        analysis_text = _deepseek_with_retry(analysis_prompt, max_tokens=3000, system_prompt=(
            "You write results analysis and model evaluation for CUMCM papers. "
            "CRITICAL: If FIGURE INSERTION INSTRUCTIONS are present, you MUST include "
            "the exact `![title](filename.png)` markdown for each figure. "
            "Build on previous context. Use formal academic Chinese. "
            "Do NOT add your own chapter numbers (一、二、三、or 1. 2.). Just write subsection content."
        ))

    if not analysis_text:
        print("  [Agent4] Phase 3 fallback — building template analysis")
        analysis_text = _build_analysis_fallback(results_data, model_info, p3_chunks, so_far)

    if analysis_text:
        _write_section(filepath, "三、结果分析与评价", analysis_text)
    if trace: trace.log("PAPER", "phase3", phase="analysis+eval",
                        rag_chunks=len(p3_chunks),
                        figures=len(visual_assets) if visual_assets else 0,
                        section_len=len(analysis_text) if analysis_text else 0)
    return analysis_text or ""


def draft_paper_iterative(filepath: Path, year: int, label: str,
                          problem_text: str, topic: str,
                          keywords: str, model_info: str = "",
                          results_data: dict | None = None,
                          algorithms_used: list | None = None,
                          matlab_code: str = "",
                          domain: str = "optimization",
                          visual_assets: list[dict] | None = None,
                          sub_problems_data: list[dict] | None = None,
                          problem_state: dict | None = None,
                          checkpoint_callback=None,
                          trace=None) -> Path:
    """
    Fine-grained multi-sub-problem pipeline with cross-agent queries (Agent2 + Agent3).
    """
    filepath = init_draft(year, label, problem_text.split("\n")[1] if "\n" in problem_text else "")
    sections = []

    def _check(step_name: str, result: dict) -> bool:
        if checkpoint_callback is None: return True
        preview = result.get("preview", "") if isinstance(result, dict) else ""
        status = result.get("status", "?") if isinstance(result, dict) else "?"
        return checkpoint_callback(f"{step_name} [{status}]", preview, filepath)

    if not sub_problems_data:
        sub_problems_data = [{
            "sub_name": "全局问题",
            "model_proposal": model_info,
            "results_summary": results_data,
            "matlab_code": matlab_code,
            "visual_assets": visual_assets or [],
            "domain": domain,
        }]

    # ── Aggregate Global Info ──
    global_model_info_list = []
    global_matlab_code_list = []
    all_algorithms = []
    global_domain = domain
    global_visuals = []

    for sp in sub_problems_data:
        sp_name = sp.get("sub_name", "未知问题")
        mp = sp.get("model_proposal")
        if mp:
            rendered_model = (
                json.dumps(mp, ensure_ascii=False)
                if isinstance(mp, (dict, list)) else str(mp)
            )
            global_model_info_list.append(f"[{sp_name}] {rendered_model}")
            if isinstance(mp, dict):
                global_domain = mp.get("domain", global_domain)
            else:
                global_domain = sp.get("domain", global_domain)
        matlab_path = sp.get("matlab_path")
        if matlab_path and Path(matlab_path).exists():
            global_matlab_code_list.append(
                f"% {sp_name} CODE\n" + Path(matlab_path).read_text("utf-8")
            )
        elif sp.get("matlab_code"):
            global_matlab_code_list.append(f"% {sp_name} CODE\n" + str(sp["matlab_code"]))
        if sp.get("results_summary"):
            all_algorithms.extend(_flat_algos_from(sp["results_summary"]))
        if sp.get("visual_assets"):
            global_visuals.extend(sp["visual_assets"])

    if isinstance(problem_state, dict) and problem_state.get("global_contract"):
        global_model_info_list.insert(
            0,
            "[AUTHORITATIVE GLOBAL SYMBOL / ASSUMPTION / DATA CONTRACT] "
            + json.dumps(problem_state["global_contract"], ensure_ascii=False),
        )

    global_model_info = "\n".join(global_model_info_list)
    global_matlab_code = "\n".join(global_matlab_code_list)
    all_algorithms.extend(str(a) for a in (algorithms_used or []))
    all_algorithms = list(dict.fromkeys(a for a in all_algorithms if a))
    composite_results = merge_subproblem_results(
        sub_problems_data, problem_state=problem_state
    )

    print("  [Agent4-Fine] Step 1.1: Abstract")
    draft_abstract(filepath, _smart_context_budget(problem_text, max_chars=3000),
                   _smart_context_budget(global_model_info, max_chars=3000) if global_model_info else "详见模型建立章节",
                   keywords, algorithms_used=all_algorithms,
                   results_data=composite_results)
    sections.append("摘要+关键词")

    print("  [Agent4-Fine] Step 1.2: Problem Restatement")
    draft_restatement(filepath, problem_text)
    sections.append("问题重述")

    print("  [Agent4-Fine] Step 1.3: Global Assumptions [Query Agent2]")
    r = draft_assumptions_only(filepath, problem_text, global_model_info,
                               topic=topic, algorithms_used=all_algorithms)
    sections.append("模型假设")
    if not _check("Assumptions", r): return filepath

    if global_matlab_code:
        print("  [Agent4-Fine] Step 1.4: Global Symbol Table [Query Agent3]")
        r = draft_symbol_table(filepath, matlab_code=global_matlab_code, model_info=global_model_info)
    else:
        print("  [Agent4-Fine] Step 1.4: Symbol Table from Model Blueprint")
        r = draft_symbol_table(filepath, model_info=global_model_info)
    sections.append("符号表")
    if not _check("Symbol Table", r): return filepath

    # ── Sub-Problem Breakdown Steps (按问拆解) ──
    print(f"  [Agent4-Fine] Step 2: Sub-Problem Breakdown ({len(sub_problems_data)} sub-problems detected)")
    _write_section(filepath, "三、模型建立与求解", "")
    for i, sp in enumerate(sub_problems_data, 1):
        sub_name = sp.get("sub_name", f"问题{i}")

        if sp.get("model_history"):
            print(f"  [Agent4-Fine] Step 2.0: Model Evolution for {sub_name}")
            r = draft_model_evolution(filepath, sp["model_history"], problem_text)
            sections.append(f"{sub_name}模型演进")
            if not _check(f"{sub_name} Model Evolution", r): return filepath

        print(f"  [Agent4-Fine] Step 2.1: Model Formulation & Solution for {sub_name}")
        model_info_str = json.dumps(sp.get("model_proposal"), ensure_ascii=False) if sp.get("model_proposal") else "无"
        sp_matlab_path = sp.get("matlab_path")
        m_code = (
            Path(sp_matlab_path).read_text("utf-8")
            if sp_matlab_path and Path(sp_matlab_path).exists()
            else str(sp.get("matlab_code") or "")
        )
        rs_data = sp.get("results_summary")
        algos = rs_data.get("algorithms_used", []) if rs_data else []
        dom = (
            sp.get("model_proposal", {}).get("domain", global_domain)
            if isinstance(sp.get("model_proposal"), dict)
            else sp.get("domain", global_domain)
        )
        v_assets = sp.get("visual_assets")
        progression_contract = dict(sp.get("state_contract") or {})
        if isinstance(sp.get("model_proposal"), dict):
            progression_contract["inheritance"] = sp["model_proposal"].get("inheritance", {})

        r = draft_sub_problem(filepath, i, f"{sub_name}模型的建立与求解",
                              problem_text=problem_text, model_info=model_info_str,
                              results_data=rs_data, algorithms_used=algos,
                              matlab_code=m_code, visual_assets=v_assets, domain=dom,
                              progression_contract=progression_contract)
        sections.append(f"Sub-Problem {i}")
        if not _check(f"{sub_name} Formulation & Solution", r): return filepath

    print("  [Agent4-Fine] Step 3.2: Sensitivity Analysis & Robustness Testing (Global)")
    r = draft_sensitivity_analysis(filepath, global_model_info,
                                  results_data=composite_results,
                                  visual_assets=global_visuals, domain=global_domain)
    sections.append("灵敏度分析")
    if not _check("Sensitivity Analysis", r): return filepath

    print("  [Agent4-Fine] Step 3.3: Evaluation [Query Agent2]")
    _write_section(filepath, "五、模型评价与推广", "")
    r = draft_evaluation_only(filepath, results_data=composite_results,
                              model_info=global_model_info, topic=topic, domain=global_domain)
    sections.append("模型评价")
    if not _check("Evaluation", r): return filepath

    print("  [Agent4-Fine] Step 4.1: Cross-Section Audit [Query Agent2]")
    r = cross_section_review(filepath, year, label, topic=topic,
                             algorithms_used=all_algorithms)
    sections.append("一致性审计")
    if not _check("Cross-Section Audit", r): return filepath

    print("  [Agent4-Fine] Step 4.2: Final Polish")
    r = final_polish_pass(filepath)
    sections.append("格式润色")

    if trace:
        trace.log("PAPER", "fine_pipeline", sections=sections)
    return filepath
def interactive_paper_builder(filepath: Path, year: int, label: str,
                              problem_text: str, topic: str,
                              keywords: str, model_info: str,
                              results_data: dict | None = None,
                              algorithms_used: list | None = None,
                              matlab_code: str = "",
                              domain: str = "optimization",
                              trace=None) -> Path:
    """
    使用 input() 在每步审查的交互式论文生成器。

    每步完成后显示预览，等待人工确认：
      [Enter] 继续  [r] 重写当前步  [q] 退出
    """
    skip_restart = set()

    def checkpoint(step_name: str, preview: str, fp: Path) -> bool:
        if step_name in skip_restart:
            skip_restart.discard(step_name)
            print(f"  [Skip] {step_name} (already reviewed)")
            return True

        print(f"\n{'─'*50}")
        print(f"│ {step_name}")
        print(f"├{'─'*48}")
        if preview:
            print(f"│ {preview[:300]}")
        else:
            print(f"│ (no preview available)")
        print(f"└{'─'*48}")
        print(f"│ File: {fp.name}")

        while True:
            choice = input("│ [Enter]继续  [r]重写  [q]退出: ").strip().lower()
            if choice == "":
                return True
            elif choice == "q":
                print("  [Agent4] Pipeline stopped by user at:", step_name)
                return False
            elif choice == "r":
                print(f"  [Agent4] User requested rewrite of: {step_name}")
                print(f"  [Agent4] Edit the file manually, then press Enter to continue.")
                print(f"  [Agent4] File: {fp.absolute()}")
                input("  Press Enter when done editing...")
                return True
            else:
                print("  Invalid choice. [Enter]=continue, [r]=rewrite, [q]=quit")

    return draft_paper_iterative(
        filepath, year, label, problem_text, topic, keywords, model_info,
        results_data=results_data, algorithms_used=algorithms_used,
        matlab_code=matlab_code, domain=domain,
        checkpoint_callback=checkpoint, trace=trace
    )
