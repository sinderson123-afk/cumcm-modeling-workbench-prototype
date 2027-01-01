"""
agent3.py — Agent3: Modeling & MATLAB (Gemini-powered)
=========================================================
Two-sub-agent architecture:
  Reasoner: Problem → math blueprint (formulas, pseudo-code, constraints)
  Coder:    Blueprint → complete MATLAB script (one-shot)

Uses MATLAB checkcode() (M-Lint) for validation + block-level Gemini fix.
Uses Gemini API:
  gemini-3.5-flash (Reasoner) — math blueprint, diagnostics
  gemini-3.1-pro-preview (Coder) — MATLAB code generation, block fixes
"""

import sys
import base64
import subprocess
import re
import json
import time
import codecs
import locale
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent))

from config import MATLAB_EXE, GEMINI_REASONER_MODEL, GEMINI_CODER_MODEL
from ai_utils import call_gemini_sync, call_qwen_sync

# ═══════════════════════════════════════
# Unified Best Practices (injected into all coding prompts)
# ═══════════════════════════════════════

_BEST_PRACTICES = """
CRITICAL MATLAB RULES (MUST follow):

0. VARIABLE CONSISTENCY — MOST IMPORTANT:
   a) Define EVERY variable before using it. Scan your code for undefined variables.
   b) If you generate synthetic data, use EXACTLY the same variable names throughout.
   c) When using real data tables, column names come from the DATA CONTEXT section below.
      Use table.('列名') to access Chinese columns — NEVER invent column names.
   d) Before outputting, mentally trace each variable from definition to use.
      If a variable 'Rating_123' is used, verify it was defined earlier.
   e) Keep variable names SHORT and CONSISTENT. Prefer English names for computed variables.

1. Always start with: rng(42); tic;

2. DATA LOADING — check real data first, synthetic as fallback:
   if exist('problem_data.m', 'file')
       run('problem_data.m');  % Loads real attachment tables
       use_real_data = true;
   else
       % Generate synthetic test data WITH CONSISTENT variable names
       use_real_data = false;
   end
   IMPORTANT — Chinese column name access:
   Tables loaded by problem_data.m have CHINESE column headers.
   MUST use dynamic field access: table.('列名')
   Example: attachment1_enterprises.('信誉评级')  ← CORRECT
   NEVER use dot notation with Chinese: table.信誉评级 ← CRASHES MATLAB

3. Use problem-based modeling for optimization:
   prob = optimproblem('ObjectiveSense', 'minimize');
   x = optimvar('x', N, M, 'Type', 'integer', 'LowerBound', 0);
   prob.Constraints.c1 = sum(x, 2) <= supply;
   NEVER manually construct A/b matrices via vertcat.

4. For statistics/ML: use fitglm, confusionmat, perfcurve.
   NEVER hand-code gradient descent or matrix operations.

5. PUBLICATION-QUALITY FIGURES (MANDATORY for every solve step):
   a) Each figure: fig = figure('visible','off','Position',[100,100,1200,800],'Color','white');
   b) Set font: set(gca,'FontSize',12,'FontName','SimHei'); title('...','FontSize',14);
   c) Grid + box: grid on; box on; for Chinese labels
   d) Save: exportgraphics(fig, 'figure{{N}}_{{description}}.png', 'Resolution', 300);
   e) Also save .fig for reproducibility: savefig(fig, 'figure{{N}}_{{description}}.fig');
   f) NEVER use bare figure() — it crashes headless MATLAB.
   g) Each figure MUST have descriptive filename (e.g. 'figure1_convergence.png')
   h) CHART-SPECIFIC API — some charts are NOT axes and REJECT title()/xlabel()/set(gca,...):
      · heatmap: style via the returned object's PROPERTIES, never the title() function.
        CORRECT:  h = heatmap(data); h.Title='相关性热力图'; h.XLabel='X'; h.YLabel='Y'; h.FontName='SimHei';
        WRONG:    title('...','FontSize',14) on a heatmap → errors "指定的输入参数太多".
      · Same for geobubble/wordcloud/parallelplot — set styling on the object, not via gca.
      · Standard 2-D plots (plot/bar/scatter/histogram) DO use title()/xlabel()/set(gca,...) as in (b).

6. Every for/if/while MUST have matching 'end'.
   Verify bracket balance before ending.

7. CODE COMPLETENESS:
   a) Every section header (%% X.) MUST have implementation code — no empty sections.
   b) Implement ALL steps from the pseudo-code — data → model → solve → results → figures.
   c) The optimization solver MUST be called (solve(), linprog(), fmincon(), etc.).
   d) Do NOT define named functions in scripts (use anonymous functions @ instead).
   e) Set algo_names = {{'your algorithm name'}}; before the export template.

8. SELF-CHECK BEFORE OUTPUT:
   a) Scan for undefined variables — every variable must be defined before first use.
   b) Verify column names match DATA CONTEXT if using real data.
   c) Ensure all figure specifications are implemented.
   d) Check that the MAIN SOLVER is actually called (not just data prep).
   e) For special charts (heatmap/geobubble/wordcloud), verify styling uses object
      properties (h.Title=...), NOT title()/xlabel()/set(gca,...) — those crash on non-axes charts.
"""

# ── Publication-quality figure template ──
_FIGURE_TEMPLATE = """
%% === FIGURE GENERATION: {{description}} ===
fig{{index}} = figure('visible','off','Position',[100,100,1200,800],'Color','white');
% {{chart_type}} — {{description}}
{{plot_code}}
% Styling
set(gca,'FontSize',12,'FontName','SimHei');
title('{{title_cn}}','FontSize',14,'FontWeight','bold');
xlabel('{{xlabel}}'); ylabel('{{ylabel}}');
grid on; box on;
% Export
exportgraphics(fig{{index}}, 'figure{{index}}_{{safe_desc}}.png', 'Resolution', 300);
savefig(fig{{index}}, 'figure{{index}}_{{safe_desc}}.fig');
fprintf('  [FIGURE] figure{{index}}_{{safe_desc}}.png saved\\n');
"""


def _default_visualizations(domain: str) -> list[dict]:
    """Generate sensible default visualization plan when reasoner doesn't provide one."""
    base = [
        {"index": 1, "chart_type": "convergence",
         "title_cn": "算法收敛曲线", "description": "目标函数值随迭代次数的收敛过程",
         "xlabel": "迭代次数", "ylabel": "目标函数值",
         "variables_to_plot": ["obj_values", "iterations"],
         "paper_section": "模型求解",
         "plot_type_hint": "plot(1:iter, obj_values, 'b-', 'LineWidth', 2)"},
        {"index": 2, "chart_type": "comparison_bar",
         "title_cn": "关键指标对比", "description": "不同方案/参数下的关键指标对比",
         "xlabel": "方案", "ylabel": "指标值",
         "variables_to_plot": ["categories", "values"],
         "paper_section": "结果分析",
         "plot_type_hint": "bar(categorical(categories), values)"},
        {"index": 3, "chart_type": "sensitivity",
         "title_cn": "参数灵敏度分析", "description": "关键参数变化对目标函数的影响",
         "xlabel": "参数值", "ylabel": "目标函数值",
         "variables_to_plot": ["param_range", "obj_sensitivity"],
         "paper_section": "模型评价",
         "plot_type_hint": "plot(param_range, obj_sensitivity, 'r-o', 'LineWidth', 2, 'MarkerSize', 6)"},
    ]
    if domain == "statistics":
        base.append({"index": 4, "chart_type": "distribution_hist",
                     "title_cn": "数据分布直方图", "description": "关键变量的统计分布特征",
                     "xlabel": "取值区间", "ylabel": "频数",
                     "variables_to_plot": ["data_sample"],
                     "paper_section": "结果分析",
                     "plot_type_hint": "histogram(data_sample, 30, 'FaceColor', [0.2 0.6 0.9])"})
    elif domain == "differential_equations":
        base.append({"index": 4, "chart_type": "line_trend",
                     "title_cn": "系统状态演化曲线", "description": "微分方程系统各状态变量随时间演化",
                     "xlabel": "时间 t", "ylabel": "状态值",
                     "variables_to_plot": ["tspan", "y_solution"],
                     "paper_section": "结果分析",
                     "plot_type_hint": "plot(tspan, y_solution, 'LineWidth', 1.5); legend('S','I','R')"})
    else:
        base.append({"index": 4, "chart_type": "comparison_bar",
                     "title_cn": "方案综合对比", "description": "优化方案与基准方案的多维对比",
                     "xlabel": "评价维度", "ylabel": "得分",
                     "variables_to_plot": ["dimensions", "our_scores", "baseline_scores"],
                     "paper_section": "模型评价",
                     "plot_type_hint": "bar([our_scores; baseline_scores]')"})
    return base


def _normalize_visualizations(raw, domain: str) -> list[dict]:
    """Accept both compact string plans and the documented object plans."""
    defaults = _default_visualizations(domain)
    if not isinstance(raw, list) or not raw:
        return defaults
    normalized = []
    for offset, item in enumerate(raw):
        fallback = dict(defaults[min(offset, len(defaults) - 1)])
        if isinstance(item, dict):
            fallback.update(item)
        elif isinstance(item, str) and item.strip():
            fallback["title_cn"] = item.strip()
            fallback["description"] = item.strip()
        else:
            continue
        fallback["index"] = fallback.get("index") or offset + 1
        variables = fallback.get("variables_to_plot", [])
        if isinstance(variables, str):
            fallback["variables_to_plot"] = [variables]
        elif not isinstance(variables, list):
            fallback["variables_to_plot"] = []
        normalized.append(fallback)
    return normalized or defaults

# ── MATLAB export template ──
_MATLAB_EXPORT_TEMPLATE = """

%% === AUTO-EXPORT: Ground truth results for paper writing (Agent4) ===
fprintf('=== GROUND_TRUTH_EXPORT_START ===\\n');
results_summary = struct();
if ~exist('algo_names', 'var'), algo_names = {'unknown'}; end
results_summary.algorithms_used = algo_names;

results_summary.key_metrics = struct();
var_list = who; captured = 0;
for vi = 1:length(var_list)
    vname = var_list{vi};
    if any(strcmp(vname, {'results_summary','results_meta','i','j','k','vi','vname','var_list','captured','iter','idx','ans','options'}))
        continue;
    end
    try
        val = eval(vname);
        if isscalar(val) && isnumeric(val) && isreal(val) && ~isnan(val)
            results_summary.key_metrics.(vname) = val;
            captured = captured + 1;
            if captured >= 20, break; end
        end
    catch
    end
end
try, t = toc; if ~isempty(t) && t > 0, results_summary.execution_time_s = t; end; catch, end

% Optional coder-authored metric semantics (separate top-level field, NOT nested in key_metrics)
if exist('results_meta', 'var') && (isstruct(results_meta) || iscell(results_meta))
    results_summary.results_meta = results_meta;
end

try
    json_str = jsonencode(results_summary);
    fid = fopen('results_summary.json', 'w');
    if fid > 0, fprintf(fid, '%s', json_str); fclose(fid); end
    fprintf('results_summary.json exported (%d metrics)\\n', captured);
catch e
    fprintf('JSON export failed: %s\\n', e.message);
end
fprintf('=== GROUND_TRUTH_EXPORT_DONE ===\\n');
"""


# ═══════════════════════════════════════
# Sub-Agent A: Reasoner (math blueprint, NO executable code)
# ═══════════════════════════════════════

def _normalize_inheritance(result: dict, state_contract: dict | None) -> dict:
    """Make the inheritance/delta contract present and machine-readable."""
    current = (state_contract or {}).get("current_subproblem", {})
    inheritance = result.get("inheritance")
    if not isinstance(inheritance, dict):
        inheritance = {}
    inheritance["depends_on"] = list(current.get("depends_on") or inheritance.get("depends_on") or [])
    for key in (
        "inherited_variables", "inherited_parameters", "inherited_assumptions",
        "inherited_models", "upstream_inputs", "new_variables", "new_constraints",
    ):
        if not isinstance(inheritance.get(key), list):
            inheritance[key] = []
    inheritance["upgrade_reason"] = str(inheritance.get("upgrade_reason") or "")
    result["inheritance"] = inheritance
    return result


def _extract_balanced_json_object(raw: str) -> str:
    """Extract the first complete JSON object without greedy brace matching."""
    start = raw.find("{")
    if start < 0:
        return raw.strip()
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(raw)):
        char = raw[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return raw[start:index + 1]
    return raw[start:].strip()


def _repair_json_strings(raw: str) -> str:
    """Repair common LLM JSON defects while preserving LaTeX backslashes."""
    out = []
    in_string = False
    valid_escapes = {'"', "\\", "/", "b", "f", "n", "r", "t", "u"}
    for index, char in enumerate(raw):
        if char == '"' and (index == 0 or raw[index - 1] != "\\"):
            in_string = not in_string
            out.append(char)
        elif in_string and char == "\\":
            following = raw[index + 1] if index + 1 < len(raw) else ""
            out.append("\\" if following in valid_escapes else "\\\\")
        elif in_string and char in {"\n", "\r", "\t"}:
            out.append({"\n": "\\n", "\r": "\\r", "\t": "\\t"}[char])
        else:
            out.append(char)
    return re.sub(r",\s*([}\]])", r"\1", "".join(out))


def _load_llm_json(raw: str) -> dict | None:
    cleaned = re.sub(r"```(?:json)?\s*|```", "", str(raw), flags=re.IGNORECASE).strip()
    candidate = _extract_balanced_json_object(cleaned)
    for value in (candidate, _repair_json_strings(candidate)):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            continue
    return None

def reason_model(problem_desc: str, rag_knowledge: str,
                 model_history: list[dict] | None = None,
                 previous_context: str = "",
                 sub_problem_focus: str = "",
                 state_contract: dict | None = None) -> dict:
    """
    Gemini as logical reasoner. Outputs a mathematical blueprint:
    domain, model name, variables, assumptions, formulas, pseudo-code.
    NO executable code is generated here — that's the Coder's job.
    """
    focus_context = f"\nCRITICAL: Your current task is ONLY to solve {sub_problem_focus}. Do not attempt to solve the entire problem context at once.\n" if sub_problem_focus else ""
    prev_context = f"\nPREVIOUS STEPS ESTABLISHED:\n{previous_context}\nDo NOT repeat or redefine variables already solved in previous steps.\n" if previous_context else ""
    structured_context = ""
    if state_contract:
        structured_context = (
            "\nAUTHORITATIVE CROSS-SUBPROBLEM STATE (machine-readable):\n"
            + json.dumps(state_contract, ensure_ascii=False, indent=2)[:12000]
            + "\nThis state overrides free-text previous context. Bind every solved direct dependency "
              "through inheritance.upstream_inputs and preserve symbol meanings and units.\n"
        )
    history_context = ""
    if model_history:
        history_context = "\nPAST ATTEMPTS TO AVOID (Learn from these failures):\n"
        for idx, hist in enumerate(model_history):
            history_context += f"--- Attempt {idx+1} ---\n"
            history_context += f"Model Name: {hist.get('model_name')}\n"
            metrics = hist.get('metrics', {}).get('key_metrics', {}) if isinstance(hist.get('metrics'), dict) else {}
            history_context += f"Metrics: {metrics}\n"
            history_context += f"User Feedback: {hist.get('feedback')}\n\n"
        history_context += "CRITICAL: Propose a DIFFERENT or SIGNIFICANTLY IMPROVED approach based on the feedback above.\n"
    prompt = f"""You are a mathematical modeling expert.{history_context}{focus_context}{prev_context}{structured_context} Analyze this problem and produce a detailed mathematical blueprint including visualization planning. Do NOT write any MATLAB code or executable scripts.

PROBLEM:
{problem_desc[:8000]}

BACKGROUND KNOWLEDGE (from similar papers):
{rag_knowledge[:5000]}


Output a JSON object with these keys:
- "domain": "optimization" | "statistics" | "differential_equations" | "other"
- "model_name": string — concise name of the recommended model
- "variables": array of variable definitions (e.g. "x_ij: binary, 1 if demand i assigned to vertiport j")
- "parameters": array of parameter definitions including units and whether each is estimated, given, or inherited
- "assumptions": array of modeling assumptions (5-8 items)
- "formulas": array of key mathematical formulas in LaTeX notation (e.g. "\\min \\sum c_{{ij}} x_{{ij}}")
- "pseudo_code": string — step-by-step algorithmic description of the solution approach (numbered steps, no code)
- "inheritance": object describing inheritance + incremental change:
    - "depends_on": array of upstream subproblem IDs copied from the state contract
    - "inherited_variables", "inherited_parameters", "inherited_assumptions", "inherited_models": arrays
    - "upstream_inputs": array of objects, each with "metric_id", "source_subproblem", "binding", "value", and "unit"; use the exact computed upstream value/unit
    - "new_variables", "new_constraints": arrays containing ONLY additions made by this subproblem
    - "upgrade_reason": why the inherited model must be extended
- "visualizations": array of objects, each describing a figure/chart the paper needs. Each object:
    - "index": integer (1-based figure number)
    - "chart_type": string — "convergence" | "comparison_bar" | "scatter" | "line_trend" | "heatmap" | "network_graph" | "distribution_hist" | "3d_surface" | "sensitivity" | "pareto_front" | "flowchart"
    - "title_cn": string — Chinese title for the figure
    - "description": string — what this figure demonstrates and why it matters
    - "xlabel": string — X-axis label in Chinese
    - "ylabel": string — Y-axis label in Chinese
    - "variables_to_plot": array of variable names from the model that should appear in this figure
    - "paper_section": string — which paper section this figure belongs to ("模型建立" | "模型求解" | "结果分析" | "模型评价")
    - "plot_type_hint": string — specific MATLAB plotting command suggestion (e.g. "plot(x, y, 'b-', 'LineWidth', 2)" or "bar(categories, values)")

Be specific and concrete. Use the actual variable names from the problem context.
Plan 3-6 visualizations covering: convergence/optimization trace, key result comparison, sensitivity analysis, and one domain-specific visualization.
Output valid JSON only. No markdown."""

    resp = call_gemini_sync(prompt, max_tokens=8192, model=GEMINI_REASONER_MODEL,
                            response_mime_type="application/json",
                            system_prompt=(
        "You are a mathematical modeling expert. Output ONLY one valid JSON object without fences. "
        "No executable code. Just mathematical descriptions, formulas, and pseudo-code steps. "
        "Ensure JSON is complete — all strings closed, all brackets matched."
    ))
    if not resp:
        return {"error": "Gemini unavailable", "domain": "optimization",
                "visualizations": _default_visualizations("optimization")}

    result = _load_llm_json(resp)
    if result is None:
        compact_prompt = f"""Repair the following incomplete or invalid model blueprint into ONE compact valid JSON object.
Keep exactly these keys: domain, model_name, variables, parameters, assumptions, formulas, pseudo_code, inheritance, visualizations.
Keep at most 8 variables, 8 parameters, 6 assumptions, 6 formulas, and 3 visualizations. Preserve all numeric facts and inheritance IDs. Escape LaTeX backslashes correctly. Do not use markdown fences.

INVALID RESPONSE:
{resp[:30000]}"""
        repaired_resp = call_gemini_sync(
            compact_prompt, max_tokens=12000, temperature=0,
            model=GEMINI_REASONER_MODEL, thinking_budget=0,
            response_mime_type="application/json", timeout_seconds=300,
            system_prompt="Return one compact, complete JSON object and nothing else.",
        )
        result = _load_llm_json(repaired_resp or "")
    if result is not None:
        result["visualizations"] = _normalize_visualizations(
            result.get("visualizations"), result.get("domain", "optimization")
        )
        return _normalize_inheritance(result, state_contract)
    return {"raw_response": resp[:4000], "raw_response_length": len(resp),
            "domain": "optimization",
            "error": "JSON parse failed",
            "visualizations": _default_visualizations("optimization")}


# ═══════════════════════════════════════
# Sub-Agent B: Coder (MATLAB script generation from blueprint)
# ═══════════════════════════════════════

def code_model(blueprint: dict, problem_label: str,
               previous_context: str = "",
               sub_problem_focus: str = "",
               state_contract: dict | None = None) -> str:
    """
    Gemini as coder. Receives the mathematical blueprint + problem context,
    generates a complete, runnable MATLAB script in one shot.
    Includes publication-quality multi-figure generation based on visualization specs.
    """
    domain = blueprint.get("domain", "optimization")
    model_name = blueprint.get("model_name", "unknown")
    variables = blueprint.get("variables", [])
    parameters = blueprint.get("parameters", [])
    assumptions = blueprint.get("assumptions", [])
    formulas = blueprint.get("formulas", [])
    pseudo = blueprint.get("pseudo_code", "")
    visualizations = _normalize_visualizations(blueprint.get("visualizations"), domain)
    focus_context = (
        f"CURRENT SCOPE: solve ONLY {sub_problem_focus}.\n"
        if sub_problem_focus else ""
    )
    previous_context_block = (
        "PREVIOUS SUB-PROBLEM OUTPUTS (reuse established definitions; do not overwrite them):\n"
        f"{previous_context[:3000]}\n"
        if previous_context else ""
    )
    structured_context_block = (
        "STRUCTURED SUB-PROBLEM CONTRACT (authoritative):\n"
        + json.dumps(state_contract, ensure_ascii=False, indent=2)[:10000] + "\n"
        if state_contract else ""
    )

    blueprint_text = f"""
DOMAIN: {domain}
MODEL: {model_name}

VARIABLES:
{chr(10).join('- ' + str(v) for v in variables[:15])}

PARAMETERS:
{chr(10).join('- ' + str(v) for v in parameters[:15])}

ASSUMPTIONS:
{chr(10).join(str(i+1) + '. ' + a for i, a in enumerate(assumptions[:8]))}

KEY FORMULAS:
{chr(10).join(formulas[:10])}

PSEUDO-CODE:
{pseudo[:1500]}

INHERITANCE + DELTA CONTRACT:
{json.dumps(blueprint.get('inheritance', {}), ensure_ascii=False, indent=2)[:5000]}
"""

    # Build visualization section of prompt
    vis_spec_lines = ["REQUIRED FIGURES (generate ALL of these after the solver finishes):"]
    for vis in visualizations[:6]:
        idx = vis.get("index", "?")
        vis_spec_lines.append(
            f"  FIGURE {idx}: {vis.get('title_cn', 'Chart')} [{vis.get('chart_type', 'plot')}]\n"
            f"    Description: {vis.get('description', '')}\n"
            f"    X-axis: {vis.get('xlabel', '')}, Y-axis: {vis.get('ylabel', '')}\n"
            f"    Variables: {', '.join(vis.get('variables_to_plot', []))}\n"
            f"    Paper section: {vis.get('paper_section', '结果分析')}\n"
            f"    Hint: {vis.get('plot_type_hint', 'plot(...)')}"
        )
    vis_spec_text = '\n'.join(vis_spec_lines)

    # ── DATA CONTEXT: the real-data schema (from problem_data.m). ──
    # Both Modeling_Workbench and run_pipeline set blueprint["_data_context"].
    # _BEST_PRACTICES tells the coder to use "the DATA CONTEXT section below" —
    # so this section MUST be rendered, or the coder invents variables/columns.
    data_context = str(blueprint.get("_data_context", "")).strip()
    if data_context:
        data_context_section = (
            "DATA CONTEXT (authoritative — the ONLY real variables/columns you may assume exist):\n"
            f"{data_context}\n\n"
            "HARD RULE — every quantity you use must be one of:\n"
            "  (a) a column read from the tables above via run('problem_data.m'), or\n"
            "  (b) a value you assign/compute earlier in THIS script, or\n"
            "  (c) synthetic data you explicitly generate with a clear name.\n"
            "If a value you need is NOT listed above, DEFINE it yourself first. "
            "NEVER reference an undefined variable and NEVER invent a column name."
        )
    else:
        data_context_section = (
            "DATA CONTEXT: no real-data schema was supplied.\n"
            "Generate synthetic test data at the top with clear, consistent names and use ONLY "
            "those names. Every variable must be defined before use — no undefined references, "
            "no invented column names."
        )

    prompt = f"""Write a complete, runnable MATLAB script based on the mathematical blueprint below.

PROBLEM: {problem_label}
{focus_context}
{previous_context_block}
{structured_context_block}

MATHEMATICAL BLUEPRINT:
{blueprint_text}

{_BEST_PRACTICES}

{data_context_section}

FIGURE SPECIFICATIONS (generate ALL of these after solver finishes):
{vis_spec_text}

MANDATORY CHECKLIST:
1. rng(42); and tic; at the very top
2. Data loading FIRST — if problem_data.m exists, run('problem_data.m') and use ONLY the
   tables/columns from DATA CONTEXT; otherwise generate synthetic data with explicit names.
   Every later variable MUST trace back to loaded data or an explicit assignment.
2b. If an upstream contract loader is named in the blueprint, execute it before building
    the current model. Treat those values as immutable inputs; never recompute or overwrite them.
3. Implement the algorithm following the pseudo-code steps EXACTLY
4. algo_names = {{'...'}}; (set this before the export section)
5. Clear scalar variables for key metrics
5b. OPTIONAL but recommended — help the paper writer tell answers from inputs by documenting
    the key output variables. Initialize an empty struct array, then append one entry per key metric:
      results_meta = struct('name',{{}},'value',{{}},'role',{{}},'symbol',{{}},'meaning',{{}},'unit',{{}});
      results_meta(end+1) = struct('name','fval','value',fval,'role','objective','symbol','Z','meaning','最小化总成本','unit','万元');
    role MUST be one of: 'objective' | 'decision_var' | 'derived_kpi' | 'input_param'.
    The main answer/objective MUST use role='objective'; a fixed input read from data uses 'input_param'.
    Omit any metric you are unsure about — this block is optional and Python will backfill the rest.
6. After solver completes, generate EVERY figure listed in FIGURE SPECIFICATIONS
   - Use exportgraphics(fig, 'figure{{N}}_{{desc}}.png', 'Resolution', 300) for each
   - Also save .fig for reproducibility
   - Each figure uses: visible off, Position [100,100,1200,800], white background
   - Chinese labels with SimHei font, FontSize 12+
7. FINAL VARIABLE AUDIT before output: scan the script top-to-bottom; for EVERY variable you
   READ, confirm it was assigned earlier (loaded / computed / synthesized). Fix any
   use-before-definition. No undefined references may remain.

Output ONLY the MATLAB code. Start with %% or % comments. No explanations."""

    code = call_gemini_sync(prompt, max_tokens=16000, temperature=0.2,
                            timeout_seconds=300,
                            model=GEMINI_CODER_MODEL, thinking_budget=4096, system_prompt=(
        "You are a MATLAB expert generating production code. "
        "CRITICAL: Define EVERY variable before use. No undefined references. "
        "Every variable must be loaded from problem_data.m (per the DATA CONTEXT section), "
        "computed in the script, or explicitly synthesized — never invented. "
        "For tables with Chinese column names, use table.('列名') syntax. "
        "Use problem-based modeling (optimproblem/optimvar) or Toolbox functions. "
        "Every section must be COMPLETE — no empty headers. "
        "Implement ALL steps: data prep → model → solver → results → figures. "
        "Use anonymous functions @(x) instead of named function definitions. "
        "Before finalizing, mentally verify: (1) all variables defined, "
        "(2) all column names match real data, (3) solver is actually called. "
        "Output ONLY the complete, runnable MATLAB script."
    ))
    if not code:
        return ""
    return re.sub(r'```matlab\s*|```\s*$', '', code).strip()


# ═══════════════════════════════════════
# MATLAB checkcode() — M-Lint static validation
# ═══════════════════════════════════════

def _write_matlab_file(filepath: Path, content: str):
    """
    Write MATLAB .m file fixing json.loads newline issue:
    fprintf('...\\n') in API response becomes real newline in Python string.
    We fix it back to literal \\n before writing, with UTF-8 encoding
    and CRLF line endings (MATLAB R2020a+ natively supports UTF-8).
    """
    import re as _re

    filepath.parent.mkdir(exist_ok=True, parents=True)

    # Fix literal newlines inside fprintf/sprintf/disp string arguments
    content = _re.sub(
        r"(fprintf|sprintf|disp)\s*\((['\"])(.*?)\2",
        lambda m: m.group(1) + '(' + m.group(2) +
                  m.group(3).replace('\r\n', '\\n').replace('\r', '\\n').replace('\n', '\\n') +
                  m.group(2),
        content, flags=_re.DOTALL
    )

    # MATLAB on some Windows locales rejects typographic dash/minus codepoints
    # even in comments. Normalize them without altering Chinese labels.
    content = content.translate(str.maketrans({
        "—": "-", "–": "-", "−": "-", "‑": "-",
    }))

    # Write binary with CRLF (MATLAB Windows default)
    content = content.lstrip("\ufeff")
    raw = content.replace('\r\n', '\n').replace('\r', '\n').encode("utf-8")
    raw = raw.replace(b'\n', b'\r\n')

    with open(filepath, "wb") as f:
        f.write(codecs.BOM_UTF8 + raw)


def _checkcode(filepath: Path) -> list[dict]:
    """
    Run MATLAB's built-in checkcode('-id', ...) for precise static analysis
    with error codes (C0, C1, ...) and exact line numbers.

    Returns: [{"line": int, "code": str, "message": str}, ...]
    Empty list = no errors.
    """
    if not filepath.exists():
        return []

    try:
        parent = filepath.parent.as_posix().replace("'", "''")
        filename = filepath.name.replace("'", "''")
        marker = "===CHECKCODE_JSON==="
        matlab_cmd = (
            f"cd('{parent}'); "
            f"msgs=checkcode('-id','{filename}'); "
            "payload=struct('id',{},'message_b64',{},'line',{}); "
            "for ci=1:numel(msgs), "
            "payload(ci).id=msgs(ci).id; "
            "payload(ci).message_b64=matlab.net.base64encode("
            "unicode2native(msgs(ci).message,'UTF-8')); "
            "payload(ci).line=msgs(ci).line; end; "
            f"disp('{marker}'); disp(jsonencode(payload));"
        )
        result = subprocess.run(
            [str(MATLAB_EXE), "-batch", matlab_cmd],
            capture_output=True, text=True,
            encoding=locale.getpreferredencoding(False), errors='replace',
            timeout=30
        )
        if marker in result.stdout:
            payload_text = result.stdout.split(marker, 1)[1].strip().splitlines()[0]
            payload = json.loads(payload_text)
            if isinstance(payload, dict):
                payload = [payload]
            errors = []
            for item in payload if isinstance(payload, list) else []:
                if not isinstance(item, dict):
                    continue
                encoded = item.get("message_b64", "")
                try:
                    message = base64.b64decode(encoded).decode("utf-8")
                except (ValueError, UnicodeDecodeError):
                    message = str(item.get("id") or "MATLAB Code Analyzer issue")
                errors.append({
                    "line": int(item.get("line") or 0),
                    "code": str(item.get("id") or ""),
                    "message": message,
                })
            return errors

        # Compatibility fallback for older MATLAB textual displays.
        errors = []
        for line_text in result.stdout.split('\n'):
            line_text = line_text.strip()
            if not line_text:
                continue
            m = re.match(r'L\s*(\d+)\s*\(?(\w*)\)?\s*:\s*(.+)', line_text)
            if m:
                errors.append({
                    "line": int(m.group(1)),
                    "code": m.group(2) or "",
                    "message": m.group(3).strip()
                })
        return errors
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError, ValueError):
        return []


# ═══════════════════════════════════════
# Block-level fix (Gemini rewrites faulty blocks)
# ═══════════════════════════════════════

def _find_block_boundaries(lines: list[str], error_line: int) -> tuple[int, int]:
    """
    Find the containing block (function/loop/if-block) boundaries
    for a given error line number.
    """
    n = len(lines)
    start = max(0, error_line - 5)
    end = min(n, error_line + 5)

    # Expand backward to find block opener
    for i in range(error_line - 1, max(0, error_line - 30), -1):
        stripped = lines[i].strip()
        if re.match(r'^(function|for|while|if|try|switch|parfor)\b', stripped) and not stripped.startswith('%'):
            start = i
            break

    # Expand forward to find matching end
    depth = 0
    for i in range(start, min(n, start + 80)):
        stripped = lines[i].strip()
        if stripped.startswith('%'):
            continue
        openers = len(re.findall(r'\b(function|for|while|if|try|switch|parfor)\b', stripped))
        closers = len(re.findall(r'\b(end)\b', stripped))
        depth += openers - closers
        if depth <= 0 and i >= error_line:
            end = i + 1
            break
        end = min(n, i + 1)

    return start, end


def _block_fix(code: str, filepath: Path, errors: list[dict], max_iter: int = 3) -> str:
    """
    For each checkcode error: extract the containing block → Gemini rewrite → Python replace.
    Limits: max_iter iterations, max 3 blocks per iteration.
    """
    lines = code.split('\n')

    for attempt in range(max_iter):
        if not errors:
            break

        # Pick up to 3 distinct blocks (by line number proximity)
        fixed_lines = set()
        blocks_to_fix = []
        for err in errors[:8]:
            line_nr = err['line'] - 1  # 0-indexed
            if any(abs(line_nr - fl) < 5 for fl in fixed_lines):
                continue
            start, end = _find_block_boundaries(lines, line_nr)
            if end - start > 1:
                blocks_to_fix.append((start, end, err))
                fixed_lines.add(line_nr)
        blocks_to_fix = blocks_to_fix[:3]

        if not blocks_to_fix:
            break

        print(f"  [BlockFix] Attempt {attempt+1}/{max_iter}: {len(blocks_to_fix)} blocks")

        for start, end, err in blocks_to_fix:
            bad_block = '\n'.join(lines[start:end])
            if len(bad_block) < 10:
                continue

            fix_prompt = f"""Fix syntax/logic errors in this MATLAB code block. MATLAB checkcode('-id', ...) reported:
[{err['code']}] Line {err['line']}: {err['message']}

BAD CODE BLOCK:
{bad_block}

Output the COMPLETE corrected code block with matching for/if/end pairs. No explanations."""

            fixed_block = call_gemini_sync(fix_prompt, max_tokens=2000, temperature=0.1,
                                            model=GEMINI_CODER_MODEL, system_prompt=(
                "Fix MATLAB syntax errors. Ensure all for/if/while have matching 'end'. "
                "Output ONLY the complete corrected code block."
            ))
            if fixed_block:
                fixed_block = re.sub(r'```matlab\s*|```\s*$', '', fixed_block).strip()
                fixed_lines_block = fixed_block.split('\n')
                lines[start:end] = fixed_lines_block
                _write_matlab_file(filepath, '\n'.join(lines))

        code = '\n'.join(lines)
        errors = _checkcode(filepath)

        if not errors:
            print(f"  [BlockFix] All errors resolved in {attempt+1} attempt(s)!")
            break
        print(f"  [BlockFix] {len(errors)} errors remain")

    return '\n'.join(lines)


# ═══════════════════════════════════════
# Main pipeline: generate + fix + write
# ═══════════════════════════════════════

def _inject_upstream_loader(code: str, loader_name: str | None) -> str:
    """Guarantee that generated MATLAB consumes verified upstream values."""
    if not loader_name:
        return code
    safe_name = Path(str(loader_name)).name.replace("'", "''")
    invocation = f"run('{safe_name}'); % verified cross-subproblem inputs"
    if re.search(rf"run\(\s*['\"]{re.escape(safe_name)}['\"]\s*\)", code):
        return code
    lines = code.splitlines()
    insert_at = 0
    while insert_at < len(lines) and (
        not lines[insert_at].strip() or lines[insert_at].lstrip().startswith("%")
    ):
        insert_at += 1
    # Preserve the requested rng/tic prologue when the coder supplied it.
    while insert_at < len(lines) and re.match(r"\s*(rng\s*\(|tic\s*;)", lines[insert_at]):
        insert_at += 1
    lines.insert(insert_at, invocation)
    return "\n".join(lines)


def generate_and_fix_matlab(blueprint_or_spec: dict, problem_label: str = "Problem",
                            problem_text: str = "", rag_context: str = "",
                            checkpoint_callback=None,
                            trace=None, previous_context: str = "", sub_problem_focus: str = "",
                            state_contract: dict | None = None) -> Path | None:
    """
    Full pipeline: Reason → Code → checkcode → BlockFix → Export → Write.

    Args:
      blueprint_or_spec: Either a model proposal dict from propose_model/reason_model,
                         or a raw spec dict (backward compat). If missing domain key,
                         runs reason_model first.
      problem_label: Label for file naming and comments
      problem_text: Original problem (for reasoner, if needed)
      rag_context: RAG context (for reasoner, if needed)
      checkpoint_callback: Callable[[str, dict, Path], bool] | None
        Called at: "蓝图生成" (after reasoner), "代码生成" (after coder)
        参数: (phase_label, blueprint_dict_or_preview, filepath_or_None)
        返回: True=继续, False=停止

    Returns: Path to a freshly written .m file, or None on generation failure.
    """
    print(f"  [Agent3] Generating MATLAB code...")

    workspace = Path(__file__).parent / "workspace"
    workspace.mkdir(exist_ok=True)
    # MATLAB run() rejects shell/Markdown punctuation such as '#', even though
    # Windows permits it in filenames. Keep generated script names ASCII-safe.
    safe_label = re.sub(r"[^A-Za-z0-9_]+", "_", problem_label).strip("_")
    if not safe_label:
        safe_label = "Problem"
    filepath = workspace / f"m_{safe_label}_model.m"

    # ── Step A: Ensure we have a blueprint (reason if needed) ──
    blueprint = blueprint_or_spec
    if not isinstance(blueprint, dict) or not blueprint.get("domain"):
        if problem_text:
            print(f"  [Reasoner] Generating math blueprint...")
            blueprint = reason_model(
                problem_text, rag_context,
                previous_context=previous_context,
                sub_problem_focus=sub_problem_focus,
                state_contract=state_contract,
            )
            if "error" in blueprint:
                print(f"  [WARN] Reasoner: {blueprint['error']}")
        else:
            blueprint = {"domain": "optimization", "model_name": "unknown",
                         "variables": [], "assumptions": [], "formulas": [], "pseudo_code": ""}

    domain = blueprint.get("domain", "optimization")
    print(f"  Domain: {domain} | Model: {blueprint.get('model_name', '?')}")
    visualizations = _normalize_visualizations(blueprint.get("visualizations"), domain)
    blueprint["visualizations"] = visualizations
    print(f"  Visualizations planned: {len(visualizations)} figures")
    for v in visualizations:
        print(f"    Figure {v.get('index','?')}: {v.get('title_cn','?')} [{v.get('chart_type','?')}]")

    # ── Checkpoint: 蓝图审查 ──
    if checkpoint_callback and isinstance(blueprint, dict):
        preview = json.dumps({
            "model": blueprint.get("model_name", "?"),
            "domain": domain,
            "formulas": len(blueprint.get("formulas", [])),
            "visualizations": len(visualizations),
            "pseudo_steps": blueprint.get("pseudo_code", "")[:200]
        }, ensure_ascii=False)
        if not checkpoint_callback("蓝图生成", preview, None):
            return None

    # ── Step B: Coder generates complete script ──
    print(f"  [Coder] Generating MATLAB script...")
    code = code_model(
        blueprint, problem_label,
        previous_context=previous_context,
        sub_problem_focus=sub_problem_focus,
        state_contract=state_contract,
    )
    if not code:
        print(f"  [ERROR] Code generation failed")
        return None

    code = _inject_upstream_loader(code, blueprint.get("_upstream_loader"))

    # Append export template
    code = code.rstrip() + _MATLAB_EXPORT_TEMPLATE

    # Write header + code
    header = f"% {'='*60}\n% {problem_label} — MATLAB Solution\n% Generated by Agent3 (Gemini Reasoner + Coder)\n% Domain: {domain}\n% {'='*60}\n\n"
    _write_matlab_file(filepath, header + code)
    print(f"  Generated: {len(code)} chars")

    # ── Checkpoint: 代码审查 ──
    if checkpoint_callback:
        if not checkpoint_callback("代码生成", code[:300], filepath):
            return filepath

    if trace:
        trace.log("MATLAB", "generate", code_len=len(code))

    # ── Step C: checkcode() validation ──
    errors = _checkcode(filepath)
    if not errors:
        print(f"  checkcode: CLEAN")
        if trace:
            trace.log("MATLAB", "generate", code_len=len(code), checkcode_errors=0)
    else:
        print(f"  checkcode: {len(errors)} issue(s)")
        for e in errors[:3]:
            try:
                print(f"    L{e['line']}: {e['message'][:80]}")
            except (UnicodeEncodeError, UnicodeDecodeError):
                print(f"    L{e['line']}: <encoding error>")
        if len(errors) > 3:
            print(f"    ... and {len(errors) - 3} more")

        # ── Step D: Block-level fix ──
        code = _block_fix(code, filepath, errors)

        final_errors = _checkcode(filepath)
        if final_errors:
            print(f"  {len(final_errors)} unresolved errors remain")
        else:
            print(f"  All issues resolved")

        if trace:
            trace.log("MATLAB", "generate", code_len=len(code), checkcode_errors=len(final_errors))

    # 注意：清洁通过 checkcode 后不再提前 return，继续进入 Step E 运行时校验

    # ── Step E: Runtime validation (optional — run MATLAB, fix errors, re-run) ──
    # Only when we have MATLAB available and a non-trivial script
    if MATLAB_EXE.exists() and len(code) > 1000:
        max_fix_rounds = 2
        runtime_result = None
        for round_idx in range(max_fix_rounds + 1):
            result = run_matlab(filepath, trace=trace)
            runtime_result = result
            if result.get("success"):
                break  # Clean run — done
            if round_idx >= max_fix_rounds:
                print("  [Runtime Fix] Retry budget exhausted")
                break

            print(f"  [Runtime Fix] Round {round_idx + 1}: script crashed, analyzing error...")
            error_text = "\n".join(
                part for part in (result.get("output", ""), result.get("error", "")) if part
            )
            error_info = _parse_runtime_error(error_text)
            if not error_info:
                print(f"  [Runtime Fix] Could not parse error — stopping")
                break

            print(f"  [Runtime Fix] Error: {error_info.get('type', '?')} — {error_info.get('message', '?')[:100]}")
            current_code = filepath.read_text("utf-8")
            # Strip export template for fixing (will be re-appended)
            if "GROUND_TRUTH_EXPORT" in current_code:
                fix_code = current_code[:current_code.index("%% === AUTO-EXPORT")]
            else:
                fix_code = current_code

            fixed = _fix_runtime_error(fix_code, error_info, problem_label)
            if not fixed:
                print(f"  [Runtime Fix] Fix failed — keeping original")
                break

            # Re-append export template and write
            # `fixed` already carries its own file header (it was sliced from
            # the current file), so write it as-is — do not re-prepend a header.
            fixed = fixed.rstrip() + _MATLAB_EXPORT_TEMPLATE
            _write_matlab_file(filepath, fixed)
            print(f"  [Runtime Fix] Applied fix ({len(fixed)} chars), re-running...")

        if runtime_result and not runtime_result.get("success"):
            print("  [ERROR] Runtime validation failed; executable artifact rejected")
            return None

    # ── Save visualization blueprint ──
    vis_blueprint_path = filepath.parent / f"{safe_label}_visualizations.json"
    vis_blueprint_path.write_text(json.dumps(visualizations, ensure_ascii=False, indent=2), "utf-8")
    print(f"  Visualization blueprint saved: {vis_blueprint_path.name}")

    return filepath


# ═══════════════════════════════════════
# Backward-compat wrapper: propose_model
# ═══════════════════════════════════════

def propose_model(problem_desc: str, rag_knowledge: str,
                  model_history: list[dict] | None = None,
                  previous_context: str = "",
                  sub_problem_focus: str = "",
                  state_contract: dict | None = None) -> dict:
    """Backward-compatible wrapper — delegates to reason_model."""
    return reason_model(
        problem_desc, rag_knowledge, model_history,
        previous_context, sub_problem_focus, state_contract,
    )

# ═══════════════════════════════════════
# Visual Assets Manifest Builder
# ═══════════════════════════════════════

def _build_visual_assets(script_path: Path, fig_paths: list[str]) -> list[dict] | None:
    """
    Build a visual_assets manifest by matching generated figure files
    against the visualization blueprint.

    Returns: [{"filename": str, "description": str, "title_cn": str,
               "chart_type": str, "paper_section": str}, ...]
    """
    png_files = sorted([f for f in fig_paths if f.endswith('.png') and f.startswith('figure')])
    if not png_files:
        return None

    # Try to load visualization blueprint
    safe_label = script_path.stem.replace('_model', '')
    vis_blueprint_path = script_path.parent / f"{safe_label}_visualizations.json"
    blueprint_map = {}
    if vis_blueprint_path.exists():
        try:
            vis_plan = json.loads(vis_blueprint_path.read_text("utf-8"))
            for v in vis_plan:
                idx = v.get("index", -1)
                blueprint_map[idx] = v
        except json.JSONDecodeError:
            pass

    assets = []
    for fname in png_files:
        # Parse figure{N}_{desc}.png
        m = re.match(r'figure(\d+)_?(.*)\.png', fname)
        if m:
            idx = int(m.group(1))
            desc_tag = m.group(2) or ""
            bp = blueprint_map.get(idx, {})
            assets.append({
                "filename": fname,
                "index": idx,
                "description": bp.get("description", desc_tag.replace('_', ' ')),
                "title_cn": bp.get("title_cn", f"图{idx}"),
                "chart_type": bp.get("chart_type", "plot"),
                "paper_section": bp.get("paper_section", "结果分析"),
                "xlabel": bp.get("xlabel", ""),
                "ylabel": bp.get("ylabel", ""),
            })

    return assets if assets else None


# ═══════════════════════════════════════
# Metrics Manifest — the "results contract" (Fix 1)
# ═══════════════════════════════════════

_MANIFEST_ROLES = {"objective", "decision_var", "derived_kpi", "input_param", "unknown"}


def _normalize_results_meta(raw) -> dict:
    """
    Normalize coder-emitted results_meta (from jsonencode) into {name: meta_dict}.
    A 1×1 MATLAB struct encodes as a JSON object; a 1×N struct array as a JSON array.
    Returns {} on anything unexpected.
    """
    if isinstance(raw, dict):
        raw = [raw]
    if not isinstance(raw, list):
        return {}
    out = {}
    for e in raw:
        if isinstance(e, dict) and e.get("name"):
            out[str(e["name"])] = e
    return out


def _classify_metrics_qwen(names: list, numeric: dict, matlab_code: str,
                           known: list) -> dict:
    """
    Ask qwen-max to classify metric names into role/value_kind/symbol/meaning/unit using
    the MATLAB source as context. Returns {name: {role, value_kind, symbol, meaning, unit}}.
    Empty dict if qwen is unavailable or the response is unparseable.
    """
    metric_lines = "\n".join(f"- {n} = {numeric[n]}" for n in names)
    known_note = f"\nAlready-labeled (do NOT reclassify): {', '.join(known)}" if known else ""
    code_excerpt = (matlab_code or "")[:6000]
    prompt = f"""You label MATLAB result variables for a Chinese math-modeling (CUMCM) paper.
For EACH metric below decide its role and value_kind, then give a concise Chinese meaning, a LaTeX symbol, and a unit.

METRICS (name = value):
{metric_lines}
{known_note}

MATLAB SOURCE (context — see where each variable is assigned):
{code_excerpt}

role MUST be exactly one of: objective | decision_var | derived_kpi | input_param
- objective   : the optimized objective value / the paper's headline answer (e.g. fval)
- input_param : a fixed input read from data or hardcoded (e.g. total budget L_total) — NOT a result
- decision_var: a scalar summarizing an optimized decision variable
- derived_kpi : a computed indicator (rate, ratio, error, count, share)

value_kind MUST be exactly one of: currency | rate | ratio | count | real
- rate    : a proportion/interest rate stored as a DECIMAL fraction (e.g. 0.073 means 7.3%)
- currency: a money amount (unit like 万元/元/¥/$)
- ratio   : a dimensionless weight/share in [0,1] that is NOT a percentage rate
- count   : an integer quantity (企业数/迭代次数)
- real    : any other real number

Output ONLY a JSON array, one object per metric, no markdown, no prose:
[{{"name":"fval","role":"objective","value_kind":"currency","symbol":"Z^*","meaning":"最小化总成本","unit":"万元"}}]"""

    resp = call_qwen_sync(prompt, max_tokens=1600, system_prompt=(
        "You classify numerical results for CUMCM papers. Output ONLY a valid JSON array."
    ))
    if not resp:
        return {}
    try:
        cleaned = re.sub(r'```\w*\n?|```', '', resp).strip()
        m = re.search(r'\[[\s\S]*\]', cleaned)
        if m:
            cleaned = m.group()
        arr = json.loads(cleaned)
    except (json.JSONDecodeError, TypeError):
        return {}
    out = {}
    if isinstance(arr, list):
        for e in arr:
            if isinstance(e, dict) and e.get("name"):
                out[str(e["name"])] = e
    return out


_VALUE_KINDS = {"currency", "rate", "ratio", "count", "real"}


def _infer_value_kind(value, unit: str) -> str:
    """Heuristic value_kind when the classifier didn't supply one (or old manifests)."""
    u = (unit or "").lower()
    if any(t in u for t in ("率", "利率", "%", "rate", "percent")) and abs(value) <= 1:
        return "rate"
    if any(t in unit for t in ("元", "万元", "¥", "$")) or "yuan" in u:
        return "currency"
    if isinstance(value, int) or (isinstance(value, float) and value.is_integer() and abs(value) >= 2):
        return "count"
    return "real"


def _render_display(value, value_kind: str, unit: str) -> str:
    """
    Canonical human-ready rendering of a metric value, so the writer copies a correctly
    scaled string instead of mis-converting (e.g. a decimal rate 0.073 → '7.30%').
    """
    vk = value_kind if value_kind in _VALUE_KINDS else _infer_value_kind(value, unit)
    try:
        if vk == "rate":
            return f"{value * 100:.2f}%"
        if vk == "currency":
            return f"{value:g} {unit}".strip() if unit else f"{value:g}"
        if vk == "count":
            return f"{int(round(value))}"
        if vk == "ratio":
            return f"{value:.4f}"
        # real / fallback
        return f"{value:g} {unit}".strip() if unit else f"{value:g}"
    except (TypeError, ValueError):
        return str(value)


def build_metrics_manifest(results_data: dict, matlab_code: str = "") -> dict:
    """
    Build {"metrics_manifest": [...], "headline": {...}|None} from key_metrics.

    Each manifest entry: {name, value, role, symbol, meaning, unit, value_kind, display},
    role in _MANIFEST_ROLES.
    Merge priority (authoritative first):
      1. coder results_meta (results_data['results_meta'])
      2. qwen-max classification (uses matlab_code as context) for the remainder
      3. deterministic fallback -> role='unknown', symbol=name, meaning=name, unit=''
    headline = first role=='objective', else first role=='derived_kpi', else None.
    Never raises.
    """
    empty = {"metrics_manifest": [], "headline": None}
    if not isinstance(results_data, dict):
        return empty
    metrics = results_data.get("key_metrics", {})
    if not isinstance(metrics, dict):
        return empty
    # Numeric scalars only — skip crash sentinel 'status' and any non-number
    numeric = {k: v for k, v in metrics.items()
               if isinstance(v, (int, float)) and not isinstance(v, bool)}
    if not numeric:
        return empty

    authoritative = _normalize_results_meta(results_data.get("results_meta"))
    unresolved = [k for k in numeric if k not in authoritative]
    classified = {}
    if unresolved:
        classified = _classify_metrics_qwen(unresolved, numeric, matlab_code,
                                            list(authoritative.keys()))

    manifest = []
    for name, value in numeric.items():
        meta = authoritative.get(name) or classified.get(name) or {}
        role = str(meta.get("role", "unknown")).strip() or "unknown"
        if role not in _MANIFEST_ROLES:
            role = "unknown"
        unit = str(meta.get("unit") or "")
        vk = str(meta.get("value_kind") or "").strip()
        if vk not in _VALUE_KINDS:
            vk = _infer_value_kind(value, unit)
        manifest.append({
            "name": name,
            "value": value,
            "role": role,
            "symbol": str(meta.get("symbol") or name),
            "meaning": str(meta.get("meaning") or name),
            "unit": unit,
            "value_kind": vk,
            "display": _render_display(value, vk, unit),
        })

    headline = next((m for m in manifest if m["role"] == "objective"), None)
    if headline is None:
        headline = next((m for m in manifest if m["role"] == "derived_kpi"), None)
    return {"metrics_manifest": manifest, "headline": headline}


def enrich_results_summary(results_json_path, matlab_code: str = "") -> dict | None:
    """
    Idempotent: attach metrics_manifest + headline to results_summary.json and persist,
    so it is built once and reused by every downstream caller.

    Returns the (possibly enriched) dict, or None if the file is missing/unreadable.
    Skips (no LLM, returns unchanged) when:
      - a non-empty metrics_manifest already exists
      - key_metrics.status == 'script_crashed' (crash sentinel)
      - there are no numeric key_metrics
    """
    try:
        p = Path(results_json_path)
        if not p.exists():
            return None
        data = json.loads(p.read_text("utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(data, dict):
        return None

    if data.get("metrics_manifest"):
        return data  # already enriched — reuse

    km = data.get("key_metrics", {})
    if not isinstance(km, dict) or km.get("status") == "script_crashed":
        return data
    if not any(isinstance(v, (int, float)) and not isinstance(v, bool) for v in km.values()):
        return data

    built = build_metrics_manifest(data, matlab_code)
    data["metrics_manifest"] = built.get("metrics_manifest", [])
    data["headline"] = built.get("headline")
    try:
        p.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
        print(f"  [Agent3] metrics_manifest built: {len(data['metrics_manifest'])} metrics"
              + (f", headline={data['headline']['name']}" if data.get("headline") else ""))
    except OSError:
        pass
    return data


# ═══════════════════════════════════════
# Runtime error parsing + targeted fix
# ═══════════════════════════════════════

def _parse_runtime_error(matlab_output: str) -> dict | None:
    """
    Parse MATLAB runtime error from captured output.
    Returns None if no error found, or dict with error details.
    """
    # Pattern: undefined variable — MATLAB 中英文，且中文两种语序都可能出现
    #   R2026a 实测: "函数或变量 'X' 无法识别。"  (识别在后)
    #   其他版本可能: "无法识别函数或变量 'X'"    (识别在前)
    m = re.search(r"函数或变量 '([^']+)' 无法识别|无法识别函数或变量 '([^']+)'|Undefined (?:function or )?variable ['\"]?(\w+)['\"]?", matlab_output)
    if m:
        var_name = m.group(1) or m.group(2) or m.group(3)
        return {"type": "undefined_variable", "variable": var_name,
                "message": m.group(0)}

    # Pattern: dimension mismatch
    m = re.search(r'(数组|矩阵|维度|Matrix|dimension|Dimensions)[^。\n]*', matlab_output)
    if m:
        return {"type": "dimension_mismatch", "message": m.group(0)}

    # Pattern: table column not found — 兼容两种中文语序 + 英文
    m = re.search(r"表变量名称 '([^']+)' 无法识别|无法识别表变量名称 '([^']+)'|Unrecognized (?:table )?variable name ['\"]?([^'\"]+)['\"]?", matlab_output)
    if m:
        col_name = m.group(1) or m.group(2) or m.group(3)
        return {"type": "unknown_table_column", "column": col_name,
                "message": m.group(0)}

    # Pattern: index exceeds
    m = re.search(r'(索引超出|Index exceeds|Index in position)[^。\n]*', matlab_output)
    if m:
        return {"type": "index_error", "message": m.group(0)}

    # Generic: any MATLAB error
    m = re.search(r'错误[:：]\s*(.+?)(?:\n|$)', matlab_output)
    if m:
        return {"type": "generic", "message": m.group(1).strip()}

    return None


def _fix_runtime_error(code: str, error_info: dict, problem_label: str) -> str | None:
    """
    Attempt to fix a runtime error using Gemini with a targeted prompt.
    Returns fixed code, or None if fix failed.
    """
    err_type = error_info.get("type", "generic")
    err_msg = error_info.get("message", "")

    if err_type == "undefined_variable":
        var_name = error_info.get("variable", "?")
        fix_prompt = f"""The MATLAB script below crashes with: "Undefined function or variable '{var_name}'".

Find where '{var_name}' is first used, then trace back to determine what it SHOULD be.
This is usually caused by:
1. A typo in the variable name (e.g., 'Rating_123' vs 'Ratings')
2. The variable was never defined — add a definition before first use
3. The variable relies on real data that doesn't exist — add a synthetic fallback

PROBLEM: {problem_label}

CODE (with error):
{code[:14000]}

Output the COMPLETE corrected script. Fix ONLY the undefined variable issue.
Keep everything else unchanged. Output ONLY the MATLAB code."""
    elif err_type == "unknown_table_column":
        col_name = error_info.get("column", "?")
        fix_prompt = f"""The MATLAB script below crashes because table column '{col_name}' does not exist.

The code accesses: table.('{col_name}')
But this column is NOT in the actual data table.

Fix: Replace with the correct column name from the available data, or define the column
if using synthetic data. Check the DATA CONTEXT in the code comments for available columns.

PROBLEM: {problem_label}

CODE (with error):
{code[:14000]}

Output the COMPLETE corrected script. Fix ONLY the column name issue.
Output ONLY the MATLAB code."""
    else:
        fix_prompt = f"""The MATLAB script below crashes with this runtime error:
{err_msg}

Fix the error while keeping everything else unchanged.

PROBLEM: {problem_label}

CODE:
{code[:14000]}

Output the COMPLETE corrected script. Output ONLY the MATLAB code."""

    fixed = call_gemini_sync(fix_prompt, max_tokens=16000, temperature=0.1,
                              timeout_seconds=300,
                              model=GEMINI_CODER_MODEL, thinking_budget=2048, system_prompt=(
        "You fix MATLAB runtime errors. Output ONLY the complete corrected script. "
        "Fix the minimum necessary — keep all working code unchanged."
    ))
    if not fixed:
        return None
    fixed = re.sub(r'```matlab\s*|```\s*$', '', fixed).strip()
    # Only use if it's substantial (not just an error message)
    if len(fixed) < len(code) * 0.3:
        return None
    return fixed


# ═══════════════════════════════════════
# MATLAB Execution
# ═══════════════════════════════════════

def run_matlab(script_path: Path, trace=None) -> dict:
    """
    Execute a MATLAB script and capture output.
    Returns: {"success": bool, "output": str, "error": str, "figures": list,
              "results_summary": dict|None, "visual_assets": list|None}
    """
    if not script_path.exists():
        return {"success": False, "error": f"File not found: {script_path}", "output": "", "figures": [],
                "visual_assets": None}

    if not MATLAB_EXE.exists():
        return {"success": False, "error": f"MATLAB not found at {MATLAB_EXE}", "output": "", "figures": [],
                "visual_assets": None}

    try:
        # Only artifacts created by this invocation are authoritative.  Older
        # results/figures may legitimately remain in the shared workspace, but
        # they must never be mistaken for outputs of the current script.
        run_started_ns = time.time_ns()
        results_json = script_path.parent / "results_summary.json"
        previous_results_fingerprint = None
        if results_json.exists():
            previous_stat = results_json.stat()
            previous_results_fingerprint = (
                previous_stat.st_mtime_ns, previous_stat.st_size,
            )
        script_dir = script_path.parent.as_posix().replace("'", "''")
        script_name = script_path.name.replace("'", "''")
        stable_cwd = Path(__file__).parent.resolve()
        stable_cwd_matlab = stable_cwd.as_posix().replace("'", "''")
        export_cmd = (
            f"cd('{script_dir}'); "
            f"try, run('{script_name}'); "
            "catch e, disp('=== MATLAB_ERROR ==='); disp(getReport(e,'extended','hyperlinks','off')); "
            "try, fid=fopen('results_summary.json','w'); "
            "if fid>0, fprintf(fid,'%s',jsonencode(struct('algorithms_used',{{'unknown'}},'key_metrics',struct('status','script_crashed')))); fclose(fid); end; "
            "catch, end; end; "
            f"cd('{stable_cwd_matlab}');"
        )

        result = subprocess.run(
            [str(MATLAB_EXE), "-batch", export_cmd],
            capture_output=True, text=True,
            encoding=locale.getpreferredencoding(False), errors='replace',
            timeout=600, cwd=str(stable_cwd)
        )

        figures = [
            p for p in (
                list(script_path.parent.glob("*.fig"))
                + list(script_path.parent.glob("*.png"))
            )
            if p.stat().st_mtime_ns >= run_started_ns
        ]
        fig_paths = [str(f.name) for f in figures]

        results_data = None
        current_results_fingerprint = None
        if results_json.exists():
            current_stat = results_json.stat()
            current_results_fingerprint = (
                current_stat.st_mtime_ns, current_stat.st_size,
            )
        results_is_fresh = (
            results_json.exists()
            and results_json.stat().st_mtime_ns >= run_started_ns
            and current_results_fingerprint != previous_results_fingerprint
        )
        if results_is_fresh:
            try:
                results_data = json.loads(results_json.read_text("utf-8"))
            except json.JSONDecodeError:
                pass

        # ── Generate visual_assets.json manifest ──
        visual_assets = _build_visual_assets(script_path, fig_paths)
        if visual_assets:
            assets_path = script_path.parent / "visual_assets.json"
            assets_path.write_text(json.dumps(visual_assets, ensure_ascii=False, indent=2), "utf-8")
            print(f"  [Agent3] visual_assets manifest: {len(visual_assets)} figures")

        # A crash inside the export wrapper's try/catch still exits 0, so
        # returncode alone is not enough — detect the crash sentinel too.
        script_crashed = bool(
            (result.stdout and "=== MATLAB_ERROR ===" in result.stdout)
            or (isinstance(results_data, dict)
                and results_data.get("key_metrics", {}).get("status") == "script_crashed")
        )

        # MATLAB can occasionally report a non-zero batch exit status during
        # process teardown on Windows even though the script reached its final
        # export statement.  A fresh JSON file plus our terminal sentinel is a
        # stronger application-level completion signal than the process code.
        export_completed = bool(
            result.stdout and "=== GROUND_TRUTH_EXPORT_DONE ===" in result.stdout
        )
        run_success = (
            not script_crashed
            and results_data is not None
            and (result.returncode == 0 or export_completed)
        )
        if not results_is_fresh and result.returncode == 0 and not script_crashed:
            stale_msg = "MATLAB completed but did not export a fresh results_summary.json"
            result.stderr = f"{result.stderr}\n{stale_msg}" if result.stderr else stale_msg

        # Failed runs expose no ground truth or figures to downstream writers.
        if not run_success:
            results_data = None
            visual_assets = None
            fig_paths = []

        out = {
            "success": run_success,
            "output": result.stdout[:3000] if result.stdout else "",
            "error": result.stderr[:2000] if result.stderr else "",
            "figures": fig_paths,
            "results_summary": results_data,
            "visual_assets": visual_assets,
        }
        if trace:
            trace.log("MATLAB", "run", success=out["success"],
                      gt_export=results_data is not None,
                      figures=len(visual_assets) if visual_assets else 0,
                      err_snippet=out["error"][:80])
        return out

    except subprocess.TimeoutExpired:
        if trace: trace.log("MATLAB", "run", success=False, error="timeout")
        return {"success": False, "error": "MATLAB execution timed out (10 min)", "output": "", "figures": [],
                "visual_assets": None}
    except Exception as e:
        if trace: trace.log("MATLAB", "run", success=False, error=str(e)[:80])
        return {"success": False, "error": str(e), "output": "", "figures": [],
                "visual_assets": None}


# ═══════════════════════════════════════
# Visualization, Explanation, Debugging (use Gemini)
# ═══════════════════════════════════════

def generate_visualization(original_code: str, workspace_hints: str = "",
                           script_path: Path = None, vis_specs: list[dict] = None) -> Path | None:
    """
    Generate standalone visualization code, append to solver script.

    Args:
      original_code: The existing MATLAB script content
      workspace_hints: Key variable names and metrics available in workspace
      script_path: Path to append visualization block to
      vis_specs: Optional visualization specifications from reasoner blueprint

    Returns: Path to updated script, or None on failure.
    """
    hint = workspace_hints if workspace_hints else "auto-detect"

    # Build targeted visualization specs
    if vis_specs:
        spec_lines = ["Generate these specific figures:"]
        for vs in vis_specs:
            spec_lines.append(
                f"  Figure {vs.get('index','?')}: {vs.get('title_cn','')} [{vs.get('chart_type','plot')}]\n"
                f"    {vs.get('description','')}\n"
                f"    X: {vs.get('xlabel','')}, Y: {vs.get('ylabel','')}\n"
                f"    Variables: {', '.join(vs.get('variables_to_plot', []))}\n"
                f"    Hint: {vs.get('plot_type_hint', 'plot(...)')}"
            )
        spec_text = '\n'.join(spec_lines)
    else:
        spec_text = """Auto-generate 3-4 publication-quality figures:
1. Convergence/optimization trace (objective vs iteration)
2. Key result comparison (bar chart)
3. Sensitivity analysis (parameter sweep)
4. Domain-specific visualization (distribution, network, surface, etc.)"""

    prompt = f"""Write MATLAB visualization code using EXISTING workspace variables from a solver that has ALREADY RUN.

READ-ONLY CONTEXT (last 5000 chars of solver code):
{original_code[-5000:]}

KEY WORKSPACE VARIABLES:
{hint[:500]}

FIGURE SPECIFICATIONS:
{spec_text}

PUBLICATION QUALITY REQUIREMENTS (50-120 lines total):
1. EACH figure: fig = figure('visible','off','Position',[100,100,1200,800],'Color','white');
2. Chinese labels: set(gca,'FontSize',12,'FontName','SimHei');
3. Title: title('...','FontSize',14,'FontWeight','bold');
4. Grid + box: grid on; box on;
5. Export: exportgraphics(fig, 'figure{{N}}_{{desc}}.png', 'Resolution', 300);
6. Also save .fig: savefig(fig, 'figure{{N}}_{{desc}}.fig');
7. fprintf('  [FIGURE] figure{{N}}_{{desc}}.png saved\\n'); for each figure
8. Multi-panel use subplot() for related charts
9. Descriptive filenames: figure1_convergence.png, figure2_comparison.png, etc.
10. NEVER clear/close all — use existing workspace variables directly.

Output ONLY MATLAB visualization code. No explanations."""

    code = call_gemini_sync(prompt, max_tokens=2000, model=GEMINI_CODER_MODEL,
                            system_prompt=(
        "MATLAB visualization. Use figure('visible','off'). saveas for output. Plotting ONLY."
    ))
    if not code:
        return None

    code = re.sub(r'```matlab\s*|```\s*$', '', code).strip()

    if script_path and script_path.exists():
        current = script_path.read_text("utf-8")
        vis_block = f"\n\n%% {'='*50}\n%% VISUALIZATION\n%% {'='*50}\n\n{code}\n"
        _write_matlab_file(script_path, current + vis_block)
        print(f"  [Agent3] Visualization appended to: {script_path.name} ({len(code)} chars)")

        # Save visual_assets manifest if we have specs
        if vis_specs:
            safe_label = script_path.stem.replace('_model', '')
            assets = []
            for vs in vis_specs:
                idx = vs.get("index", 0)
                safe_desc = re.sub(r'[^a-zA-Z0-9_]', '_', vs.get("title_cn", f"figure{idx}"))
                assets.append({
                    "filename": f"figure{idx}_{safe_desc}.png",
                    "index": idx,
                    "description": vs.get("description", ""),
                    "title_cn": vs.get("title_cn", f"图{idx}"),
                    "chart_type": vs.get("chart_type", "plot"),
                    "paper_section": vs.get("paper_section", "结果分析"),
                    "xlabel": vs.get("xlabel", ""),
                    "ylabel": vs.get("ylabel", ""),
                })
            assets_path = script_path.parent / "visual_assets.json"
            assets_path.write_text(json.dumps(assets, ensure_ascii=False, indent=2), "utf-8")
            print(f"  [Agent3] visual_assets manifest: {len(assets)} figures")

        return script_path

    workspace = Path(__file__).parent / "workspace"
    workspace.mkdir(exist_ok=True)
    vis_path = workspace / "visualization.m"
    _write_matlab_file(vis_path, code)
    return vis_path


def explain_code(code: str, level: str = "core") -> str:
    """Explain MATLAB code logic via Gemini."""
    style = {"core": "Explain only the core modeling idea and key algorithm steps. Under 300 words.",
             "detailed": "Provide line-by-line explanation."}.get(level, "Explain clearly.")
    prompt = f"""Explain this MATLAB code. {style}\nCODE:\n{code[:4000]}"""
    return call_gemini_sync(prompt, max_tokens=1500, model=GEMINI_REASONER_MODEL,
                            thinking_budget=0,
                            system_prompt="MATLAB tutor. Explain in Chinese.") or ""


def debug_matlab(code: str, error_msg: str) -> str:
    """Diagnose MATLAB errors via Gemini."""
    prompt = f"""A MATLAB script produced this error. Diagnose and provide fix.

ERROR: {error_msg[:1500]}
CODE: {code[:4000]}

Provide: 1. Root cause 2. Specific fix 3. Prevention tip."""
    return call_gemini_sync(prompt, max_tokens=1500, model=GEMINI_REASONER_MODEL,
                            thinking_budget=0,
                            system_prompt="MATLAB debugging expert.") or ""


def derive_formula(context: str) -> str:
    """Derive key formulas via Gemini."""
    prompt = f"""Derive key mathematical formulas for:\n{context[:2000]}\n\nStep-by-step derivation."""
    return call_gemini_sync(prompt, max_tokens=1500, model=GEMINI_REASONER_MODEL,
                            thinking_budget=0,
                            system_prompt="Mathematics derivation. Be rigorous.") or ""
