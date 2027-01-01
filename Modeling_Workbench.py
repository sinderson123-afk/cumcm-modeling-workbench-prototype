"""
Modeling_Workbench.py — Agent0 Workflow Coordinator
=====================================================
Interactive CUMCM modeling workbench. Coordinates Agent2 (RAG),
Agent3 (Modeling+MATLAB), and Agent4 (Writing) in a step-by-step flow.
Agent0 confirms each major step before proceeding.

Usage:
  py Modeling_Workbench.py
  From main.py: [16] Modeling Workbench
"""

import sys
import json
import re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config import DB_DIR, RUNS_DIR
import time


def build_rag_context(chunks: list[dict], max_text_per_chunk: int = 800) -> str:
    """
    Format RAG results into rich context for downstream agents.

    Includes actual text content (not just metadata). Uses regex to ensure
    truncation never cuts through LaTeX formulas or mid-sentence.

    When chunks carry _low_relevance_warning, inserts a caution prefix.
    """
    if not chunks:
        return "(No relevant papers found in knowledge base.)"

    parts = []
    has_warning = any(c.get("_low_relevance_warning") for c in chunks)

    if has_warning:
        parts.append(
            "WARNING: The following references have low relevance scores. "
            "Use them only for broad inspiration. Do NOT copy their specific methods "
            "unless they clearly apply to the current problem.\n"
        )

    for i, c in enumerate(chunks):
        text = c.get("text", "")

        if len(text) > max_text_per_chunk:
            cut = max_text_per_chunk
            # Extend to next sentence boundary
            for pat in [r'[。；\n](?=[^$]*$)', r'(?<=\$)\s*(?=[^$]*$)']:
                m = re.search(pat, text[cut:cut + 300])
                if m:
                    cut += m.start() + 1
                    break
            # If inside a LaTeX block, extend further to find closure
            dollar_count = text[:cut].count('$$') + text[:cut].count('$') - text[:cut].count('\\$')
            if dollar_count % 2 != 0:
                next_close = text.find('$', cut + 1)
                if 0 < next_close < cut + 500:
                    cut = next_close + 1
            text = text[:cut].rstrip() + " ..."

        competition = c.get("competition", "CUMCM")
        src = (
            f"[Source {i + 1}] {competition} | {c.get('year', '?')} | {c.get('filename', '?')}\n"
            f"  Section: {c.get('heading_path', '?')}\n"
            f"  Relevance: {c.get('score', 0):.3f}"
        )
        if c.get("_combined_score"):
            src += f" (combined: {c['_combined_score']:.3f})"
        if c.get("_low_relevance_warning"):
            src += " [LOW RELEVANCE]"
        if c.get("_transfer_rule"):
            src += f"\n  Transfer rule: {c['_transfer_rule']}"
        if c.get("_non_transferable_aspects"):
            src += "\n  Do not transfer: " + "、".join(c["_non_transferable_aspects"])
        src += f"\n  Content: {text}\n"
        parts.append(src)

    return "\n".join(parts)


def _capture_matlab_execution(problem_state, checkpoint_session, subproblem_id: str,
                              matlab_result: dict, script_path: Path,
                              parameters: dict, input_files: list[Path],
                              failure_reason: str,
                              base_state: dict | None = None) -> tuple[dict | None, dict | None, str | None]:
    """Build provenance for every run and publish only contract-matched results.

    This deliberately does not depend on ``checkpoint_session.enabled``: Codex
    advice is optional, while execution provenance is part of the deterministic
    pipeline contract.
    """
    execution_contract = None
    contract_error = None
    valid_result = bool(
        matlab_result.get("success")
        and isinstance(matlab_result.get("results_summary"), dict)
    )
    try:
        execution_contract = checkpoint_session.execution_result(
            subproblem_id, matlab_result, script_path, parameters,
            input_files, base_state=base_state,
        )
    except (ValueError, OSError, TypeError) as exc:
        valid_result = False
        contract_error = str(exc)

    enriched = None
    if valid_result:
        try:
            enriched = problem_state.register_results(
                subproblem_id, matlab_result["results_summary"],
                execution_result=execution_contract,
            )
        except ValueError as exc:
            valid_result = False
            contract_error = str(exc)

    if not valid_result:
        if execution_contract is None and base_state is not None:
            current_state = checkpoint_session.capture_execution_state()
            if current_state != base_state:
                stale_error = "stale execution: state changed before invalid result handling"
                contract_error = (
                    f"{contract_error}; {stale_error}" if contract_error else stale_error
                )
                return enriched, execution_contract, contract_error
        try:
            problem_state.invalidate_results(
                subproblem_id,
                "execution_contract_failed" if contract_error else failure_reason,
                execution_result=execution_contract,
            )
        except ValueError as exc:
            # A stale execution must never erase a newer accepted result.
            # Preserve the current state and surface the optimistic-lock error.
            contract_error = f"{contract_error}; {exc}" if contract_error else str(exc)
            if execution_contract is not None:
                try:
                    problem_state.record_execution(
                        execution_contract, allow_stale=True,
                    )
                except ValueError as audit_exc:
                    contract_error += f"; execution audit rejected: {audit_exc}"
    return enriched, execution_contract, contract_error


def confirm_action(prompt: str) -> bool:
    """Ask user to confirm an action. Returns True for yes."""
    resp = input(f"\n{prompt} (y/n): ").strip().lower()
    return resp in ("y", "yes", "")


def confirm_edit(prompt: str) -> str:
    """Ask user to confirm, with edit option. Returns: 'y', 'n', 'e'"""
    resp = input(f"\n{prompt} (y=继续 / n=跳过 / e=编辑): ").strip().lower()
    if resp in ("y", "yes", ""):
        return "y"
    if resp == "e":
        return "e"
    return "n"


def print_section(title: str):
    """Print a formatted section header."""
    print(f"\n{'─' * 55}")
    print(f"  {title}")
    print(f"{'─' * 55}")


def review_checkpoint(title: str, content_preview: str, filepath: Path = None) -> str:
    """
    Pause pipeline for user review of generated content.

    Returns: 'c'=continue, 'r'=regenerate, 'e'=edit file, 's'=skip
    """
    print(f"\n{'─'*40}")
    print(f"  [REVIEW] {title}")
    print(f"{'─'*40}")
    print(f"  {content_preview[:400]}")
    if len(content_preview) > 400:
        print(f"  ... ({len(content_preview)} chars total)")
    if filepath:
        print(f"  📁 文件: {filepath.name}")

    action = input("\n  (c=继续 / r=重新生成 / e=编辑文件 / s=跳过): ").strip().lower()
    if action == 'e' and filepath:
        print(f"  请在编辑器中修改: {filepath}")
        print(f"  修改完成后按 Enter 继续...")
        input()
        return 'c'
    return action if action in ('c', 'r', 's') else 'c'


# ═══════════════════════════════════════
# Data Import & Parsing
# ═══════════════════════════════════════

def _smart_var_name(filename: str, sheet: str = "") -> str:
    """
    Map Chinese file/sheet names to readable MATLAB variable names.
    Uses content-based heuristics: keywords in the original name
    determine the English identifier.
    """
    combined = filename + sheet
    # Normalize: extract key Chinese terms
    if "附件1" in combined or ("123家" in combined and "有信贷" in combined):
        prefix = "attachment1"
    elif "附件2" in combined or ("302家" in combined and "无信贷" in combined):
        prefix = "attachment2"
    elif "附件3" in combined or "利率" in combined or "流失率" in combined:
        prefix = "attachment3"
    else:
        # Fallback: use alphanumeric-only stem
        import re as _re
        prefix = _re.sub(r'[^a-zA-Z0-9]', '_', filename)[:30]

    if not sheet:
        return prefix

    # Map sheet names to English
    if "企业信息" in sheet:
        suffix = "enterprises"
    elif "进项发票" in sheet or ("进项" in sheet and "发票" in sheet):
        suffix = "invoices_in"
    elif "销项发票" in sheet or ("销项" in sheet and "发票" in sheet):
        suffix = "invoices_out"
    elif "Sheet1" in sheet or "利率" in sheet:
        suffix = "rate_churn"
    else:
        import re as _re
        suffix = _re.sub(r'[^a-zA-Z0-9]', '_', sheet)[:20]

    return f"{prefix}_{suffix}"


def _parse_data_files(data_dir: Path) -> dict:
    """
    Scan a directory for data files (.csv, .xlsx, .mat, .txt),
    parse them, and return a structured summary plus MATLAB loader code.

    For Excel files: each sheet is exported as a CSV to workspace/data/,
    and problem_data.m loads them via readtable(). This preserves ALL rows,
    not just samples.

    Returns: {
        "files": [{"name", "format", "sheets/rows", "columns", "missing"}],
        "variables": [{"name", "type", "range", "mean", "count"}],
        "loader_code": str (MATLAB script to load all data),
        "summary_text": str (human-readable for paper),
        "summary_json": dict (structured for agent3 prompt injection)
    }
    """
    import pandas as pd
    import numpy as np

    data_dir.mkdir(exist_ok=True, parents=True)
    files = sorted(data_dir.glob("*"))
    if not files:
        return {"files": [], "variables": [], "loader_code": "", "summary_text": "", "summary_json": {}}

    file_list = []
    all_variables = []
    loader_lines = [
        "% === Data Loader (auto-generated) ===",
        "% All data exported from original Excel/CSV files",
        "% Use readtable() for structured access",
        "%",
        "% IMPORTANT: Chinese column names require dynamic access:",
        "%   table.('列名')  ✓ CORRECT",
        "%   table.列名       ✗ CRASHES MATLAB",
        "% Example: attachment1_enterprises.('信誉评级')",
        "%",
        "rng(42);",
        "",
        "fprintf('Loading problem data...\\n');",
    ]
    csv_exports = []  # Track exported CSVs for cleanup reference

    for f in files:
        # Skip CSVs generated by this parser (attachment* pattern)
        if f.stem.startswith("attachment") and f.suffix.lower() == ".csv":
            continue

        if f.suffix.lower() in (".csv", ".txt"):
            try:
                df = pd.read_csv(f)
                safe_name = _smart_var_name(f.stem)
                # Export to workspace/data/ as clean CSV
                csv_path = data_dir / f"{safe_name}.csv"
                df.to_csv(csv_path, index=False, encoding='utf-8')
                csv_exports.append(csv_path.name)
                loader_lines.append(f"{safe_name} = readtable('data/{csv_path.name}', 'PreserveVariableNames', true);")
                loader_lines.append(f"fprintf('  Loaded {safe_name}: %d rows\\n', height({safe_name}));")
                file_list.append({
                    "name": f.name, "format": "csv", "rows": len(df),
                    "columns": list(df.columns),
                    "missing": int(df.isnull().sum().sum()),
                    "csv_export": csv_path.name,
                })
                # Numeric column analysis
                for col in df.select_dtypes(include=[np.number]).columns:
                    col_data = df[col].dropna()
                    if len(col_data) > 0:
                        var_name = re.sub(r'[^a-zA-Z0-9_]', '_', f"{safe_name}_{col}")
                        all_variables.append({
                            "name": var_name,
                            "original_column": col,
                            "source_file": f.name,
                            "type": "numeric",
                            "min": float(col_data.min()),
                            "max": float(col_data.max()),
                            "mean": float(col_data.mean()),
                            "count": len(col_data),
                            "access": f"{safe_name}.{re.sub(r'[^a-zA-Z0-9_]', '', col)}",
                        })
            except Exception as e:
                print(f"  [WARN] Failed to parse {f.name}: {e}")
                continue

        elif f.suffix.lower() in (".xlsx", ".xls"):
            try:
                xl = pd.ExcelFile(f)
                safe_name = _smart_var_name(f.stem)
                sheet_info = []
                total_rows = 0
                for sheet in xl.sheet_names:
                    df_sheet = pd.read_excel(f, sheet_name=sheet)
                    if df_sheet.empty:
                        continue
                    n_rows = len(df_sheet)
                    total_rows += n_rows
                    sheet_info.append({
                        "sheet": sheet, "rows": n_rows,
                        "columns": list(df_sheet.columns),
                    })
                    # Export each sheet as CSV
                    sheet_var = _smart_var_name(f.stem, sheet)
                    csv_name = f"{sheet_var}.csv"
                    csv_path = data_dir / csv_name
                    df_sheet.to_csv(csv_path, index=False, encoding='utf-8')
                    csv_exports.append(csv_name)
                    # MATLAB loader line
                    loader_lines.append(
                        f"{sheet_var} = readtable('data/{csv_name}', 'PreserveVariableNames', true);"
                    )
                    loader_lines.append(
                        f"fprintf('  Loaded {sheet_var}: %d rows\\n', height({sheet_var}));"
                    )
                    # Numeric column analysis (first 10 columns per sheet)
                    for col in df_sheet.select_dtypes(include=[np.number]).columns[:10]:
                        col_data = df_sheet[col].dropna()
                        if len(col_data) > 0:
                            clean_col = re.sub(r'[^a-zA-Z0-9]', '_', str(col))
                            var_full = f"{sheet_var}_{clean_col}"
                            all_variables.append({
                                "name": var_full,
                                "original_column": col,
                                "source_file": f"{f.name}/{sheet}",
                                "type": "numeric",
                                "min": float(col_data.min()),
                                "max": float(col_data.max()),
                                "mean": float(col_data.mean()),
                                "count": len(col_data),
                                "access": f"{sheet_var}.{clean_col}",
                            })

                file_list.append({
                    "name": f.name, "format": "excel",
                    "sheets": sheet_info,
                    "total_rows": total_rows,
                    "missing": 0,
                })
            except Exception as e:
                print(f"  [WARN] Failed to parse Excel {f.name}: {e}")
                continue

        elif f.suffix.lower() == ".mat":
            try:
                import scipy.io
                mat = scipy.io.loadmat(str(f))
                var_names = [k for k in mat.keys() if not k.startswith("__")]
                file_list.append({
                    "name": f.name, "format": "mat",
                    "rows": "N/A", "columns": var_names, "missing": 0
                })
            except ImportError:
                print(f"  [WARN] scipy not installed — skip .mat files")
                continue
        else:
            continue

    loader_lines.append("")
    loader_lines.append("fprintf('Data loading complete.\\n');")
    loader_code = "\n".join(loader_lines) if len(loader_lines) > 5 else ""

    # Summary text for paper
    summary_parts = [f"本研究使用数据集包含 {len(file_list)} 个文件, 共 {len(all_variables)} 个数值变量。"]
    for fl in file_list:
        if fl.get("sheets"):
            sheet_desc = ", ".join(f"{s['sheet']}({s['rows']}行)" for s in fl["sheets"][:3])
            summary_parts.append(f"- {fl['name']}: {fl['format'].upper()}格式, {fl['total_rows']}行({sheet_desc})")
        else:
            summary_parts.append(
                f"- {fl['name']}: {fl['format'].upper()}格式, {fl['rows']}行×{len(fl['columns'])}列, 缺失值{fl['missing']}个。"
            )
    summary_text = "\n".join(summary_parts)

    # Structured summary for agent3
    summary_json = {
        "num_files": len(file_list),
        "num_variables": len(all_variables),
        "file_list": file_list,
        "variables": all_variables[:30],
        "csv_exports": csv_exports,
    }

    return {
        "files": file_list,
        "variables": all_variables,
        "loader_code": loader_code,
        "summary_text": summary_text,
        "summary_json": summary_json,
        "csv_exports": csv_exports,
    }


def start_workbench():
    """Main entry point for the modeling workbench."""

    print("\n" + "=" * 60)
    print("   🎓 数学建模全流程工作台")
    print("   Agent0 coordinates: Agent2(RAG) → Agent3(Model) → Agent4(Write)")
    print("=" * 60)

    # ═══════════════════════════════════════
    # Step 1: Problem Selection
    # ═══════════════════════════════════════
    print_section("Step 1: 选题")

    # Year + Label first
    year_input = input("  请输入竞赛年份 (如 2025): ").strip()
    try:
        year = int(year_input)
    except ValueError:
        print("  无效年份，已取消。")
        return

    label = input("  请输入题号 (A/B/C/D/E): ").strip().upper()
    if label not in ("A", "B", "C", "D", "E"):
        print("  无效题号，已取消。")
        return

    # Import method selection
    print(f"\n  请选择导入方式:")
    print(f"    (1) 从文件导入 (PDF/DOCX/MD/TXT)")
    print(f"    (2) 从数据库读取已有赛题")
    print(f"    (3) 手动粘贴问题描述")
    import_method = input("  请输入 (1/2/3, 默认=2): ").strip() or "2"

    problem_text = ""

    if import_method == "1":
        # File import
        file_path_str = input("  请输入文件路径: ").strip().strip('"')
        source = Path(file_path_str)
        if not source.exists():
            # Try in Inbox/
            source = INBOX_DIR / source.name if hasattr(INBOX_DIR, '__truediv__') else source
            if not source.exists():
                print(f"  [ERROR] 文件不存在: {file_path_str}")
                return

        try:
            from Problem_Importer import import_problem
            md_path = import_problem(source, year, label)
            problem_text = md_path.read_text("utf-8")
            print(f"  [OK] 赛题文件已加载: {md_path.name} ({len(problem_text)} 字符)")
        except Exception as e:
            print(f"  [ERROR] 导入失败: {e}")
            return

    elif import_method == "2":
        # Database lookup
        problem_path = DB_DIR / str(year) / f"{year}_{label}_赛题.md"
        if problem_path.exists():
            problem_text = problem_path.read_text("utf-8")
            print(f"\n  [OK] 赛题文件已加载: {problem_path.name} ({len(problem_text)} 字符)")
        else:
            print(f"\n  [WARN] 数据库中无 {year}年{label}题，请选择其他方式。")
            print("  请手动粘贴问题描述 (输入 END 结束):")
            lines = []
            while True:
                line = input()
                if line.strip() == "END":
                    break
                lines.append(line)
            problem_text = "\n".join(lines)

    else:
        # Manual paste
        print("  请手动粘贴问题描述 (输入 END 结束):")
        lines = []
        while True:
            line = input()
            if line.strip() == "END":
                break
            lines.append(line)
        problem_text = "\n".join(lines)

    if not problem_text.strip():
        print("  问题描述为空，已取消。")
        return

    workspace = {
        "year": year,
        "label": label,
        "problem_text": problem_text,
        "rag_results": None,
        "model_proposal": None,
        "matlab_path": None,
        "draft_path": None,
    }

    ws_dir = Path(__file__).parent / "workspace"
    ws_dir.mkdir(exist_ok=True)

    # ── Trace session ──
    from trace_utils import TraceSession
    trace = TraceSession(ws_dir / f"{year}_{label}_trace.jsonl", f"{year}_{label}")
    workspace["_trace"] = trace

    # ═══════════════════════════════════════
    # Step 1.3: Data Import (real files → parsed summary + loader)
    # ═══════════════════════════════════════
    print_section("Step 1.3: 数据附件导入")
    data_dir = ws_dir / "data"
    parsed = _parse_data_files(data_dir)

    use_real_data = False
    if parsed["files"]:
        print(f"\n  检测到 {len(parsed['files'])} 个数据文件:")
        for fl in parsed["files"]:
            print(f"    - {fl['name']}: {fl['format']}, {fl['rows']}行×{len(fl['columns'])}列, 缺{fl['missing']}个")
        print(f"  共 {len(parsed['variables'])} 个数值变量可供建模使用。")
        choice = input("\n  是否使用真实数据？(y=使用 / n=生成模拟数据): ").strip().lower()
        if choice in ("y", "yes", ""):
            use_real_data = True
            workspace["data_parsed"] = parsed
            print(f"  [OK] 数据已解析, 变量清单已注册。")

            # Write loader script
            if parsed["loader_code"]:
                loader_path = ws_dir / "data_loader.m"
                loader_path.write_text(parsed["loader_code"], encoding="utf-8")
                print(f"  [OK] MATLAB 加载器: data_loader.m")
    else:
        print(f"\n  (workspace/data/ 为空, 将使用模拟数据)")

    # ═══════════════════════════════════════
    # Step 1.5: Data Preparation (real data loader or synthetic generation)
    # ═══════════════════════════════════════
    print_section("Step 1.5: 数据准备")
    data_path = ws_dir / "problem_data.m"

    if use_real_data and parsed["loader_code"]:
        # Use real data: copy loader as problem_data.m + add context
        enhanced = parsed["loader_code"]
        if parsed.get("summary_text"):
            enhanced = f"% Real data from workspace/data/\n% {parsed['summary_text'].replace(chr(10), chr(10)+'% ')}\n\n{enhanced}"
        data_path.write_text(enhanced, encoding="utf-8")
        workspace["data_parsed"] = parsed
        workspace["data_path"] = data_path
        print(f"  [OK] 真实数据就绪: {len(parsed['variables'])} 个变量已注册")
    else:
        # Fallback: DeepSeek synthetic generation
        from ai_utils import call_deepseek_sync
        choice = input("  未提供真实数据。生成模拟数据？(y=生成 / n=跳过): ").strip().lower()
        if choice in ("y", "yes", ""):
            data_prompt = f"""For the following CUMCM problem, generate a MATLAB script that creates realistic synthetic test data. The script should be a standalone .m file that only defines variables — no solving, no optimization.

PROBLEM:
{problem_text[:3000]}

Requirements:
1. Use rng(42) for reproducibility
2. Create ALL data arrays needed by the problem (coordinates, demands, costs, distances, etc.)
3. Use descriptive variable names matching the problem context
4. Include comments explaining each variable
5. Output ONLY the MATLAB data script — no solver code, no functions
6. The script must run without any external file dependencies

Start directly with: rng(42); % Synthetic problem data"""
            data_code = call_deepseek_sync(data_prompt, max_tokens=2000, system_prompt=(
                "You create synthetic MATLAB test data. Output ONLY variable definitions. "
                "No solver, no optimization, no functions. Just rng(42) followed by data arrays."
            ))
            if data_code:
                data_code = re.sub(r'```matlab\s*|```\s*$', '', data_code).strip()
                data_path.write_text(data_code, encoding="utf-8")
                print(f"  [OK] 模拟数据已生成: problem_data.m ({len(data_code)} chars)")
                workspace["data_path"] = data_path
            else:
                print(f"  [WARN] 数据生成失败")
        else:
            print(f"  已跳过数据生成。Agent3 将自包含数据。")


    # ── Extract Sub-Problems ──
    print_section("Step 1.6: 子问题拆解")
    import re
    from problem_state import ProblemState

    sub_matches = re.findall(r'(问题\s*[一二三四五六七八九十0-9]+)', problem_text)
    sub_ids = list(dict.fromkeys(m.strip() for m in sub_matches))
    if not sub_ids:
        print("  未自动检测到明确的子问题划分。")
        count_str = input("  请输入子问题的数量 (默认 1): ").strip()
        count = int(count_str) if count_str.isdigit() else 1
        if count > 1:
            sub_ids = [f"问题{i}" for i in range(1, count + 1)]
        else:
            sub_ids = ["全局问题"]

    state_path = ws_dir / f"{year}_{label}_problem_state.json"

    def dependency_analyzer(prompt):
        from ai_utils import call_deepseek_sync
        return call_deepseek_sync(
            prompt, max_tokens=1200,
            system_prompt=(
                "You identify actual data/model dependencies among mathematical-modeling "
                "subproblems. Do not force a sequential chain. Output JSON only."
            ),
        )

    problem_state = ProblemState.create(
        f"{year}-{label}", problem_text, labels=sub_ids,
        analyzer=dependency_analyzer, path=state_path,
    )
    problem_state.register_data_contract(workspace.get("data_parsed"))
    from codex_checkpoints import CodexCheckpointSession
    codex_session = CodexCheckpointSession(
        problem_state, problem_text, runs_root=RUNS_DIR,
    )
    workspace["codex_session"] = codex_session
    pre_response = codex_session.pre_modeling_checkpoint()
    if pre_response is not None:
        if pre_response.success:
            print(f"  [Codex shadow] 建模前检查建议已保存: run={codex_session.run_id}")
        else:
            print(f"  [Codex checkpoint] 建模前检查失败: {pre_response.error.category}")
    graph = problem_state.data["dependency_graph"]
    graph_nodes = graph["nodes"]
    print(f"  检测到 {len(graph_nodes)} 个子问题: " + ", ".join(
        f"{node['id']}({node['title']})" for node in graph_nodes
    ))
    for node in graph_nodes:
        dependencies = ", ".join(node["depends_on"]) or "无"
        print(f"  {node['id']}: role={node['role']}, depends_on={dependencies}")
    print("  可并行层: " + " -> ".join(
        "[" + ", ".join(layer) + "]" for layer in graph["execution_layers"]
    ))
    workspace["problem_state_path"] = state_path
    workspace["sub_problems_data"] = []

    for sub_idx, node_spec in enumerate(graph_nodes):
        sub_id = node_spec["id"]
        sub_name = node_spec["title"]
        state_contract = problem_state.context_for(sub_id)
        # Legacy argument remains empty: the authoritative state travels through
        # state_contract, not an unvalidated prose accumulation.
        previous_context = ""
        print(f"\n" + "="*50)
        print(f" 正在解决: {sub_name} ({sub_idx+1}/{len(graph_nodes)})")
        print("="*50)

        sub_data = {
            "subproblem_id": sub_id,
            "sub_name": sub_name,
            "depends_on": list(node_spec["depends_on"]),
            "role": node_spec["role"],
            "state_contract": state_contract,
            "rag_results": None,
            "model_proposal": None,
            "matlab_path": None,
            "upstream_loader": None,
            "matlab_result": None,
            "execution_contract": None,
            "results_summary": None,
            "visual_assets": None,
            "model_history": []
        }

        # Step 2: RAG Knowledge Retrieval (per sub-problem)
        print_section(f"Step 2: RAG 知识检索 (Agent2) - {sub_name}")
        if not confirm_action(f"是否为 {sub_name} 检索历年同题论文方法？"):
            print("  已跳过。")
        else:
            from agent2 import search_progressive_evidence
            topic_keywords = input(f"\n  请输入 {sub_name} 的检索关键词 (空格分隔): ").strip()
            while topic_keywords:
                inherited_evidence = [
                    evidence
                    for upstream in state_contract.get("upstream_state", [])
                    for evidence in upstream.get("evidence", [])
                ]
                retrieval = search_progressive_evidence(
                    topic_keywords, role=node_spec["role"],
                    inherited_evidence=inherited_evidence,
                    n_methods=8, n_per_lane=2, trace=trace,
                )
                chunks = retrieval["chunks"]
                creative_evidence = retrieval["creative_evidence"]
                sub_data["rag_results"] = {
                    "chunks": chunks,
                    "creative_evidence": creative_evidence,
                    "inherited_evidence": retrieval["inherited_evidence"],
                    "retrieval_policy": retrieval["retrieval_policy"],
                    "synthesis": f"检索关键词: {topic_keywords}",
                    "keywords": topic_keywords
                }
                problem_state.register_evidence(sub_id, chunks)
                for lane, rows in creative_evidence.items():
                    problem_state.register_evidence(sub_id, rows, role=lane)
                creative_count = sum(len(rows) for rows in creative_evidence.values())
                print(f"  命中 {len(chunks)} 个相关片段 + {creative_count} 条创意证据")
                action = review_checkpoint("RAG 检索结果",
                    f"命中: {len(chunks)} 片段\nTop-1: {chunks[0].get('filename','?') if chunks else 'None'}",
                    ws_dir)
                if action == 'c': break
                elif action == 'r': topic_keywords = input("\n  请输入新检索关键词: ").strip()
                else: break

        while True:
            # Step 3: Model Proposal
            print_section(f"Step 3: 模型方案生成 (Agent3) - {sub_name}")
            if not confirm_action(f"是否生成 {sub_name} 的模型方案？"):
                print("  已跳过。")
            else:
                from agent2 import format_creative_evidence
                from agent3 import propose_model
                rag_context = build_rag_context(sub_data["rag_results"].get("chunks", [])) if sub_data.get("rag_results") else ""
                if sub_data.get("rag_results"):
                    creative_context = format_creative_evidence(
                        sub_data["rag_results"].get("creative_evidence", {})
                    )
                    if creative_context:
                        rag_context += "\n\n" + creative_context

                print("  [Agent3] 正在分析问题并生成模型方案...")
                proposal = propose_model(
                    problem_text, rag_context, sub_data["model_history"], previous_context,
                    sub_problem_focus=sub_name, state_contract=state_contract,
                )

                if "error" in proposal:
                    print(f"  [ERROR] {proposal['error']}")
                    if proposal.get("raw_response"):
                        diagnostic = ws_dir / f"{year}_{label}_{sub_id}_reasoner_error.txt"
                        diagnostic.write_text(str(proposal["raw_response"]), "utf-8")
                        print(
                            f"  [Diagnostic] 原始响应长度={proposal.get('raw_response_length', '?')}，"
                            f"摘要已保存: {diagnostic.name}"
                        )
                else:
                    proposal = problem_state.register_blueprint(sub_id, proposal)
                    sub_data["model_proposal"] = proposal
                    sub_data["state_contract"] = problem_state.context_for(sub_id)
                    print("\n  === 推荐模型方案 ===")
                    print(f"  领域: {proposal.get('domain', '?')}")
                    print(f"  推荐: {proposal.get('recommended', '')[:200]}")

                    action = review_checkpoint("模型方案", f"领域: {proposal.get('domain','?')}", ws_dir)
                    if action == 'r':
                        proposal = propose_model(
                            problem_text, rag_context, sub_data["model_history"], previous_context,
                            sub_problem_focus=sub_name, state_contract=state_contract,
                        )
                        proposal = problem_state.register_blueprint(sub_id, proposal)
                        sub_data["model_proposal"] = proposal

            # Step 4: MATLAB Code Generation
            print_section(f"Step 4: MATLAB 代码生成 (Agent3) - {sub_name}")
            if not sub_data.get("model_proposal"):
                print("  无模型方案，跳过代码生成。")
            elif confirm_action("是否生成 MATLAB 代码？"):
                from agent3 import generate_and_fix_matlab
                problem_label = f"{year} Problem {label} - {sub_name}"

                if workspace.get("data_parsed"):
                    parsed = workspace["data_parsed"]
                    var_names = [v["name"] for v in parsed.get("variables", [])[:15]]
                    data_context = f"\n\nAVAILABLE DATA ({parsed.get('summary_text','')}): Variables: {', '.join(var_names)}. Load via run('problem_data.m')."
                    if isinstance(sub_data["model_proposal"], dict):
                        sub_data["model_proposal"]["_data_context"] = data_context

                upstream_loader = problem_state.export_matlab_loader(sub_id, ws_dir)
                sub_data["upstream_loader"] = upstream_loader
                if upstream_loader and isinstance(sub_data["model_proposal"], dict):
                    sub_data["model_proposal"]["_upstream_loader"] = upstream_loader.name

                rag_context_for_matlab = build_rag_context(sub_data["rag_results"].get("chunks", [])) if sub_data.get("rag_results") else ""
                script_path = generate_and_fix_matlab(
                    sub_data["model_proposal"], problem_label,
                    problem_text=problem_text, rag_context=rag_context_for_matlab,
                    trace=trace, previous_context=previous_context, sub_problem_focus=sub_name,
                    state_contract=problem_state.context_for(sub_id))

                sub_data["matlab_path"] = script_path
                if not script_path or not script_path.exists():
                    print("  [ERROR] MATLAB 代码生成失败，未产生可执行文件。")
                    continue
                print(f"  [OK] 代码已生成: {script_path.name}")

                action = review_checkpoint("MATLAB 代码", f"文件: {script_path.name}", script_path)
                if action == 'r':
                    script_path = generate_and_fix_matlab(
                        sub_data["model_proposal"], problem_label, trace=trace,
                        previous_context=previous_context, sub_problem_focus=sub_name,
                        state_contract=problem_state.context_for(sub_id),
                    )
                    sub_data["matlab_path"] = script_path
                    if not script_path or not script_path.exists():
                        print("  [ERROR] MATLAB 代码重新生成失败。")
                        continue

            # Step 5: MATLAB Execution
            print_section(f"Step 5: MATLAB 运行与可视化 - {sub_name}")
            if sub_data.get("matlab_path") and sub_data["matlab_path"].exists() and confirm_action("是否运行 MATLAB 脚本？"):
                from agent3 import run_matlab
                execution_base = codex_session.capture_execution_state()
                result = run_matlab(sub_data["matlab_path"], trace=trace)
                sub_data["matlab_result"] = result
                execution_inputs = [
                    data_dir / row["name"] for row in parsed.get("files", [])
                ]
                execution_inputs.extend(
                    data_dir / name for name in parsed.get("csv_exports", [])
                )
                if sub_data.get("upstream_loader"):
                    execution_inputs.append(Path(sub_data["upstream_loader"]))
                if workspace.get("data_path"):
                    execution_inputs.append(Path(workspace["data_path"]))
                summary, execution_contract, contract_error = _capture_matlab_execution(
                    problem_state, codex_session, sub_id, result,
                    sub_data["matlab_path"], sub_data.get("model_proposal") or {},
                    execution_inputs, "matlab_execution_or_export_failed",
                    base_state=execution_base,
                )
                sub_data["results_summary"] = summary
                sub_data["execution_contract"] = execution_contract
                if contract_error:
                    print(f"  [ExecutionResult] 契约校验失败: {contract_error}")
                sub_data["visual_assets"] = result.get("visual_assets", [])

                if result["success"]:
                    print("  [OK] MATLAB 运行成功!")
                else:
                    failure_detail = result.get("error") or result.get("output") or "无错误输出"
                    print(f"  [ERROR] MATLAB 运行失败!\n{failure_detail[:600]}")

                action = review_checkpoint("MATLAB 运行结果", f"状态: {'成功' if result['success'] else '失败'}", sub_data["matlab_path"])
                if action == 'r':
                    execution_base = codex_session.capture_execution_state()
                    result = run_matlab(sub_data["matlab_path"], trace=trace)
                    sub_data["matlab_result"] = result
                    execution_inputs = [
                        data_dir / row["name"] for row in parsed.get("files", [])
                    ]
                    execution_inputs.extend(
                        data_dir / name for name in parsed.get("csv_exports", [])
                    )
                    if sub_data.get("upstream_loader"):
                        execution_inputs.append(Path(sub_data["upstream_loader"]))
                    if workspace.get("data_path"):
                        execution_inputs.append(Path(workspace["data_path"]))
                    summary, execution_contract, contract_error = _capture_matlab_execution(
                        problem_state, codex_session, sub_id, result,
                        sub_data["matlab_path"], sub_data.get("model_proposal") or {},
                        execution_inputs, "matlab_rerun_or_export_failed",
                        base_state=execution_base,
                    )
                    sub_data["results_summary"] = summary
                    sub_data["execution_contract"] = execution_contract
                    if contract_error:
                        print(f"  [ExecutionResult] 契约校验失败: {contract_error}")
                    sub_data["visual_assets"] = result.get("visual_assets", [])

            # Model Evaluation Loop Feedback
            if sub_data.get("matlab_result"):
                action = input("\n  是否对当前模型与结果满意？(y=满意继续 / n=不满意,提出修改建议并重新建模): ").strip().lower()
                if action == 'n':
                    feedback = input("  请输入您的修改建议：").strip()
                    model_name = sub_data.get("model_proposal", {}).get("model_name", "unknown") if isinstance(sub_data.get("model_proposal"), dict) else "unknown"
                    sub_data["model_history"].append({
                        "model_name": model_name,
                        "metrics": sub_data.get("results_summary", {}),
                        "feedback": feedback
                    })
                    continue
            break # Exit the while True loop for this sub-problem

        # End of while loop for sub-problem
        workspace["sub_problems_data"].append(sub_data)

        # Persist the machine-readable state; later questions reconstruct context
        # only from declared ancestors instead of inheriting an arbitrary text blob.
        sub_data["state_contract"] = problem_state.context_for(sub_id)

    # ═══════════════════════════════════════
    # Step 6: Paper Writing
    # ═══════════════════════════════════════
    print_section("Step 6: 论文撰写与质量门禁 (Agent4 + Agent5)")
    if not confirm_action("是否开始撰写论文？"):
        print("  已跳过。工作台结束。")
        trace.close()
        print_summary(workspace)
        return

    from agent4 import (
        assemble_paper,
        draft_paper_iterative,
        merge_subproblem_results,
    )

    sub_problems_data = workspace.get("sub_problems_data", [])
    state_snapshot = problem_state.composite_contract()
    composite_results = merge_subproblem_results(
        sub_problems_data, problem_state=state_snapshot
    )
    model_info = json.dumps(
        [sp.get("model_proposal") for sp in sub_problems_data],
        ensure_ascii=False,
    )
    visual_assets = [
        asset
        for sp in sub_problems_data
        for asset in (sp.get("visual_assets") or [])
    ]
    rag_keywords = [
        str((sp.get("rag_results") or {}).get("keywords", "")).strip()
        for sp in sub_problems_data
    ]
    rag_topic = " ".join(k for k in rag_keywords if k)
    if not rag_topic:
        rag_topic = " ".join(problem_text.split("\n")[:3])[:200]

    paper_keywords = input("  请输入论文关键词 (逗号分隔): ").strip()
    if not paper_keywords:
        paper_keywords = "数学建模, 数值求解, 鲁棒性分析"

    draft_path = ws_dir / f"{year}_{label}_draft.md"
    workspace["draft_path"] = draft_path
    print("\n  [Agent4] 启动按子问题拆解的深度撰写流水线...")
    draft_paper_iterative(
        draft_path, year, label, problem_text,
        topic=rag_topic,
        keywords=paper_keywords,
        sub_problems_data=sub_problems_data,
        problem_state=state_snapshot,
        trace=trace,
    )

    # Assemble with the composite fact contract, never an arbitrary shared
    # results_summary.json left by a previous sub-problem.
    final_path = assemble_paper(
        draft_path, year, label, results_data=composite_results, verify=False,
    )

    if confirm_action("是否执行 Agent5 数学推导、图表衔接与学术润色？"):
        from agent5 import expand_and_polish_paper_parallel
        final_path, polish_stats = expand_and_polish_paper_parallel(
            final_path,
            model_info=model_info,
            visual_assets=visual_assets,
            trace=trace,
        )
        workspace["polish_stats"] = polish_stats

    post_checkpoint = codex_session.post_assembly_checkpoint(
        final_path.read_text("utf-8")
    )
    if post_checkpoint is not None:
        gate_report = post_checkpoint["quality_gate_report"]
        workspace["codex_quality_gate_report"] = gate_report
        print(
            f"  [Codex checkpoint] 装配后确定性门禁 passed={gate_report['passed']}, "
            f"repair_requests={len(gate_report['repair_requests'])}"
        )

    # Every LLM rewrite happens before this mandatory final verification pass.
    if composite_results:
        from FactVerifier import validate_and_fix
        final_text = final_path.read_text("utf-8")
        _, report = validate_and_fix(
            final_text, composite_results, final_path, trace=trace,
        )
        workspace["verification_report"] = report
        status = report.get("status", "unknown")
        print(
            f"  [Quality Gate] 状态={status}, "
            f"评分={report.get('score', '?')}, "
            f"剩余问题={len(report.get('violations', []))}"
        )
        if not report.get("passed", False):
            print("  [WARN] 终稿尚未通过事实门禁，请检查校验报告后再提交。")
    else:
        workspace["verification_report"] = {
            "passed": False,
            "status": "unverified",
            "note": "没有成功执行并导出的 MATLAB 结果",
        }
        print("  [WARN] 无可用事实契约，论文仅作为未验证草稿。")

    # The final deterministic gate is independent of the optional Codex
    # control plane and runs after every LLM/FactVerifier rewrite.
    final_gate_report = codex_session.evaluate_quality_gates(
        final_path.read_text("utf-8"), gate_id="deterministic_final",
    )
    workspace["deterministic_quality_gate_report"] = final_gate_report
    if not final_gate_report["passed"]:
        print(
            "  [WARN] 确定性门禁未通过: "
            f"{len(final_gate_report['repair_requests'])} 个修复请求。"
        )

    workspace["submission_ready"] = bool(
        workspace["verification_report"].get("passed", False)
        and final_gate_report["passed"]
    )

    workspace["final_path"] = final_path
    artifact_label = "已验证论文" if workspace["submission_ready"] else "未验证草稿"
    print(f"\n  [{'OK' if workspace['submission_ready'] else 'DRAFT'}] {artifact_label}: {final_path}")
    print(f"  字数: {len(final_path.read_text('utf-8'))} 字符")

    trace.close()
    print_section("工作台完成")
    print_summary(workspace)


def print_summary(workspace: dict):
    """Print a concise summary of generated, verified artifacts."""
    print(f"\n  竞赛: {workspace['year']} 年 {workspace['label']} 题")
    sub_problems = workspace.get("sub_problems_data", [])
    print(f"  子问题: {len(sub_problems)} 个")
    successful_runs = sum(
        1 for sp in sub_problems
        if (sp.get("matlab_result") or {}).get("success")
    )
    print(f"  MATLAB 成功运行: {successful_runs}/{len(sub_problems)}")
    total_figures = sum(len(sp.get("visual_assets") or []) for sp in sub_problems)
    print(f"  可视化图表: {total_figures} 张")
    if workspace.get("final_path"):
        print(f"  论文终稿: {workspace['final_path'].name}")
    report = workspace.get("verification_report") or {}
    if report:
        print(
            f"  事实门禁: {report.get('status', 'unknown')} "
            f"(passed={report.get('passed', False)}, score={report.get('score', '?')})"
        )
    deterministic = workspace.get("deterministic_quality_gate_report") or {}
    if deterministic:
        print(
            "  确定性门禁: "
            f"passed={deterministic.get('passed', False)}, "
            f"repairs={len(deterministic.get('repair_requests', []))}"
        )
    print(f"  提交状态: {'READY' if workspace.get('submission_ready') else 'NOT READY'}")
    print("\n  workspace/ 目录包含本次生成文件。\n")


if __name__ == "__main__":
    start_workbench()
