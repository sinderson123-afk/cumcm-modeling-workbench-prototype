"""Deterministic quality gates; Codex decisions never approve themselves."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

from codex_contracts import CONTRACT_SCHEMA_VERSION, RepairRequest
from problem_state import ProblemState, SCHEMA_VERSION


def _repair(gate_id: str, failure_type: str, affected: list[str],
            expected: Any, actual: Any, evidence: list, repairs: list[str],
            retry_budget: int = 2) -> dict:
    return RepairRequest(
        schema_version=CONTRACT_SCHEMA_VERSION, gate_id=gate_id,
        failure_type=failure_type, affected_state_ids=affected,
        expected=expected, actual=actual, evidence=evidence,
        allowed_repairs=repairs, retry_budget=retry_budget,
    ).to_dict()


def _dag_errors(graph: dict) -> list[dict]:
    nodes = graph.get("nodes", []) if isinstance(graph, dict) else []
    ids = [str(node.get("id")) for node in nodes if isinstance(node, dict)]
    errors = []
    if len(ids) != len(set(ids)):
        errors.append({"type": "DUPLICATE_DAG_NODE", "ids": ids})
    dependencies = {str(node.get("id")): list(node.get("depends_on") or []) for node in nodes if isinstance(node, dict)}
    for qid, deps in dependencies.items():
        for dep in deps:
            if dep not in dependencies:
                errors.append({"type": "UNKNOWN_DAG_DEPENDENCY", "node": qid, "dependency": dep})
    visiting, visited = set(), set()

    def visit(qid):
        if qid in visiting:
            errors.append({"type": "DAG_CYCLE", "node": qid})
            return
        if qid in visited:
            return
        visiting.add(qid)
        for dep in dependencies.get(qid, []):
            if dep in dependencies:
                visit(dep)
        visiting.remove(qid)
        visited.add(qid)

    for qid in dependencies:
        visit(qid)
    return errors


def _symbol_errors(state: dict) -> list[dict]:
    errors = []
    global_contract = state.get("global_contract") or {}
    for registry_name in ("symbols", "parameters"):
        for symbol, record in (global_contract.get(registry_name) or {}).items():
            if not isinstance(record, dict):
                errors.append({"type": "INVALID_SYMBOL_RECORD", "symbol": symbol})
                continue
            if record.get("symbol") and record["symbol"] != symbol:
                errors.append({"type": "SYMBOL_ID_MISMATCH", "symbol": symbol, "record": record})
    units = {}
    for node in (state.get("subproblems") or {}).values():
        for group in ("variables", "parameters", "outputs"):
            for item in (node.get("contract") or {}).get(group, []):
                if not isinstance(item, dict):
                    continue
                symbol = item.get("symbol") or item.get("metric_id")
                unit = item.get("unit")
                if symbol and unit and symbol in units and units[symbol] != unit:
                    errors.append({"type": "GLOBAL_UNIT_MISMATCH", "symbol": symbol, "units": [units[symbol], unit]})
                elif symbol and unit:
                    units[symbol] = unit
    return errors


def _formula_code_errors(state: dict) -> list[dict]:
    errors = []
    for artifact in state.get("artifact_manifest", []):
        if not isinstance(artifact, dict):
            continue
        formula = set(artifact.get("formula_symbols") or [])
        code = set(artifact.get("code_variables") or [])
        if formula and code:
            missing = sorted(formula - code)
            if missing:
                errors.append({"type": "FORMULA_CODE_VARIABLE_MISMATCH", "path": artifact.get("path"), "missing": missing})
    return errors


def _evidence_errors(state: dict) -> list[dict]:
    registry = state.get("evidence_registry") or {}
    errors = []
    for qid, node in (state.get("subproblems") or {}).items():
        for evidence in (node.get("contract") or {}).get("evidence", []):
            source_id = evidence.get("source_id") if isinstance(evidence, dict) else None
            if not source_id or source_id not in registry:
                errors.append({"type": "UNREGISTERED_EVIDENCE", "subproblem": qid, "source_id": source_id})
    return errors


def _execution_errors(state: dict) -> list[dict]:
    history = {row.get("execution_id"): row for row in state.get("execution_history", []) if isinstance(row, dict)}
    errors = []
    for execution_id, row in history.items():
        if row.get("status") == "succeeded":
            reproducibility = row.get("reproducibility") or {}
            mode = reproducibility.get("mode")
            seed_ok = mode == "deterministic_no_rng" or (
                mode == "seeded" and row.get("random_seed") is not None
            )
            provenance_ok = (
                isinstance(row.get("state_revision"), int)
                and not isinstance(row.get("state_revision"), bool)
                and bool(row.get("state_hash"))
                and bool(row.get("parameter_hash"))
                and bool(row.get("data_hashes"))
            )
            if not seed_ok or not provenance_ok:
                errors.append({"type": "NON_REPRODUCIBLE_EXECUTION", "execution_id": execution_id})
    for qid, node in (state.get("subproblems") or {}).items():
        for output in (node.get("contract") or {}).get("outputs", []):
            execution_id = output.get("source_execution_id") if isinstance(output, dict) else None
            execution = history.get(execution_id)
            if not execution or execution.get("status") != "succeeded":
                errors.append({"type": "UNVERIFIED_EXECUTION_CLAIM", "subproblem": qid, "execution_id": execution_id})
                continue
            if execution.get("subproblem_id") != qid:
                errors.append({
                    "type": "EXECUTION_SUBPROBLEM_MISMATCH", "subproblem": qid,
                    "execution_id": execution_id,
                    "execution_subproblem": execution.get("subproblem_id"),
                })
                continue
            produced = {
                str(item.get("name")): item
                for item in execution.get("values_and_units", [])
                if isinstance(item, dict) and item.get("name")
            }.get(str(output.get("name")))
            if (
                not produced
                or produced.get("value") != output.get("value")
                or str(produced.get("unit") or "") != str(output.get("unit") or "")
            ):
                errors.append({
                    "type": "EXECUTION_OUTPUT_MISMATCH", "subproblem": qid,
                    "execution_id": execution_id, "metric_id": output.get("metric_id"),
                })
    return errors


def _completion_errors(state: dict) -> list[dict]:
    errors = []
    for qid, node in (state.get("subproblems") or {}).items():
        status = node.get("status") if isinstance(node, dict) else None
        if status != "solved":
            errors.append({
                "type": "SUBPROBLEM_NOT_SOLVED", "subproblem": qid,
                "status": status or "missing",
            })
    return errors


def _paper_numeric_errors(state: dict, paper_text: str | None) -> list[dict]:
    """Validate explicit machine-readable metric claims embedded by writers."""
    if not paper_text:
        return []
    outputs = {}
    for node in (state.get("subproblems") or {}).values():
        for row in (node.get("contract") or {}).get("outputs", []):
            if isinstance(row, dict) and row.get("metric_id"):
                outputs[row["metric_id"]] = row
    errors = []
    for match in re.finditer(r"\[\[metric:([^=\]]+)=([^\]]+)\]\]", paper_text):
        metric_id, claimed = match.group(1).strip(), match.group(2).strip()
        output = outputs.get(metric_id)
        expected = "" if not output else f"{output.get('value')} {output.get('unit', '')}".strip()
        if not output or claimed != expected:
            errors.append({"type": "PAPER_NUMERIC_MISMATCH", "metric_id": metric_id, "expected": expected, "actual": claimed})
    return errors


def run_quality_gates(problem_state: ProblemState | dict,
                      paper_text: str | None = None) -> dict:
    state_obj = problem_state if isinstance(problem_state, ProblemState) else ProblemState(deepcopy(problem_state))
    state = state_obj.data
    execution_errors = _execution_errors(state)
    checks = {
        "schema": [] if state.get("schema_version") == SCHEMA_VERSION else [{"type": "STATE_SCHEMA_MISMATCH"}],
        "dependency_dag": _dag_errors(state.get("dependency_graph") or {}),
        "subproblem_completion": _completion_errors(state),
        "symbols_and_units": _symbol_errors(state),
        "numeric_lineage": state_obj.validate_lineage(),
        "formula_code_parameters": _formula_code_errors(state),
        "paper_numeric_consistency": _paper_numeric_errors(state, paper_text),
        "citation_evidence": _evidence_errors(state),
        "reproducibility": [row for row in execution_errors if row["type"] == "NON_REPRODUCIBLE_EXECUTION"],
        "execution_claims": [
            row for row in execution_errors
            if row["type"] in {
                "UNVERIFIED_EXECUTION_CLAIM", "EXECUTION_OUTPUT_MISMATCH",
                "EXECUTION_SUBPROBLEM_MISMATCH",
            }
        ],
    }
    requests = []
    for gate_id, failures in checks.items():
        if not failures:
            continue
        affected = sorted({
            str(item.get("subproblem") or item.get("node") or item.get("execution_id") or item.get("symbol") or "state")
            for item in failures
        })
        requests.append(_repair(
            gate_id, failures[0].get("type", "QUALITY_GATE_FAILURE"), affected,
            "no deterministic violations", failures, failures,
            ["repair only affected state records", "rerun the producing execution", "request human review"],
        ))
    return {
        "schema_version": "quality-gate-report-v1",
        "passed": not requests,
        "state_revision": state_obj.revision,
        "gates": {key: {"passed": not value, "failures": value} for key, value in checks.items()},
        "repair_requests": requests,
    }


def evaluate_paper_macro_benchmarks(paper_text: str, problem_label: str = "A") -> dict:
    """
    根据离线经验量化阈值（参考统计语料不随本仓库分发），
    对生成论文的宏观解剖学指标（篇幅、图表、公式、表格）进行校验并输出改进建议。
    """
    if not paper_text:
        return {"passed": False, "metrics": {}, "advisories": ["论文正文为空"]}

    chars = len(paper_text)
    display_math = len(re.findall(r'\$\$[\s\S]*?\$\$', paper_text))
    text_no_display = re.sub(r'\$\$[\s\S]*?\$\$', '', paper_text)
    inline_math = len(re.findall(r'(?<!\$)\$(?!\$)[\s\S]*?(?<!\$)\$(?!\$)', text_no_display))
    fig_tags = len(re.findall(r'!\[.*?\]\(.*?\)', paper_text))
    fig_captions = len(re.findall(r'(?m)^\s*(?:\*\*)?(?:图\s*\d+|Figure\s*\d+)', paper_text))
    distinct_figs = len(set(re.findall(r'(?:图|Figure)\s*(\d+)', paper_text, re.IGNORECASE)))
    figures = max(fig_tags, fig_captions, distinct_figs)
    table_rows = len(re.findall(r'(?m)^\|.*?\|$', paper_text))

    advisories = []
    # 1. 篇幅基准 (国赛中位数 29,013 字符，四分位区间 15,116 ~ 44,708)
    if chars < 15000:
        advisories.append(f"篇幅偏薄 (当前 {chars} 字符，国奖中位 29,000 字符，建议丰富推导至 ≥ 18,000 字符)")
    elif chars > 45000:
        advisories.append(f"篇幅偏长 (当前 {chars} 字符，建议精炼核心论证至 ≤ 42,000 字符)")

    # 2. 独立公式块 (国奖中位数 30 块)
    if display_math < 15:
        advisories.append(f"数学公式块不足 (当前 {display_math} 块，国奖中位 30 块，建议增强公式化表达)")

    # 3. 图表丰富度 (国奖中位数 6~10 张图)
    if figures < 4:
        advisories.append(f"可视化图表不足 (当前仅识别到 {figures} 张图，国奖黄金配比为 6~10 张图)")

    # 4. 表格行数 (国奖中位数 79 行)
    if table_rows < 25:
        advisories.append(f"表格支撑偏少 (当前 {table_rows} 行，建议增设符号定义表与方案对比表)")

    return {
        "passed": len(advisories) == 0,
        "metrics": {
            "chars": chars,
            "display_math": display_math,
            "inline_math": inline_math,
            "figures": figures,
            "table_rows": table_rows
        },
        "advisories": advisories
    }
