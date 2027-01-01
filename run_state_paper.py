"""Resume Agent4 paper generation from a solved ProblemState v2 file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agent4 import assemble_paper, draft_paper_iterative, merge_subproblem_results
from problem_state import ProblemState


def _results_from_contract(node: dict) -> dict:
    outputs = list(node.get("contract", {}).get("outputs", []))
    manifest = [
        {
            "name": row.get("name", "metric"),
            "value": row.get("value"),
            "unit": row.get("unit", ""),
            "display": row.get("display"),
            "role": row.get("role", "derived_kpi"),
        }
        for row in outputs
        if isinstance(row, dict)
    ]
    proposal = node.get("model_proposal") or {}
    algorithm = proposal.get("model_name") or proposal.get("recommended") or "unknown"
    return {
        "algorithms_used": [algorithm],
        "key_metrics": {row["name"]: row.get("value") for row in manifest},
        "metrics_manifest": manifest,
        "state_outputs": outputs,
        "lineage_inputs": list(node.get("contract", {}).get("upstream_inputs", [])),
    }


def _visual_assets(workspace: Path, node: dict, claimed: set[str]) -> list[dict]:
    proposal = node.get("model_proposal") or {}
    assets = []
    for spec in proposal.get("visualizations", []) or []:
        if not isinstance(spec, dict):
            continue
        index = spec.get("index")
        chart_type = spec.get("chart_type", "plot")
        candidates = sorted(workspace.glob(f"figure{index}_*.png"))
        preferred = workspace / f"figure{index}_{chart_type}.png"
        if preferred.exists():
            candidates.insert(0, preferred)
        path = next((item for item in candidates if item.name not in claimed), None)
        if path is None:
            continue
        claimed.add(path.name)
        assets.append({
            "filename": path.name,
            "title_cn": spec.get("title_cn", f"图{index}"),
            "description": spec.get("description", ""),
            "chart_type": chart_type,
            "paper_section": spec.get("paper_section", "结果分析"),
        })
    return assets


def build_subproblem_data(state: ProblemState, workspace: Path,
                          year: int, label: str) -> list[dict]:
    rows = []
    claimed: set[str] = set()
    for spec in state.data["dependency_graph"]["nodes"]:
        qid = spec["id"]
        node = state.node(qid)
        script_candidates = [
            workspace / f"m_{year}_Problem_{label}_{qid}_model.m",
            workspace / f"m_{year}_Problem_{label}_{qid.removeprefix('Q')}_model.m",
        ]
        script = next((path for path in script_candidates if path.exists()), None)
        rows.append({
            "subproblem_id": qid,
            "sub_name": str(node.get("title", qid)).lstrip("# ").strip(),
            "depends_on": node.get("depends_on", []),
            "role": node.get("role", "extension"),
            "model_proposal": node.get("model_proposal"),
            "matlab_path": script,
            "results_summary": _results_from_contract(node),
            "visual_assets": _visual_assets(workspace, node, claimed),
            "model_history": [],
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--problem", type=Path, required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()

    state = ProblemState.load(args.state)
    problem_text = args.problem.read_text("utf-8")
    workspace = args.state.parent
    incomplete = [qid for qid, node in state.data["subproblems"].items()
                  if node.get("status") != "solved"]
    if incomplete:
        raise RuntimeError(f"cannot publish paper; unsolved subproblems: {incomplete}")

    subproblems = build_subproblem_data(
        state, workspace, args.year, args.label
    )
    composite = merge_subproblem_results(subproblems, problem_state=state.data)
    draft = draft_paper_iterative(
        workspace / f"{args.year}_{args.label}_draft.md",
        args.year, args.label, problem_text,
        topic="生产过程 决策 次品率 抽样检测 多工序 拆解",
        keywords="生产决策, 抽样检测, 次品率, 多阶段优化, 贝叶斯更新",
        results_data=composite,
        algorithms_used=(composite or {}).get("algorithms_used", []),
        sub_problems_data=subproblems,
        problem_state=state.data,
    )
    final_path = assemble_paper(draft, args.year, args.label,
                                results_data=composite, verify=True)
    print(json.dumps({
        "paper": str(final_path.resolve()),
        "characters": len(final_path.read_text("utf-8")),
        "subproblems": len(subproblems),
        "metrics": len((composite or {}).get("metrics_manifest", [])),
    }, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
