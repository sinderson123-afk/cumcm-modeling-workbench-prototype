"""Structured cross-subproblem state and numerical lineage contracts."""

from __future__ import annotations

import json
import math
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Callable

from codex_contracts import DecisionPacket, ExecutionResult, canonical_hash


SCHEMA_VERSION = "problem-state-v2"
_CN_NUM = {
    "一": 1, "二": 2, "三": 3, "四": 4, "五": 5,
    "六": 6, "七": 7, "八": 8, "九": 9, "十": 10,
}


def _number_from_label(label: str, fallback: int) -> int:
    raw = re.sub(r"\s+", "", label)
    match = re.search(r"(\d+)", raw)
    if match:
        return int(match.group(1))
    for key, value in _CN_NUM.items():
        if key in raw:
            return value
    return fallback


def extract_subproblem_specs(problem_text: str,
                             labels: list[str] | None = None) -> list[dict]:
    """Extract stable Q ids, titles and local problem text without assuming a chain."""
    matches = list(re.finditer(
        r"(?m)^(?:#{0,3}\s*)?问题\s*([一二三四五六七八九十]|\d+)\s*[：:、.．]?",
        problem_text,
    ))
    specs = []
    if matches:
        for index, match in enumerate(matches, 1):
            end = matches[index].start() if index < len(matches) else len(problem_text)
            number = _number_from_label(match.group(0), index)
            specs.append({
                "id": f"Q{number}",
                "title": re.sub(r"[：:、.．\s]+$", "", match.group(0)).strip(),
                "description": problem_text[match.start():end].strip(),
                "order": index,
            })
    elif labels:
        for index, label in enumerate(labels, 1):
            specs.append({
                "id": f"Q{index}", "title": str(label),
                "description": "", "order": index,
            })
    else:
        specs = [{
            "id": "Q1", "title": "全局问题",
            "description": problem_text.strip(), "order": 1,
        }]

    # Deduplicate malformed repeated headings while preserving first occurrence.
    unique = {}
    for index, spec in enumerate(specs, 1):
        qid = spec["id"]
        if qid in unique:
            qid = f"Q{index}"
            spec["id"] = qid
        unique[qid] = spec
    return list(unique.values())


def _fallback_dependency_nodes(specs: list[dict]) -> list[dict]:
    nodes = []
    prior_ids = []
    title_to_id = {spec["title"].replace(" ", ""): spec["id"] for spec in specs}
    for index, spec in enumerate(specs):
        text = spec.get("description", "")
        compact = re.sub(r"\s+", "", text)
        dependencies = []
        explicit_dependencies = []

        independent = bool(re.search(r"独立(?:地|求解|分析)|分别求解|无需(?:使用|考虑).*前", compact))
        if not independent:
            for prior in specs[:index]:
                number = prior["id"].lstrip("Q")
                aliases = {
                    prior["title"].replace(" ", ""), f"问题{number}",
                    f"第{number}问", f"Q{number}",
                }
                cn = next((key for key, value in _CN_NUM.items() if str(value) == number), "")
                if cn:
                    aliases.update({f"问题{cn}", f"第{cn}问"})
                if any(alias and alias in compact for alias in aliases):
                    dependencies.append(prior["id"])
            explicit_dependencies = list(dependencies)

            continuation = re.search(
                r"在此基础上|基于上述|根据上述|利用前述|由前问|进一步(?:建立|优化|分析|评价|推广)",
                compact,
            )
            if continuation and prior_ids and not dependencies:
                dependencies.append(prior_ids[-1])

            evaluation = re.search(r"灵敏度|稳健性|评价|推广|改进|优化方案|综合分析", compact)
            if evaluation and prior_ids and not dependencies:
                dependencies.extend(prior_ids)

        if not prior_ids or not dependencies:
            role = "foundation" if not prior_ids else "independent"
        elif re.search(r"灵敏度|稳健性|评价|推广|检验", compact):
            role = "evaluation"
        else:
            role = "extension"
        dependencies = list(dict.fromkeys(d for d in dependencies if d in prior_ids))
        nodes.append({
            "id": spec["id"], "title": spec["title"],
            "description": spec.get("description", ""),
            "depends_on": dependencies, "role": role,
            "explicit_dependencies": explicit_dependencies,
            "dependency_reason": "deterministic language cues",
        })
        prior_ids.append(spec["id"])
    return nodes


def _parse_json_object(raw: str | None) -> dict | None:
    if not raw:
        return None
    cleaned = re.sub(r"```(?:json)?\s*|```", "", str(raw), flags=re.IGNORECASE).strip()
    match = re.search(r"\{[\s\S]*\}", cleaned)
    if not match:
        return None
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return None


def infer_dependency_graph(specs: list[dict],
                           analyzer: Callable[[str], str | None] | None = None) -> dict:
    """Infer a validated DAG; an LLM may classify edges, deterministic cues are fallback."""
    fallback = _fallback_dependency_nodes(specs)
    proposed = None
    if analyzer and len(specs) > 1:
        prompt = f"""Analyze dependencies among these mathematical modeling subproblems.
Do NOT assume a linear chain. Mark independent questions as independent.
An edge Q2 depends_on Q1 means Q2 must consume a model, parameter, or computed output from Q1.
Return JSON only:
{{"nodes":[{{"id":"Q1","depends_on":[],"role":"foundation|extension|evaluation|independent","reason":"..."}}]}}

SUBPROBLEMS:
{json.dumps(specs, ensure_ascii=False, indent=2)}"""
        try:
            proposed = _parse_json_object(analyzer(prompt))
        except Exception:
            proposed = None

    by_id = {node["id"]: node for node in fallback}
    order = {spec["id"]: index for index, spec in enumerate(specs)}
    for candidate in (proposed or {}).get("nodes", []):
        qid = str(candidate.get("id", ""))
        if qid not in by_id:
            continue
        dependencies = [
            str(dep) for dep in candidate.get("depends_on", [])
            if str(dep) in order and order[str(dep)] < order[qid]
        ]
        dependencies = list(dict.fromkeys(
            by_id[qid].get("explicit_dependencies", []) + dependencies
        ))
        role = str(candidate.get("role", by_id[qid]["role"]))
        if role not in {"foundation", "extension", "evaluation", "independent"}:
            role = by_id[qid]["role"]
        if dependencies and role == "independent":
            fallback_role = by_id[qid]["role"]
            role = fallback_role if fallback_role != "independent" else "extension"
        by_id[qid].update({
            "depends_on": list(dict.fromkeys(dependencies)),
            "role": role,
            "dependency_reason": str(candidate.get("reason", "LLM dependency analysis")),
        })

    nodes = [by_id[spec["id"]] for spec in specs]
    layers = []
    completed = set()
    remaining = {node["id"]: node for node in nodes}
    while remaining:
        ready = [qid for qid, node in remaining.items()
                 if set(node["depends_on"]).issubset(completed)]
        if not ready:  # Defensive cycle break; ordered edges should make this unreachable.
            ready = [next(iter(remaining))]
            remaining[ready[0]]["depends_on"] = []
        layers.append(ready)
        completed.update(ready)
        for qid in ready:
            remaining.pop(qid, None)
    return {"nodes": nodes, "execution_layers": layers}


def _safe_symbol(raw: str) -> str:
    symbol = re.split(r"[:：=\s]", str(raw).strip(), maxsplit=1)[0]
    symbol = re.sub(r"[^A-Za-z0-9_]", "_", symbol)
    if not symbol or not re.match(r"[A-Za-z]", symbol):
        symbol = "v_" + symbol
    return symbol[:60]


def _contract_entry(raw, source_subproblem: str, prefix: str) -> dict:
    if isinstance(raw, dict):
        definition = str(raw.get("definition") or raw.get("meaning") or raw.get("symbol") or "")
        symbol = _safe_symbol(raw.get("symbol") or raw.get("name") or definition)
        unit = str(raw.get("unit") or "")
    else:
        definition = str(raw)
        symbol = _safe_symbol(definition)
        unit = ""
    return {
        "symbol": symbol,
        "definition": definition,
        "unit": unit,
        "source_subproblem": source_subproblem,
        "symbol_id": f"{prefix}-{symbol}",
    }


def _numeric_equal(left, right, tolerance: float = 1e-8) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=tolerance, abs_tol=tolerance)
    return left == right


def _summary_value_records(results_summary: dict) -> dict[str, dict]:
    """Normalize exported metrics for ExecutionResult cross-checking."""
    records = {}
    manifest = results_summary.get("metrics_manifest") or []
    if manifest:
        for item in manifest:
            if isinstance(item, dict) and item.get("name"):
                records[str(item["name"])] = {
                    "value": item.get("value"), "unit": str(item.get("unit") or ""),
                }
        return records
    for name, value in (results_summary.get("key_metrics") or {}).items():
        records[str(name)] = {"value": value, "unit": ""}
    return records


class ProblemState:
    """Mutable JSON-backed contract shared by Agents 2–4 and FactVerifier."""

    def __init__(self, data: dict, path: str | Path | None = None):
        self.data = self._migrate(data)
        self.path = Path(path) if path else None

    @staticmethod
    def _migrate(data: dict) -> dict:
        """Read v1 states without rewriting them until the next explicit update."""
        migrated = deepcopy(data)
        migrated["schema_version"] = SCHEMA_VERSION
        migrated.setdefault("state_revision", 0)
        migrated.setdefault("evidence_registry", {})
        migrated.setdefault("model_registry", {})
        migrated.setdefault("assumption_registry", {})
        migrated.setdefault("artifact_manifest", [])
        migrated.setdefault("execution_history", [])
        migrated.setdefault("unresolved_conflicts", [])
        migrated.setdefault("quality_gate_status", {})
        migrated.setdefault("contract_violations", [])
        migrated.setdefault("numerical_lineage", [])
        return migrated

    @classmethod
    def create(cls, problem_id: str, problem_text: str,
               labels: list[str] | None = None,
               analyzer: Callable[[str], str | None] | None = None,
               path: str | Path | None = None) -> "ProblemState":
        specs = extract_subproblem_specs(problem_text, labels)
        graph = infer_dependency_graph(specs, analyzer=analyzer)
        nodes = {}
        for node in graph["nodes"]:
            nodes[node["id"]] = {
                **node,
                "status": "pending",
                "contract": {
                    "variables": [], "parameters": [], "assumptions": [],
                    "upstream_inputs": [], "outputs": [],
                    "inherited_models": [], "new_components": [],
                    "evidence": [],
                },
                "model_proposal": None,
            }
        data = {
            "schema_version": SCHEMA_VERSION,
            "state_revision": 0,
            "problem_id": problem_id,
            "dependency_graph": graph,
            "global_contract": {
                "symbols": {}, "parameters": {}, "assumptions": [],
                "data_sources": [], "evaluation_metrics": [],
            },
            "subproblems": nodes,
            "numerical_lineage": [],
            "contract_violations": [],
            "evidence_registry": {},
            "model_registry": {},
            "assumption_registry": {},
            "artifact_manifest": [],
            "execution_history": [],
            "unresolved_conflicts": [],
            "quality_gate_status": {},
        }
        state = cls(data, path=path)
        state.save()
        return state

    @classmethod
    def load(cls, path: str | Path) -> "ProblemState":
        target = Path(path)
        return cls(json.loads(target.read_text("utf-8")), path=target)

    def save(self, path: str | Path | None = None) -> None:
        target = Path(path) if path else self.path
        if not target:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_suffix(target.suffix + ".tmp")
        temp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2), "utf-8")
        os.replace(temp, target)
        self.path = target

    @property
    def revision(self) -> int:
        return int(self.data.get("state_revision", 0))

    def _commit(self) -> None:
        self.data["state_revision"] = self.revision + 1
        self.save()

    def node(self, subproblem_id: str) -> dict:
        return self.data["subproblems"][subproblem_id]

    def ancestors(self, subproblem_id: str) -> list[str]:
        seen = set()

        def visit(qid):
            for dep in self.node(qid).get("depends_on", []):
                if dep not in seen:
                    visit(dep)
                    seen.add(dep)

        visit(subproblem_id)
        order = {
            node["id"]: index
            for index, node in enumerate(self.data["dependency_graph"]["nodes"])
        }
        return sorted(seen, key=lambda qid: order[qid])

    def context_for(self, subproblem_id: str) -> dict:
        node = self.node(subproblem_id)
        upstream = []
        for ancestor_id in self.ancestors(subproblem_id):
            ancestor = self.node(ancestor_id)
            upstream.append({
                "subproblem_id": ancestor_id,
                "title": ancestor["title"],
                "model_name": (ancestor.get("model_proposal") or {}).get("model_name"),
                "variables": ancestor["contract"].get("variables", []),
                "parameters": ancestor["contract"].get("parameters", []),
                "assumptions": ancestor["contract"].get("assumptions", []),
                "outputs": ancestor["contract"].get("outputs", []),
                "evidence": ancestor["contract"].get("evidence", []),
            })
        return {
            "schema_version": SCHEMA_VERSION,
            "current_subproblem": {
                "id": subproblem_id, "title": node["title"],
                "description": node.get("description", ""),
                "role": node.get("role"), "depends_on": node.get("depends_on", []),
            },
            "global_contract": deepcopy(self.data["global_contract"]),
            "upstream_state": upstream,
            "hard_rules": [
                "Do not redefine inherited symbols with a different meaning or unit.",
                "Every declared dependency must bind at least one upstream output when outputs exist.",
                "Separate inherited components from new variables, constraints, and assumptions.",
                "Never substitute a paper value for a computed upstream value.",
            ],
        }

    def register_evidence(self, subproblem_id: str, chunks: list[dict],
                          role: str = "method_reference") -> None:
        contract = self.node(subproblem_id)["contract"]
        refs = contract.setdefault("evidence", [])
        seen = {str(item.get("source_path") or item.get("filename")) for item in refs}
        for chunk in chunks:
            source = str(chunk.get("source_path") or chunk.get("filename", ""))
            if not source or source in seen:
                continue
            source_id = str(chunk.get("source_id") or (
                "ev-" + canonical_hash({
                    "source": source.replace("\\", "/").lower(),
                    "year": chunk.get("year"),
                    "heading": chunk.get("heading_path", ""),
                    "chunk_index": chunk.get("chunk_index"),
                })[:16]
            ))
            evidence = {
                "source_id": source_id,
                "source_path": source,
                "competition": chunk.get("competition", "CUMCM"),
                "year": chunk.get("year"),
                "heading_path": chunk.get("heading_path", ""),
                "role": chunk.get("_evidence_role", role),
                "transfer_rule": chunk.get("_transfer_rule", ""),
                "transferable_idea": chunk.get("transferable_idea", ""),
                "non_transferable_values": deepcopy(
                    chunk.get("non_transferable_values")
                    or chunk.get("_non_transferable_aspects", [])
                ),
            }
            refs.append(evidence)
            self.data["evidence_registry"][source_id] = deepcopy(evidence)
            seen.add(source)
        self._commit()

    def register_data_contract(self, parsed_data: dict | None) -> None:
        """Publish one authoritative data schema to every downstream subproblem."""
        if not isinstance(parsed_data, dict):
            return
        global_contract = self.data["global_contract"]
        global_contract["data_sources"] = deepcopy(parsed_data.get("files", []))
        global_contract["data_variables"] = deepcopy(parsed_data.get("variables", []))
        global_contract["data_summary"] = str(parsed_data.get("summary_text", ""))
        self._commit()

    def register_blueprint(self, subproblem_id: str, proposal: dict) -> dict:
        node = self.node(subproblem_id)
        contract = node["contract"]
        if node.get("status") == "solved":
            contract["outputs"] = []
            self.data["numerical_lineage"] = [
                edge for edge in self.data["numerical_lineage"]
                if edge.get("from_subproblem") != subproblem_id
            ]
        inheritance = deepcopy(proposal.get("inheritance") or {})
        inheritance.setdefault("depends_on", list(node.get("depends_on", [])))
        inheritance.setdefault("inherited_variables", [])
        inheritance.setdefault("inherited_parameters", [])
        inheritance.setdefault("inherited_assumptions", [])
        inheritance.setdefault("upstream_inputs", [])
        inheritance.setdefault("new_variables", [])
        inheritance.setdefault("new_constraints", [])
        inheritance.setdefault("upgrade_reason", "")
        proposal["inheritance"] = inheritance

        # A declared dependency with computed outputs must have at least one
        # explicit numerical binding.  Keep reasoner-selected bindings and add
        # a deterministic objective/result fallback only for omitted sources.
        upstream_inputs = inheritance["upstream_inputs"]
        bound_sources = {
            item.get("source_subproblem")
            for item in upstream_inputs if isinstance(item, dict)
        }
        for dependency in node.get("depends_on", []):
            if dependency in bound_sources:
                continue
            candidates = self.node(dependency)["contract"].get("outputs", [])
            if not candidates:
                continue
            preferred = next((
                item for item in candidates
                if item.get("role") == "objective"
                or re.search(r"(?:max|min|profit|cost|fval|best)", str(item.get("name", "")), re.I)
            ), candidates[0])
            upstream_inputs.append({
                "metric_id": preferred.get("metric_id"),
                "source_subproblem": dependency,
                "name": preferred.get("name"),
                "binding": preferred.get("name"),
                "value": preferred.get("value"),
                "unit": preferred.get("unit", ""),
            })
            bound_sources.add(dependency)

        inherited_symbols = {
            _safe_symbol(item.get("symbol") or item.get("definition") or item)
            if isinstance(item, dict) else _safe_symbol(item)
            for item in inheritance["inherited_variables"]
        }
        inherited_parameter_symbols = {
            _safe_symbol(item.get("symbol") or item.get("definition") or item)
            if isinstance(item, dict) else _safe_symbol(item)
            for item in inheritance["inherited_parameters"]
        }
        variables = []
        for raw in proposal.get("variables", []) or []:
            variable = _contract_entry(raw, subproblem_id, "sym")
            existing = self.data["global_contract"]["symbols"].get(variable["symbol"])
            if existing and variable["symbol"] in inherited_symbols:
                variable = deepcopy(existing)
                variable["inherited_by"] = subproblem_id
            variables.append(variable)
        parameters = []
        for raw in proposal.get("parameters", []) or []:
            parameter = _contract_entry(raw, subproblem_id, "param")
            existing = self.data["global_contract"]["parameters"].get(parameter["symbol"])
            if existing and parameter["symbol"] in inherited_parameter_symbols:
                parameter = deepcopy(existing)
                parameter["inherited_by"] = subproblem_id
            parameters.append(parameter)
        contract["variables"] = variables
        contract["parameters"] = parameters
        contract["assumptions"] = [str(item) for item in proposal.get("assumptions", []) or []]
        contract["upstream_inputs"] = deepcopy(inheritance["upstream_inputs"])
        contract["inherited_models"] = deepcopy(inheritance.get("inherited_models", []))
        contract["new_components"] = (
            deepcopy(inheritance["new_variables"])
            + deepcopy(inheritance["new_constraints"])
        )
        node["model_proposal"] = deepcopy(proposal)
        node["status"] = "modeled"

        model_id = str(proposal.get("model_id") or (
            "model-" + canonical_hash({
                "subproblem_id": subproblem_id,
                "name": proposal.get("model_name") or proposal.get("recommended", ""),
                "variables": proposal.get("variables", []),
                "constraints": inheritance.get("new_constraints", []),
            })[:16]
        ))
        proposal["model_id"] = model_id
        node["model_proposal"]["model_id"] = model_id
        self.data["model_registry"][model_id] = {
            "model_id": model_id, "subproblem_id": subproblem_id,
            "proposal": deepcopy(proposal),
        }

        global_contract = self.data["global_contract"]
        for variable in variables:
            symbol = variable["symbol"]
            existing = global_contract["symbols"].get(symbol)
            if existing and existing.get("definition") != variable["definition"]:
                conflict = {
                    "type": "SYMBOL_REDEFINITION", "subproblem": subproblem_id,
                    "symbol": symbol, "existing": existing,
                    "new": variable,
                }
                self.data["contract_violations"].append(conflict)
                self.data["unresolved_conflicts"].append(deepcopy(conflict))
            else:
                global_contract["symbols"][symbol] = variable
        for parameter in parameters:
            symbol = parameter["symbol"]
            existing = global_contract["parameters"].get(symbol)
            if existing and existing.get("definition") != parameter["definition"]:
                conflict = {
                    "type": "PARAMETER_REDEFINITION", "subproblem": subproblem_id,
                    "symbol": symbol, "existing": existing, "new": parameter,
                }
                self.data["contract_violations"].append(conflict)
                self.data["unresolved_conflicts"].append(deepcopy(conflict))
            else:
                global_contract["parameters"][symbol] = parameter
        for assumption in contract["assumptions"]:
            assumption_id = "assumption-" + canonical_hash(assumption)[:16]
            self.data["assumption_registry"][assumption_id] = {
                "assumption_id": assumption_id, "text": assumption,
                "source_subproblem": subproblem_id,
            }
            if assumption not in global_contract["assumptions"]:
                global_contract["assumptions"].append(assumption)
        self._commit()
        return proposal

    def rebuild_model_contracts(self) -> None:
        """Re-index model contracts after parser/schema upgrades without losing runs."""
        snapshots = {
            qid: {
                "proposal": deepcopy(node.get("model_proposal")),
                "outputs": deepcopy(node["contract"].get("outputs", [])),
                "status": node.get("status", "pending"),
                "result_status": node.get("result_status"),
            }
            for qid, node in self.data["subproblems"].items()
        }
        global_contract = self.data["global_contract"]
        global_contract["symbols"] = {}
        global_contract["parameters"] = {}
        global_contract["assumptions"] = []
        self.data["model_registry"] = {}
        self.data["assumption_registry"] = {}
        self.data["contract_violations"] = []
        self.data["unresolved_conflicts"] = []
        self.data["numerical_lineage"] = []
        for qid, snapshot in snapshots.items():
            node = self.node(qid)
            node["status"] = "pending"
            node["contract"]["outputs"] = snapshot["outputs"]
            if snapshot["proposal"]:
                self.register_blueprint(qid, snapshot["proposal"])
            node["contract"]["outputs"] = snapshot["outputs"]
            node["status"] = snapshot["status"]
            if snapshot["result_status"] is not None:
                node["result_status"] = snapshot["result_status"]
        for qid in self.data["subproblems"]:
            self._refresh_lineage(qid)
        self._commit()

    def _validate_execution_state(self, execution: ExecutionResult,
                                  require_token: bool = True,
                                  compare_current: bool = True) -> None:
        has_revision = execution.state_revision is not None
        has_hash = bool(execution.state_hash)
        if require_token and not (has_revision and has_hash):
            raise ValueError("unlocked execution cannot mutate ProblemState results")
        if has_revision != has_hash:
            raise ValueError("incomplete execution state token")
        if compare_current and has_revision and execution.state_revision != self.revision:
            raise ValueError(
                "stale execution: "
                f"state_revision={execution.state_revision}, current={self.revision}"
            )
        if compare_current and has_hash:
            current_hash = canonical_hash(self.composite_contract())
            if execution.state_hash != current_hash:
                raise ValueError("stale execution: state contract hash changed")

    def _record_execution(self, execution: ExecutionResult) -> None:
        """Record one idempotent execution attempt without committing."""
        existing = next((
            row for row in self.data["execution_history"]
            if isinstance(row, dict) and row.get("execution_id") == execution.execution_id
        ), None)
        if existing is not None and canonical_hash(existing) != canonical_hash(execution.to_dict()):
            raise ValueError(f"execution_id collision: {execution.execution_id}")
        if existing is None:
            self.data["execution_history"].append(execution.to_dict())
        for artifact in execution.artifacts:
            if not isinstance(artifact, dict):
                continue
            entry = {
                **deepcopy(artifact), "execution_id": execution.execution_id,
                "source_ids": list(artifact.get("source_ids") or []),
            }
            duplicate = any(
                row.get("execution_id") == execution.execution_id
                and row.get("path") == entry.get("path")
                for row in self.data["artifact_manifest"] if isinstance(row, dict)
            )
            if not duplicate:
                self.data["artifact_manifest"].append(entry)

    def record_execution(self, execution_result: dict | ExecutionResult,
                         allow_stale: bool = False) -> dict:
        """Persist a successful or failed execution independently of result publishing."""
        execution = (
            execution_result if isinstance(execution_result, ExecutionResult)
            else ExecutionResult.from_dict(execution_result)
        )
        self._validate_execution_state(
            execution, require_token=False, compare_current=not allow_stale,
        )
        self._record_execution(execution)
        self._commit()
        return execution.to_dict()

    def invalidate_results(self, subproblem_id: str, reason: str = "execution_failed",
                           execution_result: dict | ExecutionResult | None = None) -> None:
        """Remove previously exported outputs when the current execution is not valid."""
        node = self.node(subproblem_id)
        if execution_result is not None:
            execution = (
                execution_result if isinstance(execution_result, ExecutionResult)
                else ExecutionResult.from_dict(execution_result)
            )
            self._validate_execution_state(execution, require_token=True)
            if execution.subproblem_id != subproblem_id:
                raise ValueError(
                    f"execution subproblem mismatch: {execution.subproblem_id} != {subproblem_id}"
                )
            self._record_execution(execution)
        node["contract"]["outputs"] = []
        node["status"] = "failed"
        node["result_status"] = reason
        self.data["numerical_lineage"] = [
            edge for edge in self.data["numerical_lineage"]
            if edge.get("from_subproblem") != subproblem_id
            and edge.get("to_subproblem") != subproblem_id
        ]
        self._commit()

    def register_results(self, subproblem_id: str,
                         results_summary: dict | None,
                         execution_result: dict | ExecutionResult | None = None) -> dict | None:
        if not isinstance(results_summary, dict):
            return results_summary
        node = self.node(subproblem_id)
        execution = None
        if execution_result is not None:
            execution = (
                execution_result if isinstance(execution_result, ExecutionResult)
                else ExecutionResult.from_dict(execution_result)
            )
            if execution.status != "succeeded":
                raise ValueError("failed execution cannot publish ProblemState results")
            self._validate_execution_state(execution, require_token=True)
            if execution.subproblem_id != subproblem_id:
                raise ValueError(
                    f"execution subproblem mismatch: {execution.subproblem_id} != {subproblem_id}"
                )
            summary_records = _summary_value_records(results_summary)
            execution_records = {
                str(item.get("name")): {
                    "value": item.get("value"), "unit": str(item.get("unit") or ""),
                }
                for item in execution.values_and_units
                if isinstance(item, dict) and item.get("name")
            }
            if set(summary_records) != set(execution_records):
                raise ValueError(
                    "ExecutionResult values do not match results_summary metric names"
                )
            for name, expected in summary_records.items():
                actual = execution_records[name]
                if not _numeric_equal(expected["value"], actual["value"]):
                    raise ValueError(
                        f"ExecutionResult value mismatch for {name}: "
                        f"{actual['value']} != {expected['value']}"
                    )
                if expected["unit"] != actual["unit"]:
                    raise ValueError(
                        f"ExecutionResult unit mismatch for {name}: "
                        f"{actual['unit']} != {expected['unit']}"
                    )
            self._record_execution(execution)
        execution_id = execution.execution_id if execution else (
            f"legacy-exec-{self.data.get('problem_id', 'problem')}-{subproblem_id}-{self.revision + 1}"
        )
        outputs = []
        manifest = results_summary.get("metrics_manifest") or []
        if manifest:
            for metric in manifest:
                if not isinstance(metric, dict):
                    continue
                outputs.append({
                    "metric_id": f"{subproblem_id}.{metric.get('name', 'metric')}",
                    "name": metric.get("name", "metric"),
                    "value": metric.get("value"), "unit": metric.get("unit", ""),
                    "display": metric.get("display"), "role": metric.get("role", "derived_kpi"),
                    "source_subproblem": subproblem_id,
                    "source_execution_id": execution_id,
                    "available_to": [
                        qid for qid in self.data["subproblems"]
                        if subproblem_id in self.ancestors(qid)
                    ],
                })
        else:
            for name, value in (results_summary.get("key_metrics") or {}).items():
                outputs.append({
                    "metric_id": f"{subproblem_id}.{name}", "name": name,
                    "value": value, "unit": "", "display": None,
                    "role": "derived_kpi", "source_subproblem": subproblem_id,
                    "source_execution_id": execution_id,
                    "available_to": [
                        qid for qid in self.data["subproblems"]
                        if subproblem_id in self.ancestors(qid)
                    ],
                })
        node["contract"]["outputs"] = outputs
        node["status"] = "solved"

        enriched = deepcopy(results_summary)
        enriched["subproblem_id"] = subproblem_id
        enriched["depends_on"] = list(node.get("depends_on", []))
        enriched["lineage_inputs"] = deepcopy(node["contract"].get("upstream_inputs", []))
        enriched["state_outputs"] = deepcopy(outputs)
        enriched["execution_id"] = execution_id
        self._refresh_lineage(subproblem_id)
        self._commit()
        return enriched

    def apply_decision(self, decision: dict | DecisionPacket) -> dict:
        """Validate the optimistic-lock revision before accepting a Codex decision."""
        packet = decision if isinstance(decision, DecisionPacket) else DecisionPacket.from_dict(decision)
        if packet.base_state_revision != self.revision:
            raise ValueError(
                f"stale decision: base_state_revision={packet.base_state_revision}, current={self.revision}"
            )
        record = packet.to_dict()
        self.data.setdefault("codex_decisions", []).append(record)
        self._commit()
        return record

    def register_artifact(self, path: str, kind: str, content_hash: str,
                          source_ids: list[str] | None = None) -> None:
        self.data["artifact_manifest"].append({
            "path": path, "kind": kind, "content_hash": content_hash,
            "source_ids": list(source_ids or []),
        })
        self._commit()

    def set_quality_gate_status(self, gate_id: str, status: dict) -> None:
        self.data["quality_gate_status"][gate_id] = deepcopy(status)
        self._commit()

    def _find_output(self, metric_id: str | None = None,
                     source_subproblem: str | None = None,
                     name: str | None = None) -> dict | None:
        for qid, node in self.data["subproblems"].items():
            if source_subproblem and qid != source_subproblem:
                continue
            for output in node["contract"].get("outputs", []):
                if metric_id and output.get("metric_id") == metric_id:
                    return output
                if name and output.get("name") == name:
                    return output
        return None

    def _refresh_lineage(self, subproblem_id: str) -> None:
        self.data["numerical_lineage"] = [
            edge for edge in self.data["numerical_lineage"]
            if edge.get("to_subproblem") != subproblem_id
        ]
        node = self.node(subproblem_id)
        for item in node["contract"].get("upstream_inputs", []):
            if isinstance(item, str):
                item = {"metric_id": item}
            if not isinstance(item, dict):
                continue
            output = self._find_output(
                metric_id=item.get("metric_id"),
                source_subproblem=item.get("source_subproblem"),
                name=item.get("name"),
            )
            self.data["numerical_lineage"].append({
                "from_subproblem": output.get("source_subproblem") if output else item.get("source_subproblem"),
                "metric_id": output.get("metric_id") if output else item.get("metric_id"),
                "name": output.get("name") if output else item.get("name"),
                "value": output.get("value") if output else item.get("value"),
                "unit": output.get("unit", "") if output else item.get("unit", ""),
                "to_subproblem": subproblem_id,
                "binding": item.get("binding") or item.get("variable"),
                "resolved": bool(output),
            })

    def validate_lineage(self) -> list[dict]:
        violations = list(self.data.get("contract_violations", []))
        for qid, node in self.data["subproblems"].items():
            dependencies = node.get("depends_on", [])
            inputs = node["contract"].get("upstream_inputs", [])
            bound_sources = set()
            for raw in inputs:
                item = {"metric_id": raw} if isinstance(raw, str) else raw
                if not isinstance(item, dict):
                    continue
                output = self._find_output(
                    metric_id=item.get("metric_id"),
                    source_subproblem=item.get("source_subproblem"),
                    name=item.get("name"),
                )
                source = (output or item).get("source_subproblem")
                if source:
                    bound_sources.add(source)
            for dependency in dependencies:
                if self.node(dependency)["contract"].get("outputs") and dependency not in bound_sources:
                    violations.append({
                        "type": "MISSING_UPSTREAM_BINDING", "subproblem": qid,
                        "subject": f"{dependency}->{qid}",
                        "detail": (
                            f"{qid} depends on {dependency}, which has computed outputs, "
                            "but declares no input bound to that dependency"
                        ),
                    })
            for raw in inputs:
                item = {"metric_id": raw} if isinstance(raw, str) else raw
                if not isinstance(item, dict):
                    continue
                output = self._find_output(
                    metric_id=item.get("metric_id"),
                    source_subproblem=item.get("source_subproblem"),
                    name=item.get("name"),
                )
                if not output:
                    violations.append({
                        "type": "UNRESOLVED_UPSTREAM_METRIC", "subproblem": qid,
                        "subject": item.get("metric_id") or item.get("name"),
                        "detail": f"Upstream metric not found for {qid}: {item}",
                    })
                    continue
                if "value" in item and not _numeric_equal(item.get("value"), output.get("value")):
                    violations.append({
                        "type": "CROSS_SUBPROBLEM_VALUE_MISMATCH", "subproblem": qid,
                        "subject": output["metric_id"],
                        "detail": f"Declared {item.get('value')} but upstream value is {output.get('value')}",
                    })
                if item.get("unit") and output.get("unit") and item["unit"] != output["unit"]:
                    violations.append({
                        "type": "CROSS_SUBPROBLEM_UNIT_MISMATCH", "subproblem": qid,
                        "subject": output["metric_id"],
                        "detail": f"Declared unit {item['unit']} but upstream unit is {output['unit']}",
                    })
        return violations

    def matlab_loader_text(self, subproblem_id: str) -> str:
        lines = [
            f"% Auto-generated upstream contract for {subproblem_id}",
            "% Do not edit: values originate from verified upstream results.",
        ]
        for ancestor_id in self.ancestors(subproblem_id):
            for output in self.node(ancestor_id)["contract"].get("outputs", []):
                value = output.get("value")
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                variable = _safe_symbol(f"upstream_{ancestor_id}_{output.get('name', 'metric')}")
                lines.append(f"{variable} = {repr(float(value))}; % {output.get('metric_id')} [{output.get('unit', '')}]")
        return "\n".join(lines) + "\n"

    def export_matlab_loader(self, subproblem_id: str, directory: str | Path) -> Path | None:
        text = self.matlab_loader_text(subproblem_id)
        if "upstream_" not in text:
            return None
        target = Path(directory) / f"upstream_contract_{subproblem_id}.m"
        target.write_text(text, "utf-8")
        return target

    def composite_contract(self) -> dict:
        return {
            "schema_version": SCHEMA_VERSION,
            "problem_id": self.data["problem_id"],
            "dependency_graph": deepcopy(self.data["dependency_graph"]),
            "global_contract": deepcopy(self.data["global_contract"]),
            "state_revision": self.revision,
            "numerical_lineage": deepcopy(self.data["numerical_lineage"]),
            "lineage_violations": self.validate_lineage(),
            "evidence_registry": deepcopy(self.data["evidence_registry"]),
            "model_registry": deepcopy(self.data["model_registry"]),
            "assumption_registry": deepcopy(self.data["assumption_registry"]),
            "artifact_manifest": deepcopy(self.data["artifact_manifest"]),
            "execution_history": deepcopy(self.data["execution_history"]),
            "unresolved_conflicts": deepcopy(self.data["unresolved_conflicts"]),
            "quality_gate_status": deepcopy(self.data["quality_gate_status"]),
            "subproblem_contracts": {
                qid: deepcopy(node["contract"])
                for qid, node in self.data["subproblems"].items()
            },
        }
