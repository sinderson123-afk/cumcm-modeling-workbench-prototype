"""
FactVerifier.py — Ground Truth Consistency Engine
====================================================
Verifies paper text against MATLAB execution results.
Detects fabricated numbers, wrong algorithms, and chapter numbering errors.
Auto-corrects paper when violations are found.
"""

import sys
import re
import json
import math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ai_utils import call_deepseek_sync

# Per-DeepSeek-call char budget. Typical CUMCM papers (~10-12k chars) fit in ONE call,
# so the results/analysis section (which sits at the end) is never truncated away.
_SECTION_BUDGET = 12000
_CORRECTION_CHUNK_BUDGET = 6000


def _manifest_context(results_data: dict) -> str:
    """
    Build a role summary from metrics_manifest so the checker can flag ROLE_MISUSE
    (an input parameter presented as a computed result). Returns '' when no manifest.
    """
    if not isinstance(results_data, dict):
        return ""
    manifest = results_data.get("metrics_manifest")
    if not manifest or not isinstance(manifest, list):
        return ""
    headline = results_data.get("headline") or {}
    headlines = results_data.get("headlines") or ([] if not headline else [headline])

    def _kv(m):
        disp = m.get("display")
        return f"{m.get('name')}={m.get('value')}" + (f" (显示为 {disp})" if disp else "")

    results = [m for m in manifest if m.get("role") in ("objective", "decision_var", "derived_kpi")]
    inputs = [m for m in manifest if m.get("role") == "input_param"]
    lines = ["METRIC ROLES (from the results contract — use these to judge ROLE_MISUSE):"]
    for item in headlines:
        scope = f"[{item.get('subproblem')}] " if item.get("subproblem") else ""
        lines.append(
            f"- HEADLINE ANSWER: {scope}{item.get('name')} = {item.get('value')}"
            f" ({item.get('meaning', '')})"
        )
    if results:
        lines.append("- RESULTS (legitimately presentable as computed answers): "
                     + ", ".join(_kv(m) for m in results))
    if inputs:
        lines.append("- INPUTS (given conditions — MUST NOT be presented as computed results "
                     "or as the final answer): " + ", ".join(_kv(m) for m in inputs))
    return "\n".join(lines)


def _split_into_batches(paper_text: str, budget: int = _SECTION_BUDGET) -> list[str]:
    """
    Full-coverage split: returns [paper_text] when it fits within budget, otherwise packs
    '## ' sections into <=budget chunks so NO section (especially results, at the end) is
    dropped by truncation. An oversized single section is hard-sliced.
    """
    if len(paper_text) <= budget:
        return [paper_text]
    parts = re.split(r'(?m)(^##\s+.*$)', paper_text)  # [pre, head1, body1, head2, body2, ...]
    sections = []
    if parts and parts[0].strip():
        sections.append(parts[0])
    for i in range(1, len(parts), 2):
        head = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        sections.append(head + body)

    batches, cur = [], ""
    for sec in sections:
        if len(sec) > budget:
            if cur:
                batches.append(cur)
                cur = ""
            for j in range(0, len(sec), budget):
                batches.append(sec[j:j + budget])
            continue
        if cur and len(cur) + len(sec) > budget:
            batches.append(cur)
            cur = ""
        cur += sec
    if cur:
        batches.append(cur)
    return batches or [paper_text[:budget]]


def _verify_batch(results_data: dict, paper_excerpt: str, include_format: bool) -> dict:
    """
    Run one DeepSeek consistency check over a single paper excerpt.
    Returns {"violations": [...], "score": int} or {"_unavailable": True} when DeepSeek is down.
    """
    algos = results_data.get("algorithms_used", [])
    ground_truth = json.dumps(results_data, ensure_ascii=False, indent=2)
    role_ctx = _manifest_context(results_data)
    format_check = ("4. FORMAT_ERROR: Chapter numbers out of sequence, duplicated, or skipped.\n"
                    if include_format else "")

    prompt = f"""You are a rigorous fact-checker for a CUMCM mathematical modeling paper.
Compare the paper text against the ground-truth MATLAB execution results.
Identify ALL discrepancies.

GROUND-TRUTH MATLAB RESULTS:
{ground_truth}

{role_ctx}

PAPER TEXT (excerpt — check EVERY numerical and algorithm claim in it):
{paper_excerpt}

Check for these violations:
1. FABRICATED_NUMBER: A numerical claim that does NOT match any ground-truth value — allowing for
   reasonable rounding AND equivalent unit forms. A decimal rate 0.073 and its percentage 7.30% are
   the SAME value (NOT a fabrication); likewise 万元/元 scaling. Only flag a number that cannot be
   reconciled with any ground-truth value under rounding or unit conversion.
2. WRONG_ALGORITHM: Flag ONLY when the paper CLAIMS an algorithm/solver was USED or EXECUTED to solve
   the model or compute the results, and it is NOT in the executed list: {algos}.
   Do NOT flag: (a) an original formulation later transformed (e.g. MINLP linearized to MILP — MILP is
   what actually runs), (b) methods explicitly framed as alternatives/comparisons/not-used, (c)
   preprocessing or sub-models that are part of the modeling narrative (e.g. logistic regression to
   estimate a default probability). Only a false claim about the SOLVING algorithm counts.
3. INCONSISTENT_METRIC: A metric name in the paper doesn't match any key in the ground-truth metrics.
{format_check}5. ROLE_MISUSE: The paper presents a metric tagged as an INPUT (input_param in METRIC ROLES) as
   if it were a computed optimization result or the paper's final answer. Inputs are GIVEN
   conditions, not results. Also flag if a value other than the HEADLINE ANSWER is presented as
   the main optimization result.

For EACH violation also include "subject": the EXACT metric name / algorithm name / chapter id it
concerns (a short stable key, e.g. "r_opt_A" or "MILP" or "第三章") so it can be matched across checks.

Output JSON:
{{"violations": [{{"type": "...", "subject": "...", "detail": "...", "location": "line ~..."}}], "score": 0-100}}

If no violations: {{"violations": [], "score": 100}}
Output ONLY valid JSON, no markdown."""

    resp = call_deepseek_sync(prompt, max_tokens=1200, system_prompt=(
        "You are a rigorous fact-checker. Output valid JSON only."
    ))
    if not resp:
        return {"_unavailable": True}
    try:
        cleaned = re.sub(r'```\w*\n?|```', '', resp).strip()
        m = re.search(r'\{[\s\S]*\}', cleaned)
        if m:
            cleaned = m.group()
        result = json.loads(cleaned)
        result.setdefault("violations", [])
        result.setdefault("score", 100)
        return result
    except json.JSONDecodeError:
        return {"violations": _simple_check(results_data, paper_excerpt), "score": 80}


def _violation_key(v: dict) -> tuple:
    """Stable key for cross-sample voting/dedup: (TYPE, subject|detail-prefix)."""
    t = str(v.get("type", "")).strip().upper()
    subj = str(v.get("subject", "")).strip().lower()
    if not subj:
        subj = re.sub(r"\s+", " ", str(v.get("detail", ""))[:40].lower()).strip()
    return (t, subj)


def _lineage_value_equal(left, right) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(float(left), float(right), rel_tol=1e-8, abs_tol=1e-8)
    return left == right


def _numeric_values(value) -> list[float]:
    if isinstance(value, bool):
        return []
    if isinstance(value, (int, float)):
        return [float(value)]
    if isinstance(value, dict):
        return [number for item in value.values() for number in _numeric_values(item)]
    if isinstance(value, list):
        return [number for item in value for number in _numeric_values(item)]
    return []


def _rounding_reconciles(violation: dict, results_data: dict) -> bool:
    """Drop false FABRICATED_NUMBER reports caused only by display rounding."""
    detail = str(violation.get("detail", ""))
    quoted = re.search(r"['\"“]([^'\"”]+)['\"”]", detail)
    claim_text = quoted.group(1) if quoted else detail
    match = re.search(r"(?<![A-Za-z])(-?\d+(?:\.\d+)?)\s*(%)?", claim_text)
    if not match:
        return False
    claimed = float(match.group(1))
    decimals = len(match.group(1).partition(".")[2])
    if match.group(2):
        claimed /= 100.0
        decimals += 2
    tolerance = 0.5 * (10 ** -decimals) + 1e-12
    return any(abs(claimed - truth) <= tolerance for truth in _numeric_values(results_data))


def check_cross_subproblem_lineage(results_data: dict) -> list[dict]:
    """Deterministically validate Q1 output → Q2 input → Q3 evaluation chains."""
    if not isinstance(results_data, dict):
        return []
    violations = []
    for row in results_data.get("lineage_violations", []) or []:
        if isinstance(row, dict):
            violations.append(dict(row))

    by_id = results_data.get("subproblem_results_by_id", {}) or {}
    for edge in results_data.get("numerical_lineage", []) or []:
        if not isinstance(edge, dict):
            continue
        source_id = edge.get("from_subproblem")
        target_id = edge.get("to_subproblem")
        metric_id = edge.get("metric_id")
        subject = f"{source_id}->{target_id}:{metric_id}"
        if not edge.get("resolved"):
            violations.append({
                "type": "UNRESOLVED_CROSS_SUBPROBLEM_INPUT", "subject": subject,
                "detail": f"{target_id} references an unresolved upstream metric {metric_id}",
            })
            continue

        source_result = by_id.get(source_id, {}) if isinstance(by_id, dict) else {}
        source_outputs = source_result.get("state_outputs", []) if isinstance(source_result, dict) else []
        source_metric = next(
            (item for item in source_outputs if isinstance(item, dict) and item.get("metric_id") == metric_id),
            None,
        )
        if not source_metric:
            violations.append({
                "type": "MISSING_LINEAGE_SOURCE", "subject": subject,
                "detail": f"Lineage source {metric_id} is absent from {source_id} exported outputs",
            })
        elif not _lineage_value_equal(source_metric.get("value"), edge.get("value")):
            violations.append({
                "type": "CROSS_SUBPROBLEM_VALUE_MISMATCH", "subject": subject,
                "detail": f"Lineage carries {edge.get('value')} but {metric_id} exports {source_metric.get('value')}",
            })

        target_result = by_id.get(target_id, {}) if isinstance(by_id, dict) else {}
        target_inputs = target_result.get("lineage_inputs", []) if isinstance(target_result, dict) else []
        target_input = next((
            item for item in target_inputs
            if isinstance(item, dict) and (
                item.get("metric_id") == metric_id
                or (item.get("source_subproblem") == source_id and item.get("name") == edge.get("name"))
            )
        ), None)
        if not target_input:
            violations.append({
                "type": "MISSING_LINEAGE_TARGET_BINDING", "subject": subject,
                "detail": f"{target_id} result does not retain its declared binding for {metric_id}",
            })
        else:
            if "value" in target_input and not _lineage_value_equal(target_input.get("value"), edge.get("value")):
                violations.append({
                    "type": "CROSS_SUBPROBLEM_VALUE_MISMATCH", "subject": subject,
                    "detail": f"{target_id} binds {target_input.get('value')} but upstream carries {edge.get('value')}",
                })
            if target_input.get("unit") and edge.get("unit") and target_input["unit"] != edge["unit"]:
                violations.append({
                    "type": "CROSS_SUBPROBLEM_UNIT_MISMATCH", "subject": subject,
                    "detail": f"{target_id} uses unit {target_input['unit']} but upstream uses {edge['unit']}",
                })

    unique = {}
    for violation in violations:
        unique.setdefault(_violation_key(violation), violation)
    return list(unique.values())


def verify_consistency(results_data: dict, paper_text: str, trace=None, samples: int = 3) -> dict:
    """
    DeepSeek-powered consistency check over the WHOLE paper (section-batched so the results
    section is never truncated). Runs `samples` independent passes and keeps a violation only
    if it appears in a MAJORITY of available passes — this filters out the LLM's per-call noise
    (the same paper can otherwise report wildly different violation counts across calls).

    When a metrics_manifest is present, ROLE_MISUSE (inputs presented as results) is checked and
    equivalent unit forms are tolerated. Score is deterministic from the surviving violation count,
    so score=100 ⟺ 0 violations. samples=1 reduces to the single-pass behaviour.

    Returns: {"violations": [...], "passed": bool, "score": int (0-100)}
    """
    if not results_data:
        return {"violations": [], "passed": False, "score": 0,
                "status": "unverified", "note": "No ground-truth results available"}

    lineage_violations = check_cross_subproblem_lineage(results_data)

    batches = _split_into_batches(paper_text)
    single = len(batches) == 1

    sample_maps = []  # one {key: violation} per AVAILABLE sample
    for _ in range(max(1, samples)):
        pass_ok, pass_map = True, {}
        for b in batches:
            r = _verify_batch(results_data, b, include_format=single)
            if r.get("_unavailable"):
                pass_ok = False
                break
            for v in r.get("violations", []):
                pass_map.setdefault(_violation_key(v), v)  # dedupe within a sample
        if pass_ok:
            sample_maps.append(pass_map)

    available = len(sample_maps)
    if available == 0:
        return {"violations": lineage_violations, "passed": False, "score": 0,
                "status": "unavailable",
                "note": "Verification unavailable (DeepSeek down or rate-limited)"}

    # Vote: keep a violation only if seen in >= majority of AVAILABLE samples.
    threshold = (available // 2) + 1
    tally, rep = {}, {}
    for pm in sample_maps:
        for k, v in pm.items():
            tally[k] = tally.get(k, 0) + 1
            rep.setdefault(k, v)
    violations = [rep[k] for k, c in tally.items() if c >= threshold]
    violations = [
        violation for violation in violations
        if not (
            str(violation.get("type", "")).upper() == "FABRICATED_NUMBER"
            and _rounding_reconciles(violation, results_data)
        )
    ]

    # Deterministic full-paper structural checks always run; short papers should
    # not delegate basic numbering integrity to a probabilistic service.
    seen = {_violation_key(v) for v in violations}
    for v in check_chapter_numbers(paper_text):
        if _violation_key(v) not in seen:
            violations.append(v)
            seen.add(_violation_key(v))
    for v in lineage_violations:
        if _violation_key(v) not in seen:
            violations.append(v)
            seen.add(_violation_key(v))

    score = 100 if not violations else max(0, 100 - 12 * len(violations))
    result = {
        "violations": violations,
        "score": score,
        "passed": len(violations) == 0,
        "status": "verified",
    }
    if trace:
        trace.log("VERIFY", "check", score=score, violations=len(violations),
                  passed=result["passed"], samples=available, batches=len(batches))
    return result


def _simple_check(results_data: dict, paper_text: str) -> list[dict]:
    """Fallback: simple keyword check when DeepSeek verification fails."""
    violations = []
    algos = []
    for algorithm in results_data.get("algorithms_used", []):
        if isinstance(algorithm, list):
            algos.extend(str(a).lower() for a in algorithm)
        else:
            algos.append(str(algorithm).lower())

    # Check for common fabricated algorithm names
    suspicious = ["遗传算法", "ga", "模拟退火", "simulated annealing",
                  "粒子群", "pso", "蚁群", "ant colony", "神经网络", "neural network"]
    for kw in suspicious:
        lowered = paper_text.lower()
        positions = [m.start() for m in re.finditer(re.escape(kw), lowered)]
        claimed_used = any(
            re.search(r"采用|使用|运行|执行|求解", lowered[max(0, pos - 35):pos + len(kw) + 20])
            and not re.search(r"相较|相比|替代|未采用|不采用|例如|如", lowered[max(0, pos - 35):pos + len(kw) + 20])
            for pos in positions
        )
        if claimed_used and not any(kw in a for a in algos):
            violations.append({
                "type": "WRONG_ALGORITHM",
                "detail": f"Paper mentions '{kw}' but it was NOT in the executed algorithm list: {algos}",
                "location": "auto-detected"
            })

    # Check chapter numbering
    cn_errors = check_chapter_numbers(paper_text)
    violations.extend(cn_errors)

    return violations


def check_chapter_numbers(paper_text: str) -> list[dict]:
    """
    Verify chapter numbering is consecutive and not jumbled.
    Returns list of format violations found.

    Valid patterns: 一、二、三、... or ## 1, ## 2, ...
    Invalid: 二、then 5.1、then 三、
    """
    violations = []
    lines = paper_text.split("\n")

    # Extract all heading-level markers
    headings = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        # Chinese numbered headings: 一、 二、 ... 十、
        m = re.match(r'^##\s+([一二三四五六七八九十])[、，]', stripped)
        if m:
            headings.append(("chinese", m.group(1), i + 1))
            continue
        # Arabic numbered H2s: ## 1  ## 2  ...
        m = re.match(r'^##\s*(\d+)(?!\.\d)[、\.\s]', stripped)
        if m:
            headings.append(("arabic", int(m.group(1)), i + 1))

    # Check Chinese numbering sequence
    cn_map = {"一": "1", "二": "2", "三": "3", "四": "4",
              "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}
    cn_headings = [(cn_map.get(h[1], "?"), h[2]) for h in headings if h[0] == "chinese"]
    arabic_headings = [(h[1], h[2]) for h in headings if h[0] == "arabic"]

    for i in range(1, len(cn_headings)):
        prev_val, prev_line = cn_headings[i - 1]
        curr_val, curr_line = cn_headings[i]
        if prev_val != "?" and curr_val != "?": 
            try:
                if int(curr_val) != int(prev_val) + 1:
                    violations.append({
                        "type": "FORMAT_ERROR",
                        "detail": f"Chapter numbering jump: {prev_val} → {curr_val} (line {prev_line} → {curr_line}). Expected {int(prev_val)+1}.",
                        "location": f"line ~{curr_line}"
                    })
            except ValueError:
                pass

    for i in range(1, len(arabic_headings)):
        prev_val, prev_line = arabic_headings[i - 1]
        curr_val, curr_line = arabic_headings[i]
        if curr_val != prev_val + 1:
            violations.append({
                "type": "FORMAT_ERROR",
                "subject": f"chapter-{curr_val}",
                "detail": (
                    f"Chapter numbering jump: {prev_val} → {curr_val} "
                    f"(line {prev_line} → {curr_line}). Expected {prev_val + 1}."
                ),
                "location": f"line ~{curr_line}",
            })

    return violations


def _violation_line(violation: dict) -> int | None:
    """Extract the approximate one-based line emitted by the verifier."""
    location = str(violation.get("location", ""))
    match = re.search(r'\bline\s*~?\s*(\d+)\b', location, re.IGNORECASE)
    return int(match.group(1)) if match else None


def _paper_sections(paper_text: str) -> list[dict]:
    """Split at H2 headings while retaining every byte and source line range."""
    headings = list(re.finditer(r'(?m)^##\s+.*$', paper_text))
    if not headings:
        return [{
            "heading": "Document",
            "content": paper_text,
            "start_line": 1,
            "end_line": paper_text.count("\n") + 1,
        }]

    starts = [0] if headings[0].start() > 0 else []
    starts.extend(match.start() for match in headings)
    starts = sorted(set(starts))
    sections = []
    for index, start in enumerate(starts):
        end = starts[index + 1] if index + 1 < len(starts) else len(paper_text)
        content = paper_text[start:end]
        first_line = content.split("\n", 1)[0].strip()
        start_line = paper_text.count("\n", 0, start) + 1
        end_line = start_line + content.count("\n") - int(content.endswith("\n"))
        sections.append({
            "heading": first_line or "Header",
            "content": content,
            "start_line": start_line,
            "end_line": max(start_line, end_line),
        })
    return sections


def _detail_markers(violation: dict) -> list[str]:
    """Return conservative exact markers; avoid broad natural-language matching."""
    detail = str(violation.get("detail", ""))
    quoted = re.findall(r"['\"“”‘’]([^'\"“”‘’]{2,80})['\"“”‘’]", detail)
    numbers = re.findall(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?%?', detail)
    return list(dict.fromkeys(marker.strip().lower() for marker in quoted + numbers if marker.strip()))


def _split_correction_chunks(text: str, budget: int = _CORRECTION_CHUNK_BUDGET) -> list[dict]:
    """Split a section into losslessly reassemblable, line-addressable chunks."""
    if len(text) <= budget:
        return [{"content": text, "start_line": 1, "end_line": text.count("\n") + 1}]

    chunks = []
    offset = 0
    while offset < len(text):
        hard_end = min(len(text), offset + budget)
        end = hard_end
        if hard_end < len(text):
            # Prefer a paragraph boundary, then a line boundary, without creating
            # pathologically tiny chunks.
            floor = offset + budget // 2
            paragraph_end = text.rfind("\n\n", floor, hard_end)
            line_end = text.rfind("\n", floor, hard_end)
            boundary = paragraph_end + 2 if paragraph_end >= floor else line_end + 1
            if boundary > offset:
                end = boundary
        content = text[offset:end]
        chunks.append({
            "content": content,
            "start_line": text.count("\n", 0, offset) + 1,
            "end_line": text.count("\n", 0, end) + 1,
        })
        offset = end
    return chunks


def _preserves_correction_structure(original: str, candidate: str) -> bool:
    """Allow factual edits while rejecting truncated or structurally damaged output."""
    if not candidate or len(candidate) < len(original) * 0.65:
        return False

    def _count(pattern: str, text: str) -> int:
        return len(re.findall(pattern, text, re.MULTILINE))

    original_images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', original)
    candidate_images = re.findall(r'!\[[^\]]*\]\(([^)]+)\)', candidate)
    original_heading_levels = [len(item) for item in re.findall(r'(?m)^(#{1,4})\s+.+$', original)]
    candidate_heading_levels = [len(item) for item in re.findall(r'(?m)^(#{1,4})\s+.+$', candidate)]
    original_display = len(re.findall(r'\$\$[\s\S]*?\$\$', original))
    candidate_display = len(re.findall(r'\$\$[\s\S]*?\$\$', candidate))

    return (
        all(candidate_images.count(source) >= original_images.count(source)
            for source in set(original_images))
        and candidate_heading_levels == original_heading_levels
        and _count(r'^\s*\|.*\|\s*$', candidate) >= _count(r'^\s*\|.*\|\s*$', original)
        and candidate_display >= original_display
        and candidate.count("$") % 2 == 0
    )


def auto_correct(paper_text: str, violations: list[dict], results_data: dict | None = None) -> str:
    """
    Chunked Section-Level Auto-Correction Engine.
    Fixes ONLY sections containing violations, preserving all unaffected sections 100% intact.
    Guarantees zero truncation of unaffected non-target text.
    """
    if not violations or not paper_text.strip():
        return paper_text

    sections = _paper_sections(paper_text)
    assigned: list[list[dict]] = [[] for _ in sections]

    for violation in violations:
        line = _violation_line(violation)
        if line is not None:
            containing = [
                index for index, section in enumerate(sections)
                if section["start_line"] <= line <= section["end_line"]
            ]
        else:
            containing = []

        subject = str(violation.get("subject", "")).strip().lower()
        if not containing and subject:
            containing = [
                index for index, section in enumerate(sections)
                if subject in section["content"].lower()
            ]
        if not containing:
            markers = _detail_markers(violation)
            marker_matches = [
                index for index, section in enumerate(sections)
                if any(marker in section["content"].lower() for marker in markers)
            ]
            # A number or quoted phrase repeated across chapters is not a safe
            # repair address; require a unique marker match when no line/subject exists.
            containing = marker_matches if len(marker_matches) == 1 else []
        if not containing and len(sections) == 1:
            containing = [0]

        for index in containing:
            localized = dict(violation)
            if line is not None:
                localized["_local_line"] = line - sections[index]["start_line"] + 1
            assigned[index].append(localized)

    corrected_sections = []
    fixed_count = 0

    for index, sec in enumerate(sections):
        sec_text = sec["content"]
        sec_violations = assigned[index]

        if sec_violations:
            print(f"  [FactVerifier] Section '{sec['heading'].strip()[:30]}' has {len(sec_violations)} violation(s) — chunked repair")
            corrected_chunk = _correct_section_chunk(sec_text, sec_violations, results_data)
            if corrected_chunk and len(corrected_chunk) >= len(sec_text) * 0.6:
                corrected_sections.append(corrected_chunk)
                fixed_count += int(corrected_chunk != sec_text)
            else:
                corrected_sections.append(sec_text)
        else:
            corrected_sections.append(sec_text)

    if fixed_count == 0 and violations:
        print("  [FactVerifier] No safe correction was produced; preserving paper unchanged")

    return "".join(corrected_sections)


def _correct_section_chunk(section_text: str, violations: list[dict], results_data: dict | None = None) -> str:
    """Correct only addressed chunks of a section and reassemble it losslessly."""
    chunks = _split_correction_chunks(section_text)
    corrected_chunks = []

    for chunk in chunks:
        chunk_text = chunk["content"]
        chunk_violations = []
        for violation in violations:
            local_line = violation.get("_local_line")
            subject = str(violation.get("subject", "")).strip().lower()
            markers = _detail_markers(violation)
            if isinstance(local_line, int) and chunk["start_line"] <= local_line <= chunk["end_line"]:
                chunk_violations.append(violation)
            elif subject and subject in chunk_text.lower():
                chunk_violations.append(violation)
            elif any(marker in chunk_text.lower() for marker in markers):
                chunk_violations.append(violation)

        if not chunk_violations and len(chunks) == 1:
            chunk_violations = violations
        if not chunk_violations:
            corrected_chunks.append(chunk_text)
            continue

        candidate = _correct_section_once(chunk_text, chunk_violations, results_data)
        corrected_chunks.append(candidate if _preserves_correction_structure(chunk_text, candidate)
                                else chunk_text)

    corrected = "".join(corrected_chunks)
    return corrected if _preserves_correction_structure(section_text, corrected) else section_text


def _correct_section_once(section_text: str, violations: list[dict],
                          results_data: dict | None = None) -> str:
    """Make one bounded correction request."""
    v_text = "\n".join(
        f"- [{v.get('type', '?')}] {v.get('location', '?')}: {v.get('detail', '')}"
        for v in violations
    )
    role_ctx = _manifest_context(results_data) if results_data else ""
    ground_truth = json.dumps(results_data or {}, ensure_ascii=False, indent=2)

    prompt = f"""You are correcting a CUMCM paper section.
Fix ONLY these violations in the section text below. Preserve all other text, formatting, and markdown tags exactly.

{role_ctx}

AUTHORITATIVE GROUND TRUTH (copy values, units, and algorithm names only from here):
{ground_truth}

VIOLATIONS TO FIX IN THIS SECTION:
{v_text}

SECTION TEXT:
{section_text}

Instructions:
1. Fix ONLY specified violations.
2. For FABRICATED_NUMBER: replace wrong numbers with exact ground-truth values.
3. For WRONG_ALGORITHM: remove false claims about un-executed algorithms.
4. For ROLE_MISUSE: reframe inputs as given conditions.
5. Output the complete corrected section text. Do NOT add commentary."""

    corrected = call_deepseek_sync(prompt, max_tokens=4000, system_prompt=(
        "You are a precise paper section editor. Fix specified violations in the section. Preserve all other content."
    ))
    if not corrected:
        return section_text
    fenced = re.fullmatch(
        r'\s*```(?:markdown)?\s*\n([\s\S]*?)\n```\s*',
        corrected,
        flags=re.IGNORECASE,
    )
    cleaned = fenced.group(1) if fenced else corrected
    leading = re.match(r'^\s*', section_text).group()
    trailing = re.search(r'\s*$', section_text).group()
    return leading + cleaned.strip() + trailing



def validate_and_fix(paper_text: str, results_data: dict | None,
                     filepath: Path, trace=None, max_rounds: int = 1,
                     samples: int = 3) -> tuple[str, dict]:
    """
    Iterative verification + auto-correction pipeline: verify → correct → re-verify,
    up to max_rounds. Each verify uses `samples`-way majority voting to filter LLM noise.
    Keeps the version with the fewest violations and guards against corrections that
    truncate the paper. Persists the best version to filepath.

    Returns: (final_paper_text, verification_report)
    """
    if not results_data:
        return paper_text, {
            "violations": [], "passed": False, "score": 0,
            "status": "unverified",
            "note": "No ground truth data available for verification",
        }

    def _better(a: dict, b: dict) -> bool:
        """a is better than b if it has fewer violations (score breaks ties)."""
        if a.get("status") != "verified":
            return False
        na, nb = len(a.get("violations", [])), len(b.get("violations", []))
        if na != nb:
            return na < nb
        return a.get("score", 0) > b.get("score", 0)

    print("  [Verifier] Running consistency check...")
    report = verify_consistency(results_data, paper_text, trace=trace, samples=samples)
    best_text, best_report = paper_text, report

    rounds = 0
    while not best_report.get("passed", True) and rounds < max_rounds:
        if best_report.get("status") != "verified":
            print("  [Verifier] Verification service unavailable; no automatic rewrite attempted")
            break
        non_repairable_types = {
            "MISSING_UPSTREAM_BINDING", "UNRESOLVED_UPSTREAM_METRIC",
            "UNRESOLVED_CROSS_SUBPROBLEM_INPUT", "MISSING_LINEAGE_SOURCE",
            "MISSING_LINEAGE_TARGET_BINDING", "CROSS_SUBPROBLEM_VALUE_MISMATCH",
            "CROSS_SUBPROBLEM_UNIT_MISMATCH", "SYMBOL_REDEFINITION",
            "PARAMETER_REDEFINITION",
        }
        repairable = [
            violation for violation in best_report.get("violations", [])
            if str(violation.get("type", "")).upper() not in non_repairable_types
        ]
        if not repairable:
            print("  [Verifier] Remaining violations belong to the model/result contract; paper text cannot repair them")
            break
        rounds += 1
        n = len(best_report.get("violations", []))
        print(f"  [Verifier] Round {rounds}: {n} violation(s), score {best_report.get('score', '?')} — correcting...")
        for v in best_report.get("violations", []):
            print(f"    - [{v.get('type', '?')}] {v.get('detail', '')[:80]}")

        corrected = auto_correct(best_text, repairable, results_data)
        structurally_safe = _preserves_correction_structure(best_text, corrected)
        if (not corrected) or corrected == best_text or not structurally_safe:
            print("  [Verifier] Correction unusable (unchanged or too short) — keeping best version")
            break

        new_report = verify_consistency(results_data, corrected, trace=trace, samples=samples)
        if _better(new_report, best_report):
            best_text, best_report = corrected, new_report
            print(f"  [Verifier] Round {rounds} improved → "
                  f"{len(new_report.get('violations', []))} violation(s), score {new_report.get('score', '?')}")
        else:
            print(f"  [Verifier] Round {rounds} did not reduce violations — keeping best version")
            break

    if filepath and best_text != paper_text:
        filepath.write_text(best_text, encoding="utf-8")
        print(f"  [Verifier] Final paper saved: {filepath.name} "
              f"(score {best_report.get('score', '?')}, {len(best_report.get('violations', []))} remaining)")
    elif best_report.get("passed", True):
        print(f"  [Verifier] No violations found (score: {best_report.get('score', '?')})")

    return best_text, best_report
