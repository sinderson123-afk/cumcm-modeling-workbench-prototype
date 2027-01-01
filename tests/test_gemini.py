"""Test Gemini-powered agent3. Saves full output to tests/results/{timestamp}/ for review."""
import sys, json
import unittest
from pathlib import Path
from datetime import datetime

repo = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo))

from agent3 import (reason_model, code_model, generate_and_fix_matlab,
                    run_matlab, _checkcode, explain_code, debug_matlab, derive_formula)
from agent3 import _MATLAB_EXPORT_TEMPLATE

# This file is a manual, API- and MATLAB-dependent integration harness.  Keep
# unittest discovery deterministic and side-effect free; direct execution still
# runs the full harness.
if __name__ != "__main__":
    raise unittest.SkipTest("manual Gemini/MATLAB integration harness")

# ── Output directory ──
ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out_dir = repo / "tests" / "results" / ts
out_dir.mkdir(parents=True, exist_ok=True)

LOG = []; P = []; F = []

def check(n, c, d=""):
    entry = {"name": n, "pass": c, "detail": d}
    LOG.append(entry)
    if c: P.append(n); print(f"  [PASS] {n} {d}")
    else: F.append(n); print(f"  [FAIL] {n} {d}")

def save(filename: str, content: str):
    path = out_dir / filename
    path.write_text(content, encoding="utf-8")
    print(f"  [SAVE] {path.name} ({len(content)} chars)")
    return path

PROBLEM = """某物流公司需要规划2个仓库到2个需求点的最优运输方案。仓库供应量分别为500、300吨，
需求点需求量分别为200、150吨。运输成本为[2,3; 4,1]元/吨。求最小总运输成本。"""

# ═══ 1. Reasoner ═══
print("=== 1. Reasoner (math blueprint) ===")
blueprint = reason_model(PROBLEM, "Transport LP, linprog")
check("domain", "domain" in blueprint or "error" not in blueprint, blueprint.get("domain","?"))
check("has formulas", len(blueprint.get("formulas", [])) > 0,
      f"{len(blueprint.get('formulas',[]))} formulas")
check("has pseudo_code", len(blueprint.get("pseudo_code","")) > 20, "OK")
print(f"  Model: {blueprint.get('model_name','?')}")
print(f"  Variables: {len(blueprint.get('variables',[]))}")
print(f"  Assumptions: {len(blueprint.get('assumptions',[]))}")

# Save blueprint as JSON
save("1_blueprint.json", json.dumps(blueprint, ensure_ascii=False, indent=2))

# Print full pseudo-code to console
print(f"  --- Pseudo-code (also saved to 1_blueprint.json) ---")
print(f"  {blueprint.get('pseudo_code','')[:500]}")
if len(blueprint.get('pseudo_code','')) > 500:
    print(f"  ... ({len(blueprint.get('pseudo_code',''))} total chars)")

# ═══ 2. Coder ═══
print("\n=== 2. Coder (MATLAB generation) ===")
code = code_model(blueprint, "Transport LP Test")
check("code generated", len(code) > 200, f"{len(code)} chars")
has_tic = "tic" in code; has_rng = "rng" in code.lower()
check("has tic/rng", has_tic and has_rng)
save("2_generated_code.m", f"% {'='*50}\n% Transport LP Test — Raw Coder Output\n% {'='*50}\n\n{code}")

# ═══ 3. checkcode ═══
print("\n=== 3. checkcode (M-Lint static analysis) ===")
full_code = code + _MATLAB_EXPORT_TEMPLATE
mp = repo / "workspace" / "_test_gemini.m"
mp.write_text(f"% {'='*50}\n% Test\n% {'='*50}\n\n{full_code}", encoding="utf-8")
errors = _checkcode(mp)
check("checkcode works", isinstance(errors, list), f"{len(errors)} errors")
save("3_checkcode_errors.json", json.dumps(errors, ensure_ascii=False, indent=2))
for e in errors[:5]:
    try: print(f"    L{e['line']}: {e['message'][:80]}")
    except (UnicodeEncodeError, UnicodeDecodeError): print(f"    L{e['line']}: <encoding error>")

# ═══ 4. Full pipeline ═══
print("\n=== 4. Full pipeline (generate + checkcode + fix) ===")
spec = blueprint.copy()
fp = generate_and_fix_matlab(spec, "Gemini Test", problem_text=PROBLEM, rag_context="Transport LP")
check("file generated", fp and fp.exists(), fp.name if fp else "NONE")
code_final = fp.read_text("utf-8") if fp and fp.exists() else ""
check("code has code", len(code_final) > 300, f"{len(code_final)} chars")
if fp and fp.exists():
    save("4_pipeline_output.m", code_final)

# ═══ 5. Run MATLAB ═══
print("\n=== 5. MATLAB execution ===")
r = run_matlab(fp)
check("MATLAB executed", r['success'] or bool(r.get('output','').strip()),
      f"success={r['success']}")
rs = r.get("results_summary")
if rs:
    m = rs.get("key_metrics", {})
    check("GT exported", len(m) > 0, f"{len(m)} metrics: {json.dumps(m, ensure_ascii=False)[:150]}")
else:
    check("GT exported", False, "no results_summary")
save("5_matlab_result.json", json.dumps(r, ensure_ascii=False, indent=2,
      default=lambda o: str(o)))

# ═══ 6. explain_code ═══
print("\n=== 6. explain_code ===")
exp = explain_code("x = linprog(f, A, b, [], [], lb, ub);", "core")
check("returns text", len(exp) > 20, f"{len(exp)} chars")
save("6_explain_code.txt", exp)

# ═══ 7. debug_matlab ═══
print("\n=== 7. debug_matlab ===")
dbg = debug_matlab("x = linprog(f, A, b);",
    "Error using linprog (line 123): The number of columns in A must equal the number of elements of f.")
check("returns text", len(dbg) > 20, f"{len(dbg)} chars")
save("7_debug_diagnosis.txt", dbg)

# ═══ 8. derive_formula ═══
print("\n=== 8. derive_formula ===")
form = derive_formula("Single-species logistic growth model dN/dt = rN(1-N/K)")
check("returns text", len(form) > 20, f"{len(form)} chars")
save("8_formula_derivation.txt", form)

# ═══ Summary ═══
mp.unlink(missing_ok=True)

summary = {
    "timestamp": ts,
    "model": "gemini-3.5-flash",
    "functions_tested": ["reason_model", "code_model", "generate_and_fix_matlab",
                         "run_matlab", "explain_code", "debug_matlab", "derive_formula"],
    "total": len(P) + len(F),
    "passed": len(P),
    "failed": len(F),
    "results": LOG,
}
save("_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))

print(f"\n{'='*50}")
print(f"Results: {len(P)} passed, {len(F)} failed / {len(P)+len(F)} total")
print(f"Saved to: {out_dir}")
