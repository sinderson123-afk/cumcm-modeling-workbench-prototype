"""
Agent4-only runner: re-run ONLY the paper-writing + fact-verification stage,
reusing the MATLAB ground truth already produced by a prior pipeline run.

Reads from workspace/: {year}_{label}_赛题.md, model_proposal.json,
results_summary.json, visual_assets.json. Calls DeepSeek only (no Gemini/MATLAB).

Usage: py run_agent4_only.py
"""
import sys, json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from trace_utils import TraceSession

ws = Path('workspace')
year, label = 2020, 'C'


def _load_json(name):
    p = ws / name
    return json.loads(p.read_text('utf-8')) if p.exists() else None


# ── Load prior-run artifacts ──
problem_text = (ws / f'{year}_{label}_赛题.md').read_text('utf-8')
proposal = _load_json('model_proposal.json') or {}
results_summary = _load_json('results_summary.json')
visual_assets = _load_json('visual_assets.json')

if not results_summary or results_summary.get('key_metrics', {}).get('status') == 'script_crashed':
    print('[FATAL] no valid results_summary.json (MATLAB ground truth). Run the full pipeline first.')
    sys.exit(1)

# Reuse the executed MATLAB script (grounds Agent4 + enriches the metrics manifest)
_m = next(iter(ws.glob('m_*_model.m')), None)
matlab_code = _m.read_text('utf-8') if _m else ''

# Enrich GT with metrics_manifest (role-tagged results contract). Idempotent: built once,
# persisted to results_summary.json, reused (no LLM) on subsequent runs.
from agent3 import enrich_results_summary
results_summary = enrich_results_summary(ws / 'results_summary.json', matlab_code) or results_summary

# Flatten executed algorithms exactly like run_pipeline
algos = results_summary.get('algorithms_used')
if algos and isinstance(algos, list):
    flat = []
    for a in algos:
        flat.extend(a) if isinstance(a, list) else flat.append(str(a))
    algos = flat
print(f'Reusing MATLAB ground truth — executed algorithms: {algos}')
print(f'Key metrics: {json.dumps(results_summary.get("key_metrics", {}), ensure_ascii=False)[:200]}')

model_info = json.dumps(proposal, ensure_ascii=False)[:3000]
topic = '信贷风险评估 信用评分 中小微企业 银行贷款 利率'
paper_keywords = '信贷风险评估, 信用评分模型, 银行贷款决策, 利率定价, 中小微企业'

trace = TraceSession(ws / f'{year}_{label}_trace_a4.jsonl', f'{year}_{label}_a4')

from agent4 import init_draft, draft_phase1, draft_phase2, draft_phase3, assemble_paper

print('\n' + '=' * 50 + '\nAgent4: Paper Writing (from existing GT)\n' + '=' * 50)
draft_path = init_draft(year, label, '中小微企业的信贷决策模型')
print(f'Draft initialized: {draft_path.name}')

print('\n--- Phase 1: Abstract + Restatement + Assumptions ---')
p1 = draft_phase1(draft_path, problem_text, model_info, paper_keywords,
                  algorithms_used=algos, topic=topic, trace=trace)
print(f'  Sections: {p1}')

print('\n--- Phase 2: Model Building + Algorithm ---')
p2 = draft_phase2(draft_path, model_info, algorithms_used=algos,
                  topic=topic, trace=trace, visual_assets=visual_assets,
                  matlab_code=matlab_code)
print(f'  Chars: {len(p2)}')

print('\n--- Phase 3: Results Analysis + Evaluation ---')
p3 = draft_phase3(draft_path, results_summary, model_info,
                  topic=topic, trace=trace, visual_assets=visual_assets)
print(f'  Chars: {len(p3)}')

final_path = assemble_paper(draft_path, year, label)
final_text = final_path.read_text('utf-8')
print(f'\nFinal paper: {final_path.name} ({len(final_text)} chars)')

# ── Fact verification ──
print('\n' + '=' * 50 + '\nFact Verification (FactVerifier)\n' + '=' * 50)
from FactVerifier import verify_consistency
report = verify_consistency(results_summary, final_text, trace=trace)
print(f'  Score: {report.get("score", "?")}/100')
print(f'  Passed: {report.get("passed", False)}')
for v in report.get('violations', []):
    print(f'    - [{v.get("type", "?")}] {v.get("detail", "?")[:120]}')

trace.close()
print('\nAGENT4-ONLY RUN COMPLETE')
