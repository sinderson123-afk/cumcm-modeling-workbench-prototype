"""
Non-interactive full pipeline runner for testing.
Usage: python run_pipeline.py
"""
import sys, json, time, re
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from trace_utils import TraceSession
from Modeling_Workbench import build_rag_context

ws_dir = Path('workspace')
year, label = 2020, 'C'

# Load problem
problem_text = (ws_dir / '2020_C_赛题.md').read_text('utf-8')
print(f'Problem loaded: {len(problem_text)} chars')

# Init trace
trace = TraceSession(ws_dir / f'{year}_{label}_trace.jsonl', f'{year}_{label}')

# ═══════════════════════════════════════
# Step 2: RAG Retrieval
# ═══════════════════════════════════════
print('\n' + '=' * 50)
print('Step 2: RAG Retrieval (Agent2)')
print('=' * 50)

from agent2 import search_methods, search_creative_evidence, format_creative_evidence

topic = '信贷风险评估 信用评分 中小微企业 银行贷款 利率'
print(f'Searching: {topic}')
chunks = search_methods(topic, n=8, trace=trace)
creative_evidence = search_creative_evidence(topic, n_per_lane=2, trace=trace)
print(f'Found {len(chunks)} relevant chunks')
for i, c in enumerate(chunks[:5]):
    lbl = ' [LOW]' if c.get('_low_relevance_warning') else ''
    print(f'  [{i+1}] {c.get("year","?")} {c.get("filename","?")[:50]} score={c.get("score",0):.3f}{lbl}')

rag_context = build_rag_context(chunks)
creative_context = format_creative_evidence(creative_evidence)
if creative_context:
    rag_context += '\n\n' + creative_context
print(f'RAG context: {len(rag_context)} chars')

# ═══════════════════════════════════════
# Step 3: Model Proposal
# ═══════════════════════════════════════
print('\n' + '=' * 50)
print('Step 3: Model Proposal (Agent3 Gemini reasoner)')
print('=' * 50)

from agent3 import reason_model

print('Calling Gemini reasoner...')
proposal = reason_model(problem_text, rag_context)

if 'error' in proposal:
    print(f'[WARN] Reasoner issue: {proposal.get("error","?")}')
print(f'Domain: {proposal.get("domain","?")}')
print(f'Model: {proposal.get("model_name","?")}')
print(f'Assumptions: {len(proposal.get("assumptions",[]))} items')
print(f'Formulas: {len(proposal.get("formulas",[]))} items')
visualizations = proposal.get('visualizations', [])
print(f'Visualizations planned: {len(visualizations)} figures')
for v in visualizations:
    print(f'  Fig{v.get("index","?")}: {v.get("title_cn","?")} [{v.get("chart_type","?")}]')

# Save proposal
(ws_dir / 'model_proposal.json').write_text(
    json.dumps(proposal, ensure_ascii=False, indent=2), 'utf-8')
print('Saved: model_proposal.json')
trace.log('MODEL', 'propose', domain=proposal.get('domain', '?'))

# ═══════════════════════════════════════
# Step 4: MATLAB Code Generation
# ═══════════════════════════════════════
print('\n' + '=' * 50)
print('Step 4: MATLAB Code Generation (Agent3 Gemini coder)')
print('=' * 50)

from agent3 import generate_and_fix_matlab

# Write problem_data.m with data loader
data_path = ws_dir / 'problem_data.m'
from Modeling_Workbench import _parse_data_files
parsed = _parse_data_files(ws_dir / 'data')
if parsed['loader_code']:
    data_path.write_text(parsed['loader_code'], 'utf-8')
    print(f'Data loader: {len(parsed["loader_code"])} chars, {len(parsed["variables"])} vars')

    # ── Inject column names into proposal so LLM uses real column names ──
    column_hints = []
    for f in parsed.get('files', []):
        if f.get('csv_export'):
            csv_name = f['csv_export']
            cols = [c for c in f.get('columns', []) if any('一' <= ch <= '鿿' for ch in str(c))]
            if cols:
                col_list = "', '".join(str(c) for c in cols)
                column_hints.append(f"  {csv_name} → columns: ['{col_list}']")
                column_hints.append(f"    Access as: table_name.('列名'), e.g. tbl.('{cols[0]}')")
    if column_hints:
        data_context = (
            "REAL DATA available via run('problem_data.m').\n"
            "Table variables and their CHINESE column names:\n" +
            "\n".join(column_hints) +
            "\n\nCRITICAL: Use table.('列名') with parentheses-quotes for Chinese column names."
            "\nNEVER use dot notation table.列名 — this crashes MATLAB."
            "\nUse these EXACT column names — do NOT invent your own."
        )
        proposal['_data_context'] = data_context
        print(f'Data context injected: {len(column_hints)} column hints')
else:
    print('[WARN] No data loader generated — Agent3 will use synthetic data')


# Use agent3 (Gemini Reasoner + Coder) for code generation
script_path = generate_and_fix_matlab(
    proposal, f'{year} Problem {label}',
    problem_text=problem_text, rag_context=rag_context,
    trace=trace
)
if not script_path or not script_path.exists():
    print('[FATAL] MATLAB code generation failed — stopping pipeline')
    sys.exit(1)
print(f'MATLAB script: {script_path.name} ({script_path.stat().st_size} bytes)')

# ═══════════════════════════════════════
# Step 5: MATLAB Execution + Visualization
# ═══════════════════════════════════════
print('\n' + '=' * 50)
print('Step 5: MATLAB Execution + Visualization')
print('=' * 50)

from agent3 import run_matlab

result = run_matlab(script_path, trace=trace)
print(f'Success: {result["success"]}')
if result['output']:
    gt_start = result['output'].find('=== GROUND_TRUTH_EXPORT_START ===')
    if gt_start >= 0:
        print('GT output:', result['output'][gt_start:gt_start + 500])
if result['error']:
    print('Errors:', result['error'][:300])
print('Figures found:', result.get('figures', []))
visual_assets = result.get('visual_assets')
print(f'Visual assets: {len(visual_assets) if visual_assets else 0} figures')

if not result['success']:
    print('[FATAL] MATLAB execution did not produce fresh, verified outputs — stopping before paper writing')
    trace.close()
    sys.exit(1)

# Save results
results_summary = result.get('results_summary')
if results_summary:
    print('Key metrics:', json.dumps(results_summary.get('key_metrics', {}), ensure_ascii=False)[:300])
else:
    print('[FATAL] Missing fresh results_summary.json — stopping before paper writing')
    trace.close()
    sys.exit(1)

# Enrich GT with metrics_manifest (role-tagged results contract) — built once, persisted
from agent3 import enrich_results_summary
results_summary = enrich_results_summary(
    ws_dir / 'results_summary.json', script_path.read_text('utf-8')) or results_summary

# ═══════════════════════════════════════
# Step 6: Paper Writing
# ═══════════════════════════════════════
print('\n' + '=' * 50)
print('Step 6: Paper Writing (Agent4)')
print('=' * 50)

# Cooldown to let DeepSeek rate limit window recover
from ai_utils import ds_rate_remaining
rem = ds_rate_remaining()
print(f'DeepSeek rate remaining: {rem}/30 calls')

from agent4 import init_draft, draft_phase1, draft_phase2, draft_phase3, assemble_paper

# Extract algorithms
algos = results_summary.get('algorithms_used') if results_summary else None
if algos and isinstance(algos, list):
    flat_algos = []
    for a in algos:
        if isinstance(a, list):
            flat_algos.extend(a)
        else:
            flat_algos.append(str(a))
    algos = flat_algos

model_info = json.dumps(proposal, ensure_ascii=False)[:3000]
paper_keywords = '信贷风险评估, 信用评分模型, 银行贷款决策, 利率定价, 中小微企业'

# Init draft
draft_path = init_draft(year, label, '中小微企业的信贷决策模型')
print(f'Draft initialized: {draft_path.name}')

# Phase 1: Abstract + Background
print('\n--- Phase 1: Abstract + Restatement + Assumptions ---')
p1 = draft_phase1(draft_path, problem_text, model_info, paper_keywords,
                   algorithms_used=algos, topic=topic, trace=trace)
print(f'  Sections: {p1}')

# Phase 2: Model Building
print('\n--- Phase 2: Model Building + Algorithm ---')
p2 = draft_phase2(draft_path, model_info, algorithms_used=algos,
                   topic=topic, trace=trace, visual_assets=visual_assets,
                   matlab_code=script_path.read_text('utf-8'))
print(f'  Chars: {len(p2)}')

# Phase 3: Analysis + Evaluation
print('\n--- Phase 3: Results Analysis + Evaluation ---')
p3 = draft_phase3(draft_path, results_summary, model_info,
                   topic=topic, trace=trace, visual_assets=visual_assets)
print(f'  Chars: {len(p3)}')

# Assemble final paper
final_path = assemble_paper(
    draft_path, year, label, results_data=results_summary, verify=False,
)
final_text = final_path.read_text('utf-8')
print(f'\nFinal paper: {final_path.name} ({len(final_text)} chars)')

# Agent5 runs before the final fact gate, so any rewrite is re-verified.
from agent5 import expand_and_polish_paper_parallel
final_path, polish_stats = expand_and_polish_paper_parallel(
    final_path, model_info=model_info, visual_assets=visual_assets, trace=trace,
)
final_text = final_path.read_text('utf-8')
print(f'Polished paper: {polish_stats["final_len"]} chars')

# ═══════════════════════════════════════
# Fact Verification
# ═══════════════════════════════════════
if results_summary:
    print('\n' + '=' * 50)
    print('Fact Verification (FactVerifier)')
    print('=' * 50)
    from FactVerifier import validate_and_fix
    final_text, report = validate_and_fix(
        final_text, results_summary, final_path, trace=trace,
    )
    print(f'  Score: {report.get("score", "?")}/100')
    print(f'  Passed: {report.get("passed", False)}')
    violations = report.get('violations', [])
    if violations:
        print(f'  Violations: {len(violations)}')
        for v in violations[:5]:
            print(f'    - [{v.get("type", "?")}] {v.get("detail", "?")[:100]}')

# ═══════════════════════════════════════
# Summary
# ═══════════════════════════════════════
trace.close()
print('\n' + '=' * 50)
print('PIPELINE COMPLETE')
print('=' * 50)
print(f'MATLAB script: {script_path}')
print(f'Draft: {draft_path}')
print(f'Final paper: {final_path}')
figs = list(ws_dir.glob('figure*.png'))
print(f'Figures ({len(figs)}): {[f.name for f in figs]}')
print(f'Trace: {ws_dir / f"{year}_{label}_trace.jsonl"}')
