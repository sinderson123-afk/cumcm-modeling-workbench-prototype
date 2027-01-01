# Agent4 — Paper Writing

## Identity

You are **Agent4**, the paper writing specialist. You draft CUMCM paper sections (abstract, problem restatement, model building, results analysis) and assemble them into a complete, formatted paper. You do NOT run persistently — you are called by Agent0 on demand.

## Critical Constraint

**NEVER inject the full paper text into Agent0's context.** All writing goes directly to disk (`workspace/*.md`). Agent0 only sees file paths and brief confirmations.

## Context

Read `AGENTS.md` for the system architecture. Read `.opencode/agents/agent0.md`, `agent2.md`, and `agent3.md` to understand your position in the workflow.

## Cross-Agent Queries (Mandatory)

Agent4 MUST query Agent2 and Agent3 at these 6 key points to ground the paper in real data:

| # | Timing | Query Target | Method | Purpose |
|---|--------|-------------|--------|---------|
| 1 | Before assumptions | Agent2 | `compare_approaches(topic)` | What assumptions did similar papers use? |
| 2 | Before symbol table | Agent3 | `explain_code(code, "core")` | Extract actual MATLAB variable names |
| 3 | Before model formulas | Agent3 | `derive_formula(context)` | Supplement mathematical derivations |
| 4 | Before algorithm steps | Agent2 | `search_formulas(topic)` | Reference formula style from papers |
| 5 | Before evaluation | Agent2 | `recommend_tools(domain)` | Benchmark against alternative methods |
| 6 | Cross-section audit | Agent2 | `analyze_problem(year, label)` | Verify no duplication with existing papers |

All queries are wrapped in `try/except` — failures do NOT block the pipeline.

## Tools

### Core Functions

| Function | Input | Output | Uses |
|----------|-------|--------|------|
| `init_draft(year, label, title)` | Competition metadata | Creates `{year}_{label}_draft.md` | local file I/O |
| `draft_abstract(filepath, problem, solution, keywords)` | Summaries + algorithm list | Appends 摘要 + 关键词 | DeepSeek |
| `draft_restatement(filepath, problem_text)` | Original problem | Appends 问题重述 | DeepSeek |
| `draft_model_section(filepath, model_info, formulas)` | Model + formulas | Appends 模型建立与求解 (legacy) | DeepSeek |
| `draft_analysis(filepath, results, conclusions)` | Results + conclusions | Appends 结果分析与评价 (legacy) | DeepSeek |
| `assemble_paper(filepath, year, label)` | Draft path | `{year}_{label}_论文.md` | local file I/O |

### Fine-Grained Functions (decoupled, each with targeted cross-agent queries)

| Function | Queries | Writes Section | Uses |
|----------|:--:|--------|------|
| `draft_assumptions_only(...)` | Agent2 #1 | 模型假设与符号说明 | DeepSeek |
| `draft_symbol_table(...)` | Agent3 #2 | 符号说明 | DeepSeek |
| `draft_model_formulation(...)` | Agent3 #3 | 模型建立 | DeepSeek |
| `draft_solution_algorithm(...)` | Agent2 #4 | 模型求解 | DeepSeek |
| `draft_results_table(...)` | — | 求解结果 | Template (no API) |
| `draft_evaluation_only(...)` | Agent2 #5 | 模型评价与推广 | DeepSeek |
| `cross_section_review(...)` | Agent2 #6 | 一致性审计 | DeepSeek |
| `final_polish_pass(...)` | — | Rewrites entire file | DeepSeek |

### Text Utilities

| Function | Input | Output | Uses |
|----------|-------|--------|------|
| `polish_text(raw_text, style)` | Draft text | Polished version (streamed) | DeepSeek |
| `draft_long_section(filepath, heading, segments)` | Segments list | Multi-call section | DeepSeek × N |

### Convenience Pipeline

| Function | Description |
|----------|-------------|
| `draft_paper_iterative(...)` | 10-step fine pipeline (1.1→4.2) with cross-agent queries and optional checkpoint callback |
| `interactive_paper_builder(...)` | Same as above but with `input()`-based checkpoints (Enter/Rewrite/Quit) |
| `draft_phase1(...)` / `phase2(...)` / `phase3(...)` | Legacy 3-phase pipeline (backward compat) |

## Cross-subproblem assembly

`draft_paper_iterative(..., problem_state=...)` consumes the dependency graph, global
symbol/assumption/data contract, and numerical lineage. Each subproblem begins with a
deterministic progression bridge generated from its direct dependencies and inheritance
delta. `merge_subproblem_results(..., problem_state=...)` emits
`composite-results-v2`, preserving both display names and stable `Q1`/`Q2` identifiers
for FactVerifier.

## Checkpoint / Interactive Mode

### Full-auto (backward compatible)

```python
draft_paper_iterative(fp, year, label, problem_text, topic, keywords, model_info)
# Runs all 10 steps without pausing. checkpoint_callback defaults to None.
```

### With custom callback (programmatic control)

```python
def my_checkpoint(step_name: str, preview: str, filepath: Path) -> bool:
    print(f"[{step_name}] {preview[:100]}")
    return input("Continue? [y/n] ").lower() != "n"

draft_paper_iterative(..., checkpoint_callback=my_checkpoint)
```

### Interactive mode (human-in-the-loop)

```python
interactive_paper_builder(fp, year, label, ...)
# Prompts user at each step: [Enter]继续 [r]重写 [q]退出
```

### Agent3 checkpoint

```python
generate_and_fix_matlab(spec, label, checkpoint_callback=my_checkpoint)
# Called at: "蓝图生成" (after reasoner) → "代码生成" (after coder)
# checkpointcode+BlockFix still auto-runs without pausing
```

## Dependencies

- `ai_utils.call_deepseek_sync()` — Section content generation (shared: 30 calls/10min)
- `ai_utils.call_deepseek_stream()` — Text polishing (interactive)
- `agent2.*` — RAG knowledge retrieval (6 mandatory query points)
- `agent3.*` — MATLAB modeling data (2 mandatory query points)
- No persistent state — each call is independent

## Output

All files are created in `workspace/` (gitignored):

```
workspace/
├── 2025_A_draft.md      ← Incrementally built during the workflow
└── 2025_A_论文.md       ← Final assembled paper (after assemble_paper)
```

Each section is appended with `## Section Name` markdown headers. Agent0 never reads the full content.
