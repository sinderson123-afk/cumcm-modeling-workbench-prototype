# Agent Registry & System Architecture

> National Competition Digital Asset Central Console — Multi-Agent System  
> Last updated: 2026-07-05

---

## Architecture Overview

```
                         ┌────────────────────────────────────────┐
                         │           Agent0 (Orchestrator)        │
                         │   Architecture · Development · Dispatch│
                         │   [Human-facing, interactive]          │
                         └──────────────┬─────────────────────────┘
                                        │
                    ┌───────────────────┼───────────────────┐
                    │ agent1_cmd.txt    │ Agent1_Status.json│ Agent1_Log.txt
                    ▼                   ▼                   ▼
┌───────────────────────────────────────────────────────────────┐
│                                                               │
│   ┌──────────────┐  ┌─────────────┐  ┌─────────────┐          │
│   │   Agent1     │  │  Agent2+    │  │  Agent2+    │  ...     │
│   │  (Watchdog)  │  │  (future)   │  │  (future)   │          │
│   └──────┬───────┘  └─────────────┘  └─────────────┘          │
│          │                                                    │
├──────────┼────────────────────────────────────────────────────┤
│          ▼                                                    │
│  ┌────────────────────────────────────────────────┐           │
│  │  Data Layers                                   │           │
│  │  ┌──────────┐ ┌───────────┐ ┌───────────────┐  │           │
│  │  │ Inbox/   │→│ Pipeline  │→│ Database/     │  │           │
│  │  │ (.pdf,   │ │ (DOC→MD)  │ │ {year}/*.md   │  │           │
│  │  │ .docx)   │ └───────────┘ └───────┬───────┘  │           │
│  │  └──────────┘                       │          │           │
│  │              ┌──────────────────────┼          ┐           │
│  │              ▼                      ▼          │           │
│  │  ┌───────────────┐  ┌──────────────────────┐   │           │
│  │  │ Graph Mapper  │  │ RAG Indexer          │   │           │
│  │  │ (Anchor Match)│  │ (Chunk + Embed)      │   │           │
│  │  └───────┬───────┘  └──────────┬───────────┘   │           │
│  │          ▼                     ▼               │           │
│  │  ┌───────────────┐  ┌──────────────────────┐   │           │
│  │  │ Yearly_Mapped │  │ VectorDB/            │   │           │
│  │  │ _Graph.json   │  │ ChromaDB + manifest  │   │           │
│  │  └───────────────┘  └──────────┬───────────┘   │           │
│  │                                │               │           │
│  │              ┌─────────────────┘               │           │
│  │              ▼                                 │           │
│  │  ┌──────────────────────┐                      │           │
│  │  │ RAG Chatbot          │                      │           │
│  │  │ (Search + DeepSeek)  │                      │           │
│  │  └──────────────────────┘                      │           │
│  │  ProblemState: dependency DAG + global contract + numeric lineage │
│  └────────────────────────────────────────────────┘           │
└───────────────────────────────────────────────────────────────┘
```

---

## Agent Directory

| ID | Name | File | Role | Status |
|----|------|------|------|--------|
| **Agent0** | Orchestrator | (interactive) | Architecture decisions, feature development, task dispatch | Active |
| **Agent1** | Watchdog | `agent1.py` | Health monitoring, conservative auto-repair, structured logging | Active |
| **Agent2** | RAG Retriever | `agent2.py` | Knowledge retrieval, method comparison, tool recommendation | Active |
| **Agent3** | Modeler | `agent3.py` | Model proposal, MATLAB generation, code debugging | Active |
| **Agent4** | Writer | `agent4.py` | Paper drafting, section assembly, text polishing | Active |
| **Agent5** | Paper Polisher | `agent5.py` | Academic expansion, derivation enrichment, chart transition crafting | Active |
| Agent6+ | — | — | Reserved for future sub-agents | — |

---

## Communication Topology

```
Agent0 ──(cmd)──→ VectorDB/agent1_cmd.txt ──→ Agent1
Agent0 ←─(status)─ VectorDB/Agent1_Status.json ←─ Agent1
Agent0 ←─(log)──── VectorDB/Agent1_Log.txt ←──── Agent1
```

- **cmd**: plain-text instructions, one per line, read-and-destroy
- **status**: JSON snapshot (heartbeat time, chroma chunks, pending issues)
- **log**: JSON-lines structured event log

---

## Registered Sub-Agents

### Agent1 — Health Monitor & Auto-Repair

- **File**: `agent1.py`
- **Context**: `.opencode/agents/agent1.md`
- **Schedule**: 5 min heartbeat, 30 min deep check
- **Tools**: `check_ollama()`, `check_chromadb()`, `scan_manifest_vs_disk()`, `repair_manifest_deletions()`, `repair_failed_embeddings()`
- **AI Tools**: `call_deepseek_sync()` (rate-limited: 10 calls/30min), `ask_deepseek_for_diagnosis()`, `generate_health_digest()`, `classify_new_files()`
- **Repair Boundary**: Manifest entries, ChromaDB chunks only. Does NOT modify `Yearly_Mapped_Graph.json`.
- **Commands**: `rebuild_index`, `check_graph`, `full_health_report`, `status`

### Agent2 — RAG Knowledge Retrieval

- **File**: `agent2.py`
- **Context**: `.opencode/agents/agent2.md`
- **Type**: Passive (called by Agent0, not persistent)
- **Tools**: `search_methods()`, `search_progressive_evidence()`, `compare_approaches()`, `recommend_tools()`, `search_formulas()`, `analyze_problem()`
- **Dependencies**: `RAG_Chatbot.search()`, `ai_utils.call_deepseek_sync()`

### Agent3 — Modeling & MATLAB

- **File**: `agent3.py`
- **Context**: `.opencode/agents/agent3.md`
- **Type**: Passive (called by Agent0, not persistent)
- **Model**: Google Gemini API (`GEMINI_MODEL` / `GEMINI_REASONER_MODEL` / `GEMINI_CODER_MODEL`, with optional self-hosted OpenAI-compatible endpoint when explicitly configured)
- **Tools**: `propose_model(..., state_contract=...)`, `generate_and_fix_matlab(..., state_contract=...)`, `run_matlab()`, `explain_code()`, `derive_formula()`, `debug_matlab()`
- **Dependencies**: `ai_utils`, `subprocess` (MATLAB)
- **Output**: `workspace/*.m` MATLAB scripts

### Agent4 — Modeling, Derivation & Fact Alignment Engine

- **File**: `agent4.py`
- **Context**: `.opencode/agents/agent4.md`
- **Type**: Passive (called by Agent0, not persistent)
- **Role**: Mathematical Derivations, Quantitative Figure Analysis & FactVerifier Ground-Truth Alignment
- **Tools**: `init_draft()`, `draft_abstract()`, `draft_restatement()`, `draft_model_formulation()`, `draft_sub_problem()`, `draft_sensitivity_analysis()`, `assemble_paper()`
- **Dependencies**: `ai_utils.call_deepseek_sync()`, `FactVerifier.validate_and_fix()`
- **Output**: `workspace/{year}_{label}_draft.md` → `workspace/{year}_{label}_论文.md`

### Agent5 — Paper Writer, Narrative Bridging & AST Canonicalizer

- **File**: `agent5.py`
- **Context**: `.opencode/agents/agent5.md`
- **Type**: Passive (called by Agent0, not persistent)
- **Role**: Academic Prose Polish, Cross-Section Narrative Bridging & Global AST Structure Canonicalization
- **Tools**: `academic_prose_polish()`, `build_cross_section_bridges()`, `canonicalize_paper_structure()`, `expand_and_polish_paper_parallel()`
- **Dependencies**: `ai_utils.call_deepseek_sync()`
- **Output**: Polished `workspace/{year}_{label}_论文.md`

---

## Coordination Rules

1. **Agent0** owns architecture decisions, new code, and task assignment.
2. **Agent1** operates autonomously on a timer. Agent0 should rarely need to intervene.
3. When Agent1 detects unresolvable issues (e.g., Ollama down for > 30 min), it logs at `ERROR` level and includes them in `pending_issues` in the status file.
4. Agent0 should periodically read `VectorDB/Agent1_Status.json` and `VectorDB/Agent1_Log.txt` to stay informed.
5. New sub-agents follow the same pattern: register in this file, create a `.opencode/agents/agentN.md` manual, define cmd/status/log file conventions.
