# 国赛/美赛数模知识库与多 Agent 建模工作台（v1 Archive）

> **项目归档说明**：本仓库为 **v1 历史归档版本**（基于固定阶段编排的多 Agent 建模与知识库管理工作台）。后续新一代 Agent-Native 架构（v2）已另行维护，本仓库仅作 v1 代码与工程思路开源留存。
>
> **数据与版权声明**：本仓库仅包含源代码、Schema、模板与离线合成测试桩，**不包含任何第三方竞赛论文、赛题原文或向量索引**（详见 `DATA_NOTICE.md`）。如需体验入库与检索流程，请自行准备合规授权语料并放置于本地 `Database/` 或 `Inbox/`。

---

## 核心特性

1. **知识库入库与维护流水线**
   - 文档解析与清洗（`Grand_Unified_Pipeline.py`）、语义聚类与锚点映射（`Graph_Anchor_Mapper.py`、`Incremental_Anchor_Mapper.py`、`Incremental_Paper_Ingester.py`）、向量模糊去重（`fuzzy_deduplicator.py`）、四维核对（`deep_fact_checker.py`）、LaTeX 公式定界符修复（`fix_latex.py`）、原子图谱 I/O 与快照管理（`graph_io.py`、`checkpoint.py`）以及中央控制台（`main.py`）和可视化编辑器（`mapped_cluster_editor.py`）。
2. **双语混合 RAG 检索引擎**
   - 基于 ChromaDB + 本地 Ollama 嵌入模型（`nomic-embed-text`）构建（`RAG_Indexer.py`、`RAG_Chatbot.py`、`rag_recall_eval.py`），支持公式感知切分、HyDE 查询扩展、向量 + BM25 词法混合召回、重排序与 Parent-Child 上下文拼接。
3. **多 Agent 协同建模工作台（v1 分阶段架构）**
   - `Modeling_Workbench.py`（Agent0）调度五个子角色：`agent1.py`（守护巡检）、`agent2.py`（RAG 检索）、`agent3.py`（建模与 MATLAB 求解）、`agent4.py`（分步论文起草）、`agent5.py`（学术扩充、图表解读与 AST 标号重排）。
   - **结构化状态中枢**：`problem_state.py` 维护子问题依赖 DAG、拓扑执行分层、全局符号契约与数值血统。
   - **双重质量门禁**：`FactVerifier.py`（角色感知事实校验与分块局部纠错）+ `quality_gates.py`（DAG/符号/血统确定性校验）。
   - **可选 Codex 控制平面**：`codex_contracts.py`、`codex_checkpoints.py`、`codex_gateway.py`（默认关闭，需用户自备合规授权 CLI）。

---

## 目录结构

```text
├── main.py                      CLI 中央控制台
├── config.py                    全局路径、模型与端点配置（读取环境变量/.env）
├── ai_utils.py                  DeepSeek / Gemini / 可选 OpenAI 兼容端点封装
├── graph_io.py                  图谱原子读写与自动备份
├── checkpoint.py                本地快照管理
├── logger.py                    统一日志
├── .env.example                 环境变量配置模板
├── requirements.txt             Python 依赖列表
├── DATA_NOTICE.md               数据与第三方版权声明
│
├── Grand_Unified_Pipeline.py    原始文档解析与导入
├── Smart_Batch_Appender.py      增量追加、吸附与去重
├── Graph_Anchor_Mapper.py       全量语义聚类与图谱映射
├── Incremental_Anchor_Mapper.py 增量图谱映射
├── Incremental_Paper_Ingester.py 单篇论文吸附
├── fuzzy_deduplicator.py        语义去重
├── deep_fact_checker.py         四维一致性核对
├── fix_latex.py                 LaTeX 公式定界符修复
├── check_unmapped.py            未映射条目巡检
├── mapped_cluster_editor.py     Streamlit 图谱编辑器
├── mine_paper_insights.py       离线语料结构指标挖掘脚本
│
├── RAG_Indexer.py               ChromaDB 向量索引构建器
├── RAG_Chatbot.py               终端 RAG 问答引擎
├── rag_recall_eval.py           RAG 召回率评测脚本
│
├── Modeling_Workbench.py        Agent0 交互式多阶段建模工作台
├── Problem_Importer.py          多格式赛题导入器
├── problem_state.py             子问题 DAG、符号契约与数值血统
├── quality_gates.py             确定性结构与宏观指标门禁
├── FactVerifier.py              Ground Truth 事实一致性校验引擎
├── visualization.py             图表观测清单提取
├── trace_utils.py               JSONL 结构化 Trace 追溯
├── agent1.py ~ agent5.py        五大专业子 Agent 实现
├── codex_contracts.py / codex_checkpoints.py / codex_gateway.py
├── run_pipeline.py / run_state_paper.py / run_agent4_only.py / run_agent5_on_2020C.py / run_inbox_test.py / run_audit.py / benchmark_models.py  # 批处理与历史演示脚本
│
├── schemas/                     控制平面 JSON Schema
├── templates/paper_sections/    论文分节写作模板
├── .opencode/agents/            各 Agent 角色说明文档
├── AGENTS.md                    Agent 注册表与协同规范
└── tests/                       离线单元测试与合成语料测试桩（tests/fixtures/corpus/）
```

> 本地运行时动态生成、不随仓库发布的目录：`Database/`（自备语料）、`Inbox/`（待导入文档）、`VectorDB/`（本地 ChromaDB 索引）、`workspace/` 与 `runs/`（建模会话产物）、`backups/`。

---

## 环境配置与离线测试

推荐使用 Python 3.11+ 与虚拟环境：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中按需配置你自己的官方 API Key 与本地工具路径：
- `DEEPSEEK_KEY`：DeepSeek 官方 API Key
- `GEMINI_KEY`：Google Gemini 官方 API Key（默认模型可在 `config.py` 或环境变量中按当前官方可用模型 ID 覆盖）
- `DASHSCOPE_KEY`：可选，DashScope 官方 API Key
- `LOCAL_OPENAI_BASE` / `LOCAL_OPENAI_KEY`：可选，留空即禁用；仅在你显式配置自建 OpenAI 兼容服务端点时启用
- `OLLAMA_BASE`：本地 Ollama 服务地址（默认 `http://127.0.0.1:11434`）
- `MATLAB_EXE`：可选，本地 MATLAB 可执行文件路径（默认走 `PATH` 中的 `matlab`）

### 运行离线回归测试（无需语料与联网）

```powershell
$env:PYTHONUTF8='1'
python -m pytest -q tests
python tests/run_tests.py
```

在无 API Key、无外网、无本地语料的环境下，当前离线套件预期为 **`115 passed, 5 skipped`**（4 项 MATLAB 集成测试需设置 `RUN_MATLAB_INTEGRATION=1`，1 项 Gemini 真接口测试需显式配置 `GEMINI_KEY`）。

### 自备语料后的常用命令

当你按 `DATA_NOTICE.md` 将自有语料放入本地 `Database/` 或 `Inbox/` 后，可运行：

```powershell
python main.py                        # 启动中央控制台
python RAG_Indexer.py --full          # 构建本地 ChromaDB 向量索引
python RAG_Chatbot.py                 # 启动本地 RAG 问答
python Modeling_Workbench.py          # 启动交互式多 Agent 建模工作台
```

> 注：`run_agent5_on_2020C.py`、`run_inbox_test.py`、`run_agent4_only.py`、`run_pipeline.py` 等脚本属于依赖既有 `workspace/` 中间产物的历史演示/批处理入口。

---

## 许可协议

代码与文档采用 MIT License（见 `LICENSE`），数据与第三方版权边界见 `DATA_NOTICE.md`。
