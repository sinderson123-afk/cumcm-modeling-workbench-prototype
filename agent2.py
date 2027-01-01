"""
agent2.py — Agent2: RAG Knowledge Retrieval
=============================================
Retrieves relevant papers, methods, formulas from ChromaDB,
and synthesizes results via DeepSeek for Agent0's modeling workflow.

Functions are stateless — each call is independent.
AI synthesis uses ai_utils.call_deepseek_sync().
"""

import sys
import re
import hashlib
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ai_utils import call_deepseek_sync
from RAG_Chatbot import (
    _source_family,
    search as rag_search,
    search_vector as rag_vector_search,
    warmup_retriever,
)


# ═══════════════════════════════════════
# HyDE: Hypothetical Document Embeddings
# ═══════════════════════════════════════

_HYDE_CACHE = {}          # {topic_hash: (timestamp, result)}
_HYDE_CACHE_TTL = 600     # 10 minute cache
_MCM_QUERY_CACHE = {}     # {topic_hash: (timestamp, english_query)}

def generate_hyde_query(question: str, trace=None) -> str:
    """
    Generate a hypothetical academic answer for the user's question,
    then concatenate it with the original question for embedding.

    Caches results for 10 minutes to avoid redundant quota consumption
    when search_methods calls the same topic via multiple angle queries.
    """
    # Check cache
    topic_hash = hash(question.strip().lower())
    cached = _HYDE_CACHE.get(topic_hash)
    if cached:
        cached_ts, cached_result = cached
        if time.time() - cached_ts < _HYDE_CACHE_TTL:
            if trace: trace.log("RAG", "hyde_cache_hit", input=question[:80])
            return cached_result
        else:
            del _HYDE_CACHE[topic_hash]
    prompt = f"""你是一个数学建模专家。请为一个正在寻找参考文献的用户，写一段简短的学术解答。必须包含具体算法名称、数学模型、专业术语。不超过100字。

用户问题：{question}"""

    hypothetical = call_deepseek_sync(prompt, max_tokens=200, system_prompt=(
        "You are a math modeling expert. Write a brief academic response using "
        "specific algorithm names (intlinprog, genetic algorithm, k-means), "
        "mathematical model names (MILP, PDE, SIR), and domain terminology. "
        "Max 100 characters. Output in Chinese."
    ))
    if hypothetical:
        if trace: trace.log("RAG", "hyde_expand", input=question[:80],
                            output_len=len(question) + len(hypothetical), hyde_len=len(hypothetical))
        result = f"{question} {hypothetical}"
        _HYDE_CACHE[topic_hash] = (time.time(), result)
        return result
    if trace: trace.log("RAG", "hyde_expand", input=question[:80], output="fallback")
    return question


def generate_mcm_query(question: str, trace=None) -> str:
    """Generate a concise English-only academic query for MCM/ICM retrieval."""
    topic_hash = hash(question.strip().lower())
    cached = _MCM_QUERY_CACHE.get(topic_hash)
    if cached and time.time() - cached[0] < _HYDE_CACHE_TTL:
        return cached[1]

    deterministic_terms = []
    lowered = question.lower()
    for trigger, translations in _BILINGUAL_QUERY_VOCABULARY.items():
        if trigger.lower() in lowered:
            deterministic_terms.extend(
                term for term in translations if re.search(r"[a-zA-Z]", term)
            )
    deterministic_terms.extend(re.findall(r"[a-zA-Z][a-zA-Z0-9_-]{2,}", question))
    fallback = " ".join(dict.fromkeys(deterministic_terms))

    prompt = f"""Convert the following mathematical-modeling retrieval topic into a concise English search query for MCM/ICM papers.
Include the application domain, model family, objective, constraints, uncertainty, and validation terms when present.
Output English keywords and short noun phrases only, no explanation, at most 45 words.

Topic: {question}"""
    generated = call_deepseek_sync(
        prompt,
        max_tokens=100,
        system_prompt=(
            "You translate mathematical modeling search topics into precise English academic retrieval queries. "
            "Output English keywords only."
        ),
    )
    result = (generated or fallback or "mathematical modeling optimization validation").strip()
    result = re.sub(r"^```(?:text)?\s*|\s*```$", "", result, flags=re.IGNORECASE).strip()
    _MCM_QUERY_CACHE[topic_hash] = (time.time(), result)
    if trace:
        trace.log("RAG", "mcm_query", input=question[:80], output=result[:160])
    return result


_MATH_MODEL_DOMAIN_TERMS = {
    "规划", "优化", "目标函数", "约束条件", "决策变量", "线性规划", "非线性规划", "整数规划",
    "微分方程", "偏微分", "常微分", "灵敏度", "鲁棒性", "收敛性", "拟合", "插值", "回归",
    "退火算法", "遗传算法", "粒子群", "蚁群", "主成分", "因子分析", "聚类", "时间序列",
    "灰色预测", "图论", "最短路径", "动态规划", "排队论", "层次分析", "熵权", "TOPSIS",
    "蒙特卡洛", "马尔可夫", "支持向量机", "神经网络", "随机森林", "决策树", "博弈论"
}
_STOP_WORDS = {"的", "在", "与", "和", "上", "中", "下", "对", "为", "以", "及", "等", "使用", "采用"}

_QUERY_VOCABULARY = {
    "分布鲁棒": ["不确定性", "稳健优化", "情景分析", "最坏情形", "鲁棒性"],
    "机会约束": ["概率约束", "置信水平", "风险约束", "不确定条件"],
    "数据漂移": ["时变数据", "环境变化", "动态更新", "稳定性检验", "外部因素"],
    "样本不平衡": ["类别不均衡", "少数类", "违约样本", "分类偏差", "重采样"],
    "预测优化": ["预测模型", "联合优化", "两阶段", "决策优化", "先预测后决策"],
    "风险预算": ["风险约束", "收益风险权衡", "投资组合", "资源分配"],
    "公平性": ["均衡分配", "公平分配", "资源配置", "多目标规划"],
    "跨领域": ["相似结构", "资源配置", "调度", "定价", "投资组合"],
    "失效": ["模型缺点", "局限性", "误差分析", "适用范围", "敏感性"],
    "反例": ["失败情形", "局限性", "误差来源", "模型缺点"],
}

_BILINGUAL_QUERY_VOCABULARY = {
    "优化": ["optimization", "objective function", "constraints", "decision variables"],
    "规划": ["mathematical programming", "resource allocation"],
    "预测": ["forecasting", "predictive modeling", "time series"],
    "分类": ["classification", "imbalanced learning"],
    "聚类": ["clustering", "unsupervised learning"],
    "风险": ["risk assessment", "risk-aware decision making"],
    "鲁棒": ["robust optimization", "uncertainty quantification", "worst-case analysis"],
    "不确定": ["uncertainty", "stochastic programming", "scenario analysis"],
    "灵敏度": ["sensitivity analysis", "stress testing"],
    "网络": ["network model", "graph theory", "complex networks"],
    "调度": ["scheduling", "routing", "operations research"],
    "评价": ["multi-criteria decision analysis", "performance evaluation"],
    "仿真": ["simulation", "agent-based modeling", "Monte Carlo"],
    "微分方程": ["differential equations", "dynamical system"],
    "博弈": ["game theory", "strategic interaction"],
    "公平": ["fairness", "equity-aware allocation"],
    "失败": ["failure modes", "limitations", "counterexample"],
    "局限": ["limitations", "failure conditions", "model assumptions"],
    "optimization": ["优化", "目标函数", "约束条件"],
    "forecast": ["预测", "时间序列"],
    "robust": ["鲁棒性", "不确定性", "最坏情形"],
    "simulation": ["仿真", "蒙特卡洛"],
}

_LANE_MCM_SHARES = {
    "baseline": 0.25,
    "analogy": 0.70,
    "failure": 0.50,
    "robustness": 0.60,
    "coupling": 0.65,
}

_TRANSFER_PROFILES = {
    "baseline": ["变量定义", "目标函数结构", "基线评价指标"],
    "analogy": ["跨领域结构映射", "约束关系", "求解框架"],
    "failure": ["失效条件", "误差来源", "反例与边界"],
    "robustness": ["不确定集设计", "压力测试", "稳健性验证"],
    "coupling": ["模块接口", "两阶段耦合", "预测—决策闭环"],
    "method_reference": ["模型结构", "算法流程", "验证设计"],
}


def expand_query_vocabulary(query: str) -> str:
    """Map modern terms to legacy Chinese wording and bilingual MCM/ICM vocabulary."""
    additions = []
    query_lower = query.lower()
    for trigger, synonyms in _QUERY_VOCABULARY.items():
        if trigger.lower() in query_lower:
            additions.extend(synonyms)
    if any(term in query for term in ("局限", "缺点", "失败")):
        additions.extend(["模型缺点", "局限性", "误差分析", "适用范围"])
    for trigger, translations in _BILINGUAL_QUERY_VOCABULARY.items():
        if trigger.lower() in query_lower:
            additions.extend(translations)
    additions = [term for term in dict.fromkeys(additions) if term not in query]
    return f"{query} {' '.join(additions)}".strip()


def _competition_of(chunk: dict) -> str:
    competition = str(chunk.get("competition", "") or "").upper()
    if competition in {"CUMCM", "MCMICM"}:
        return competition
    source_path = str(chunk.get("source_path", "")).replace("\\", "/").upper()
    return "MCMICM" if source_path.startswith("MCMICM/") else "CUMCM"


def _evidence_source_key(chunk: dict) -> str:
    source_path = str(chunk.get("source_path", "")).replace("\\", "/").strip().lower()
    if source_path:
        return source_path
    return (
        f"{_competition_of(chunk)}|{chunk.get('year', '')}|"
        f"{_source_family(chunk.get('filename', ''))}"
    )


def _chunk_identity(chunk: dict) -> str:
    return (
        f"{_evidence_source_key(chunk)}|{chunk.get('chunk_index', '')}|"
        f"{chunk.get('heading_path', '')}"
    )


def serialize_evidence(chunk: dict, novelty_lane: str | None = None,
                       retrieval_role: str | None = None) -> dict:
    """Expose a stable, traceable evidence boundary without leaking mutable chunks."""
    source_key = _evidence_source_key(chunk)
    identity = _chunk_identity(chunk)
    source_id = "ev-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    transferable = list(chunk.get("_transferable_aspects") or [])
    non_transferable = list(chunk.get("_non_transferable_aspects") or [
        "论文中的具体数值结果", "题目专属参数", "未经本题数据验证的结论"
    ])
    lane = novelty_lane or str(chunk.get("_evidence_role") or retrieval_role or "baseline")
    score = chunk.get("_rerank_score", chunk.get("_combined_score", chunk.get("score", 0.0)))
    return {
        "source_id": source_id,
        "source_path": chunk.get("source_path") or chunk.get("filename", ""),
        "source_key": source_key,
        "competition": _competition_of(chunk),
        "year": chunk.get("year"),
        "problem_type": chunk.get("problem_type") or chunk.get("problem_label") or "",
        "retrieval_channel": chunk.get("_retrieval_channel", "hybrid_rag"),
        "retrieval_role": retrieval_role or chunk.get("_evidence_role", "method_reference"),
        "method": chunk.get("method") or chunk.get("heading_path") or chunk.get("filename", ""),
        "transferable_idea": "；".join(transferable) or chunk.get("_transfer_rule", "仅迁移方法结构"),
        "non_transferable_values": non_transferable,
        "relevance_score": float(score or 0.0),
        "novelty_lane": lane,
        "conflicts_with": list(chunk.get("conflicts_with") or []),
        "heading_path": chunk.get("heading_path", ""),
        "chunk_index": chunk.get("chunk_index"),
    }


def serialize_evidence_bundle(retrieval: dict) -> list[dict]:
    """Serialize progressive retrieval output while deduplicating stable source IDs."""
    rows = []
    for chunk in retrieval.get("chunks", []):
        rows.append(serialize_evidence(chunk, retrieval_role=retrieval.get("role")))
    for lane, chunks in (retrieval.get("creative_evidence") or {}).items():
        for chunk in chunks:
            rows.append(serialize_evidence(chunk, novelty_lane=lane,
                                           retrieval_role=retrieval.get("role")))
    unique = {}
    for row in rows:
        unique.setdefault(row["source_id"], row)
    return list(unique.values())


def search_structured_evidence(topic: str, role: str = "foundation",
                               inherited_evidence: list[dict] | None = None,
                               n_methods: int = 8, n_per_lane: int = 2,
                               trace=None) -> dict:
    """New structured API; the existing retrieval APIs remain unchanged."""
    retrieval = search_progressive_evidence(
        topic, role=role, inherited_evidence=inherited_evidence,
        n_methods=n_methods, n_per_lane=n_per_lane, trace=trace,
    )
    return {
        "schema_version": "evidence-bundle-v1",
        "role": role,
        "evidence": serialize_evidence_bundle({**retrieval, "role": role}),
        "inherited_evidence": list(retrieval.get("inherited_evidence") or []),
        "retrieval_policy": dict(retrieval.get("retrieval_policy") or {}),
    }


def _annotate_transferability(chunk: dict, role: str) -> dict:
    """Attach conservative transfer rules without inventing paper-specific claims."""
    chunk["competition"] = _competition_of(chunk)
    chunk["_evidence_role"] = role
    chunk["_transferable_aspects"] = list(
        _TRANSFER_PROFILES.get(role, _TRANSFER_PROFILES["method_reference"])
    )
    chunk["_non_transferable_aspects"] = [
        "论文中的具体数值结果", "题目专属参数", "未经本题数据验证的结论"
    ]
    chunk["_transfer_rule"] = (
        "仅迁移方法结构并用当前题目数据重新估计与验证"
        if chunk["competition"] == "MCMICM"
        else "可作同赛制基线，数值与假设仍须以当前题目验证"
    )
    return chunk


def _select_source_balanced_chunks(chunks: list[dict], top_n: int,
                                   mcm_share: float) -> list[dict]:
    """Apply a soft MCM/ICM quota, falling back cleanly when one corpus is sparse."""
    if top_n <= 0 or not chunks:
        return []
    mcm = [c for c in chunks if _competition_of(c) == "MCMICM"]
    cumcm = [c for c in chunks if _competition_of(c) != "MCMICM"]
    wanted_mcm = min(
        top_n,
        max(1 if mcm_share > 0 and top_n >= 3 else 0, round(top_n * mcm_share)),
    )
    wanted_cumcm = top_n - wanted_mcm
    selected = (
        _select_diverse_chunks(cumcm, top_n=wanted_cumcm)
        + _select_diverse_chunks(mcm, top_n=wanted_mcm)
    )
    seen = {_chunk_identity(c) for c in selected}
    if len(selected) < top_n:
        remainder = [c for c in chunks if _chunk_identity(c) not in seen]
        selected.extend(_select_diverse_chunks(remainder, top_n=top_n - len(selected)))
    selected.sort(
        key=lambda c: c.get(
            "_rerank_score", c.get("_combined_score", c.get("score", 0))
        ),
        reverse=True,
    )
    return selected[:top_n]


def _keyword_score(query: str, text: str) -> float:
    """
    关键词匹配评分 (TF-IDF 简化版 + 领域词库加权)。
    提取查询中的实词，计算在文本中的覆盖率。返回 0.0~1.0 的归一化分值。
    """
    segments = re.findall(r'[\u4e00-\u9fff]{2,16}|[a-zA-Z][a-zA-Z0-9_+-]{2,}', query)
    groups = []
    for raw_segment in segments:
        segment = raw_segment.lower()
        if segment in _STOP_WORDS:
            continue
        variants = [segment]
        if re.fullmatch(r'[\u4e00-\u9fff]+', segment):
            variants.extend(term for term in _MATH_MODEL_DOMAIN_TERMS if term in segment)
            if len(segment) > 4:
                variants.extend(segment[i:i + 2] for i in range(len(segment) - 1))
        groups.append(list(dict.fromkeys(v for v in variants if len(v) >= 2)))

    if not groups:
        return 0.0

    text_lower = text.lower()
    hits = 0.0
    for variants in groups:
        best = 0.0
        for keyword in variants:
            if keyword in text_lower:
                if keyword in _MATH_MODEL_DOMAIN_TERMS:
                    best = max(best, 1.35)
                else:
                    best = max(best, min(1.2, 0.55 + len(keyword) / 8))
        hits += best

    return min(1.0, round(hits / len(groups), 3))


def _hybrid_score(vector_score: float, keyword_score: float,
                   vector_weight: float = 0.7) -> float:
    """混合评分: 向量相似度 + 关键词匹配 (可调权重)"""
    return vector_score * vector_weight + keyword_score * (1 - vector_weight)


def search_methods(topic: str, n: int = 5, year_min: int | None = None,
                   year_max: int | None = None, category: str | None = None,
                   trace=None, mcm_share: float = 0.25) -> list[dict]:
    """
    Retrieve Top-N papers with hybrid search (vector + keyword) and optional metadata filters.
    """
    chunks = search_multi_angle(topic, n=15, year_min=year_min, year_max=year_max, category=category, trace=trace)
    total_before = len(chunks)

    # ── Hybrid: 附加关键词评分 ──
    for c in chunks:
        searchable_text = (
            f"{c.get('filename', '')} {c.get('heading_path', '')} "
            f"{c.get('text', '')}"
        )
        kw = _keyword_score(expand_query_vocabulary(topic), searchable_text)
        c["_kw_score"] = round(kw, 3)
        vec = c.get("score", 0)
        c["_hybrid_score"] = round(_hybrid_score(vec, kw), 4)

    # 按混合分重排
    chunks.sort(key=lambda x: x.get("_hybrid_score", 0), reverse=True)

    filtered = filter_chunks(chunks)
    candidate_pool = list(filtered)
    candidate_ids = {_chunk_identity(c) for c in candidate_pool}
    # Always expose the best few rows from each corpus to the quota selector,
    # even when one language falls just below the global soft threshold.
    for competition in ("CUMCM", "MCMICM"):
        extras = [c for c in chunks if _competition_of(c) == competition]
        extras.sort(key=lambda c: c.get("_combined_score", c.get("_hybrid_score", 0)), reverse=True)
        for chunk in extras[:max(2, n)]:
            identity = _chunk_identity(chunk)
            if identity not in candidate_ids:
                candidate_ids.add(identity)
                candidate_pool.append(chunk)
    balanced_candidates = _select_source_balanced_chunks(
        candidate_pool,
        top_n=min(len(candidate_pool), max(n * 3, n)),
        mcm_share=mcm_share,
    )
    rerank_pool = _rerank_with_deepseek(
        topic,
        balanced_candidates,
        top_n=max(n, min(len(balanced_candidates), n * 2)),
        max_candidates=max(10, n * 3),
    )
    reranked_ids = {_chunk_identity(c) for c in rerank_pool}
    rerank_pool.extend(
        c for c in balanced_candidates if _chunk_identity(c) not in reranked_ids
    )
    reranked = _select_source_balanced_chunks(
        rerank_pool, top_n=n, mcm_share=mcm_share
    )
    for chunk in reranked:
        _annotate_transferability(chunk, "method_reference")
    with_context = _attach_adjacent_chunks(reranked)
    if trace: trace.log("RAG", "search", input=topic[:80],
                        total_retrieved=total_before, filter_passed=len(filtered),
                        reranked=len(reranked), with_parent=len(with_context),
                        top_score=reranked[0].get("score", 0) if reranked else 0)
    return with_context


def search_creative_evidence(topic: str, n_per_lane: int = 3,
                             trace=None) -> dict[str, list[dict]]:
    """
    Retrieve a balanced evidence portfolio for creative model design.

    Each lane is queried independently so highly similar same-topic papers cannot
    suppress cross-domain analogies, failure evidence, or robust alternatives.
    """
    mcm_topic = generate_mcm_query(topic, trace=trace)
    lanes = {
        "baseline": f"{topic} 主流模型 基线方法 目标函数 约束 baseline model formulation",
        "analogy": f"{topic} 资源配置 定价 调度 投资组合 相似结构 cross-domain analogy resource allocation",
        "failure": f"{topic} 模型缺点 局限性 误差分析 失败情形 limitations failure modes counterexample",
        "robustness": f"{topic} 不确定性 稳健优化 情景分析 最坏情形 robust optimization stress testing",
        "coupling": f"{topic} 预测模型 联合优化 两阶段 决策优化 predict-then-optimize integrated modeling",
    }
    portfolio = {}
    for lane, lane_query in lanes.items():
        expanded = f"{expand_query_vocabulary(lane_query)} {mcm_topic}".strip()
        candidates = rag_search(expanded, n=max(12, n_per_lane * 4))
        for chunk in candidates:
            searchable = (
                f"{chunk.get('filename', '')} {chunk.get('heading_path', '')} "
                f"{chunk.get('text', '')}"
            )
            keyword = _keyword_score(lane_query, searchable)
            chunk["_kw_score"] = keyword
            chunk["_hybrid_score"] = round(
                _hybrid_score(chunk.get("score", 0), keyword, vector_weight=0.6), 4
            )
            chunk["_combined_score"] = round(
                chunk["_hybrid_score"] + chunk_quality_score(chunk) * 0.25, 4
            )
            chunk["_creative_lane"] = lane
            chunk["_lane_query"] = lane_query

        candidates.sort(key=lambda c: c.get("_combined_score", 0), reverse=True)
        pool = [c for c in candidates if c.get("_combined_score", 0) >= 0.48]
        if len(pool) < n_per_lane:
            pool = candidates[:max(n_per_lane, len(pool))]
        pool_ids = {_chunk_identity(c) for c in pool}
        for competition in ("CUMCM", "MCMICM"):
            source_rows = [c for c in candidates if _competition_of(c) == competition]
            for chunk in source_rows[:n_per_lane]:
                if _chunk_identity(chunk) not in pool_ids:
                    pool_ids.add(_chunk_identity(chunk))
                    pool.append(chunk)
        selected = _select_source_balanced_chunks(
            pool, top_n=n_per_lane, mcm_share=_LANE_MCM_SHARES[lane]
        )
        portfolio[lane] = [_annotate_transferability(c, lane) for c in selected]

    if trace:
        trace.log(
            "RAG", "creative_evidence",
            input=topic[:80],
            lanes={lane: len(rows) for lane, rows in portfolio.items()},
        )
    return portfolio


def format_creative_evidence(portfolio: dict[str, list[dict]],
                             max_chars: int = 6000) -> str:
    """Format the five evidence lanes into an innovation-ready Agent3 context."""
    if not portfolio:
        return ""
    lane_titles = {
        "baseline": "Baseline anchor",
        "analogy": "Cross-domain analogy",
        "failure": "Failure boundary",
        "robustness": "Robust alternative",
        "coupling": "Model coupling opportunity",
    }
    lines = [
        "=== CROSS-CORPUS INNOVATION EVIDENCE (CUMCM + MCM/ICM) ===",
        "Design rule: retain a defensible baseline, combine at least one analogy and one robustness/failure insight, and re-estimate every parameter on the current problem data.",
    ]
    used = sum(len(line) for line in lines)
    for lane in ("baseline", "analogy", "failure", "robustness", "coupling"):
        rows = portfolio.get(lane, [])
        if not rows:
            continue
        header = f"\n## {lane_titles[lane]}"
        if used + len(header) > max_chars:
            break
        lines.append(header)
        used += len(header)
        for row in rows:
            source = _competition_of(row)
            title = str(row.get("filename", "?")).replace(".md", "")
            heading = str(row.get("heading_path", ""))[:100]
            snippet = str(row.get("text", "")).strip().replace("\n", " ")[:380]
            transferable = "、".join(row.get("_transferable_aspects", []))
            block = (
                f"\n- [{source} {row.get('year', '?')}] {title} | {heading}\n"
                f"  Evidence: {snippet}\n"
                f"  Transferable: {transferable}\n"
                f"  Guardrail: {row.get('_transfer_rule', '')}"
            )
            if used + len(block) > max_chars:
                return "\n".join(lines)
            lines.append(block)
            used += len(block)
    return "\n".join(lines)


_PROGRESSIVE_RETRIEVAL_POLICY = {
    "foundation": {"lanes": ("baseline", "robustness"), "mcm_share": 0.15},
    "extension": {"lanes": ("baseline", "analogy", "coupling"), "mcm_share": 0.35},
    "evaluation": {"lanes": ("failure", "robustness", "coupling"), "mcm_share": 0.45},
    "independent": {"lanes": ("baseline", "analogy"), "mcm_share": 0.25},
}


def search_progressive_evidence(topic: str, role: str = "foundation",
                                inherited_evidence: list[dict] | None = None,
                                n_methods: int = 8, n_per_lane: int = 2,
                                trace=None) -> dict:
    """Retrieve evidence for a subproblem's role while preserving upstream choices.

    Inherited sources remain explicit contract entries and are excluded from the
    newly retrieved set.  This prevents later subproblems from silently replacing
    a method selected and justified upstream.
    """
    normalized_role = role if role in _PROGRESSIVE_RETRIEVAL_POLICY else "extension"
    policy = _PROGRESSIVE_RETRIEVAL_POLICY[normalized_role]
    inherited = list(inherited_evidence or [])
    inherited_sources = {
        str(row.get("source_path") or row.get("filename", "")).replace("\\", "/").lower()
        for row in inherited if isinstance(row, dict)
    }

    methods = search_methods(
        topic, n=n_methods, trace=trace, mcm_share=policy["mcm_share"]
    )
    creative_all = search_creative_evidence(topic, n_per_lane=n_per_lane, trace=trace)
    creative = {
        lane: rows for lane, rows in creative_all.items() if lane in policy["lanes"]
    }

    def is_new(row: dict) -> bool:
        source = str(row.get("source_path") or row.get("filename", ""))
        return source.replace("\\", "/").lower() not in inherited_sources

    methods = [row for row in methods if is_new(row)]
    creative = {lane: [row for row in rows if is_new(row)] for lane, rows in creative.items()}
    return {
        "role": normalized_role,
        "retrieval_policy": {
            "lanes": list(policy["lanes"]),
            "mcm_share": policy["mcm_share"],
            "inheritance_rule": "retain_upstream_evidence_and_add_only_role_specific_evidence",
        },
        "inherited_evidence": inherited,
        "chunks": methods,
        "creative_evidence": creative,
    }


# ═══════════════════════════════════════
# Enhanced RAG: multi-angle parallel search + HyDE + soft filter + quality scoring
# ═══════════════════════════════════════

def search_multi_angle(topic: str, n: int = 10, year_min: int | None = None,
                       year_max: int | None = None, category: str | None = None,
                       trace=None) -> list[dict]:
    """
    Search from multiple semantic angles concurrently via ThreadPoolExecutor, each expanded via HyDE.
    Supports filtering by year_min, year_max, and category.

    Returns deduplicated list sorted by relevance score.
    """
    import concurrent.futures

    readiness = warmup_retriever()
    if not readiness.get("ok"):
        if trace:
            trace.log("RAG", "warmup_failed", error=readiness.get("error", "")[:160])
        return []

    expanded_topic = expand_query_vocabulary(topic)
    mcm_query = generate_mcm_query(topic, trace=trace)
    queries = [
        f"{expanded_topic} 基线 模型 方法",
        f"{expanded_topic} 算法 求解 实现",
        f"{expanded_topic} 约束 假设 目标函数",
        f"{expanded_topic} 相似结构 资源配置 调度 定价 跨领域类比",
        f"{expanded_topic} 模型缺点 局限性 误差分析 失败情形",
    ]

    def _passes_filters(chunk: dict) -> bool:
        try:
            chunk_year = int(chunk.get("year", 0) or 0)
        except (TypeError, ValueError):
            chunk_year = 0
        if year_min is not None and chunk_year and chunk_year < year_min:
            return False
        if year_max is not None and chunk_year and chunk_year > year_max:
            return False
        if category and category.upper() not in str(chunk.get("filename", "")).upper():
            return False
        return True

    # Run lexical+vector fusion once on the explicit corpus-aware query.  The
    # semantic angle workers below use vector search only, avoiding five full
    # scans of the 19k-chunk lexical cache.
    all_chunks = [c for c in rag_search(expanded_topic, n=n) if _passes_filters(c)]
    for chunk in rag_search(mcm_query, n=max(n, 20)):
        if _passes_filters(chunk) and _chunk_identity(chunk) not in {
            _chunk_identity(existing) for existing in all_chunks
        }:
            all_chunks.append(chunk)
    seen = {_chunk_identity(c) for c in all_chunks}

    # Generate ONE HyDE expansion and reuse for all angle queries
    hyde_expanded = generate_hyde_query(expanded_topic, trace=trace)

    def _query_single_angle(q: str) -> list[dict]:
        expanded = f"{q} {hyde_expanded}"
        return rag_vector_search(expanded, n=n)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
        futures = [executor.submit(_query_single_angle, q) for q in queries]
        for fut in concurrent.futures.as_completed(futures):
            try:
                results = fut.result()
                for c in results:
                    if not _passes_filters(c):
                        continue

                    key = _chunk_identity(c)
                    if key not in seen:
                        seen.add(key)
                        all_chunks.append(c)
            except Exception:
                pass

    all_chunks.sort(key=lambda c: c.get("score", 0), reverse=True)
    return all_chunks


def chunk_quality_score(chunk: dict) -> float:
    """
    Score chunk content quality for filtering out noise.

    Penalizes: pure references, empty tables, bibliography sections.
    Rewards: LaTeX formulas, Chinese academic text, abstract sections.

    Returns: float quality adjustment (-1.0 to +1.0)
    """
    text = chunk.get("text", "")
    if not text:
        return -1.0

    quality = 0.0

    # ── Penalties ──

    # Pure bibliography: lines like "[1] Author, Title, Journal..."
    ref_lines = re.findall(r'\[\d+\]\s+\w+[,\.]', text[:200])
    if len(ref_lines) >= 3:
        quality -= 0.4
    elif len(ref_lines) >= 1 and len(text) < 300:
        quality -= 0.2

    # Pure table/data without context
    table_chars = len(re.findall(r'[|│\-+=\u2500-\u257F]', text))
    alpha_chars = len(re.findall(r'[a-zA-Z\u4e00-\u9fff]', text))
    if alpha_chars > 0 and table_chars > alpha_chars * 0.5:
        quality -= 0.3

    # ── Rewards ──

    # LaTeX formulas present
    if re.search(r'\$.*?\$|\\begin\{|\\\\frac|\\\\sum|\\\\int', text):
        quality += 0.25

    # Chinese academic text ratio
    cn_chars = len(re.findall(r'[\u4e00-\u9fff]', text))
    cn_ratio = cn_chars / max(len(text), 1)
    if cn_ratio > 0.3:
        quality += 0.15

    # Abstract or heading-level sections (higher info density)
    # 注意: search() 把 anchor_type 放在顶层，不在 meta 子字典里
    anchor = chunk.get("anchor_type", "")
    if anchor == "abstract":
        quality += 0.2
    elif anchor == "heading":
        quality += 0.1

    return quality


def filter_chunks(chunks: list[dict], prefer_score: float = 0.55,
                  guarantee_top: int = 2) -> list[dict]:
    """
    Filter RAG results with soft threshold fallback.

    - Prefer chunks with score >= prefer_score
    - Apply content quality scoring to penalize noise
    - Guarantee at least guarantee_top results (even if below threshold)
    - Low-relevance fallback chunks are flagged with _low_relevance_warning
    """
    if not chunks:
        return []

    # Combined score: similarity + quality adjustment
    scored = []
    for c in chunks:
        # 优先用混合分(向量0.7+关键词0.3)作为相似度基准；无则回退原始向量分
        sim = c.get("_hybrid_score", c.get("score", 0))
        qual = chunk_quality_score(c)
        combined = sim + qual * 0.3  # Quality weighs 30% of similarity
        c["_combined_score"] = round(combined, 4)
        scored.append(c)

    # Sort by combined score
    scored.sort(key=lambda c: c.get("_combined_score", 0), reverse=True)

    # Filter: prefer high combined score
    high_quality = [c for c in scored if c.get("_combined_score", 0) >= prefer_score]

    if len(high_quality) >= guarantee_top:
        return high_quality

    # Fallback: take top-N regardless of score
    fallback = scored[:guarantee_top]

    for c in fallback:
        if c.get("_combined_score", 0) < prefer_score:
            c["_low_relevance_warning"] = True

    return fallback


def _chunk_features(chunk: dict) -> set[str]:
    """Compact character n-gram representation for diversity selection."""
    text = (
        f"{chunk.get('filename', '')} {chunk.get('heading_path', '')} "
        f"{chunk.get('text', '')[:700]}"
    ).lower()
    compact = re.sub(r'\s+', '', text)
    cn_ngrams = {
        compact[i:i + 3]
        for i in range(max(0, len(compact) - 2))
        if re.search(r'[\u4e00-\u9fff]', compact[i:i + 3])
    }
    english = set(re.findall(r'[a-z][a-z0-9_+-]{2,}', text))
    return cn_ngrams | english


def _feature_similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def _select_diverse_chunks(chunks: list[dict], top_n: int = 5,
                           relevance_weight: float = 0.68) -> list[dict]:
    """MMR selection balancing evidence relevance with method/source diversity."""
    if len(chunks) <= top_n:
        return chunks[:top_n]

    remaining = []
    for chunk in chunks:
        raw_relevance = chunk.get("_rerank_score", chunk.get("_combined_score", chunk.get("score", 0)))
        relevance = float(raw_relevance or 0)
        if relevance > 1:
            relevance /= 10.0
        remaining.append((chunk, min(1.0, relevance), _chunk_features(chunk)))

    selected = []
    selected_features = []
    selected_files = set()
    while remaining and len(selected) < top_n:
        best_index, best_score = 0, float("-inf")
        has_unseen_source = any(
            _evidence_source_key(item[0]) not in selected_files for item in remaining
        )
        for index, (chunk, relevance, features) in enumerate(remaining):
            similarity = max(
                (_feature_similarity(features, prior) for prior in selected_features),
                default=0.0,
            )
            filename = _evidence_source_key(chunk)
            if has_unseen_source and filename in selected_files:
                continue
            source_bonus = 0.08 if filename not in selected_files else -0.18
            mmr = relevance_weight * relevance - (1 - relevance_weight) * similarity + source_bonus
            if mmr > best_score:
                best_index, best_score = index, mmr

        chunk, _, features = remaining.pop(best_index)
        chunk["_selection_score"] = round(best_score, 4)
        selected.append(chunk)
        selected_features.append(features)
        selected_files.add(_evidence_source_key(chunk))

    return selected


def _rerank_with_deepseek(query: str, chunks: list[dict], top_n: int = 5,
                           max_candidates: int = 10) -> list[dict]:
    """
    DeepSeek 重排序：对候选项打分，按相关性重新排序。
    若 Top 1 候选的置信度已较高 (>= 0.80)，熔断短路跳过 LLM 调用，降低延迟与 API 额度消耗。
    """
    if len(chunks) <= top_n:
        return chunks

    candidates = chunks[:max_candidates]
    if len(candidates) <= top_n:
        return candidates

    # ── 高置信度熔断短路 (Short-Circuit) ──
    if candidates[0].get("_combined_score", 0) >= 0.80:
        return candidates[:top_n]

    items = []
    for i, c in enumerate(candidates, 1):
        text = c.get("text", "")[:200].replace("\n", " ")
        year = c.get("year", "?")
        heading = c.get("heading_path", "")[:80]
        items.append(f"[{i}] [{year}] {heading}\n  {text}")

    prompt = f"""Rate each paper snippet's relevance to the query on a scale of 1-10.
Return ONLY numbers in format: "1:8, 2:5, 3:9" (up to {len(items)} items).

QUERY: {query[:200]}

{chr(10).join(items)}

Output format: "1:score, 2:score, ...". No explanations."""

    result = call_deepseek_sync(prompt, max_tokens=100, system_prompt=(
        "You are a relevance rater. Output only comma-separated 'id:score' pairs. No explanations."
    ))
    if not result:
        return chunks

    scores = {}
    for m in re.findall(r'(\d+)\s*[:：]\s*(\d+)', result):
        idx = int(m[0])
        score = min(10, max(1, int(m[1])))
        scores[idx] = score

    if not scores:
        return chunks

    for i, c in enumerate(candidates, 1):
        c["_rerank_score"] = scores.get(i, c.get("score", 0))
    candidates.sort(key=lambda x: x.get("_rerank_score", 0), reverse=True)
    return candidates[:top_n]


def _attach_adjacent_chunks(chunks: list[dict], top_k: int = 3,
                            score_threshold: float = 0.7) -> list[dict]:
    """
    Parent-Child Chunking: 高匹配 chunk 附带同论文的相邻 chunk 作上下文。
    """
    if not chunks:
        return chunks

    high_score = [c for c in chunks[:top_k] if c.get("score", 0) >= score_threshold]
    if not high_score:
        return chunks

    try:
        from RAG_Chatbot import search as raw_search
    except ImportError:
        return chunks

    seen_keys = set()
    for c in chunks:
        seen_keys.add(_chunk_identity(c))

    adjacent = []
    for c in high_score:
        year = str(c.get("year", ""))
        fname = c.get("filename", "")
        chunk_idx = c.get("chunk_index", -1)
        if not fname or chunk_idx < 0:
            continue
        search_q = f"{fname.replace('.md', '')}"
        siblings = raw_search(search_q, n=15)
        for s in siblings:
            if (
                s.get("filename") == fname
                and _competition_of(s) == _competition_of(c)
            ):
                s_idx = s.get("chunk_index", -1)
                if abs(s_idx - chunk_idx) in (1, 2):
                    key = _chunk_identity(s)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        s["_adjacent"] = True
                        s["_parent_chunk"] = c.get("chunk_index")
                        adjacent.append(s)

    return chunks + adjacent


def compare_approaches(topic: str) -> str:
    """
    Analyze how modeling approaches for a topic evolved across years.

    Uses RAG search + DeepSeek synthesis.
    Prints formatted comparison to terminal.
    Returns the synthesis text.
    """
    chunks = rag_search(topic, n=10)
    if not chunks:
        return "No relevant papers found for this topic."

    # Build context for DeepSeek — include chunk text, not just filenames
    papers_summary = []
    for c in chunks[:8]:
        year = c.get("year", "?")
        competition = _competition_of(c)
        fn = c.get("filename", "?").replace(".md", "")
        head = c.get("heading_path", "")[:60]
        snippet = c.get("text", "")[:300].replace("\n", " ")
        papers_summary.append(
            f"[{competition} {year}] {fn} | {head}\n  Content: {snippet}"
        )

    prompt = f"""You are analyzing CUMCM and MCM/ICM award-winning papers about: "{topic}"

Below are relevant paper sections found in the knowledge base:

{chr(10).join(papers_summary)}

Please provide:
1. A timeline of how modeling approaches evolved across the years
2. A comparison table of methods used (method name | typical year range | strengths | weaknesses)
3. Which MCM/ICM structures can be transferred to CUMCM, and which assumptions or numerical results cannot
4. What modern improvements or new techniques have emerged

Keep the response concise and structured. Use markdown formatting for the table."""
    return call_deepseek_sync(prompt, max_tokens=1200, system_prompt=(
        "You are a cross-contest mathematical modeling expert. Compare methodologies and transfer boundaries clearly."
    )) or "DeepSeek synthesis unavailable."


def recommend_tools(problem_type: str) -> str:
    """
    Recommend models, algorithms, and software for a given problem type.

    Args:
      problem_type: e.g. "optimization", "prediction", "classification", "simulation"

    Returns: Formatted recommendation text.
    """
    prompt = f"""Recommend mathematical modeling tools for a problem of type: "{problem_type}"

Provide:
1. 3-5 commonly used mathematical models (with brief justification)
2. Recommended algorithms for solving them
3. Suggested software/toolboxes (MATLAB, Python packages, etc.)
4. Common pitfalls to avoid

Use both CUMCM baselines and transferable MCM/ICM innovations. Never transfer paper-specific numerical results.
Keep it concise and practical."""
    return call_deepseek_sync(prompt, max_tokens=800, system_prompt=(
        "You are a practical cross-contest mathematical modeling advisor."
    )) or "Recommendation unavailable."


def search_formulas(concept: str) -> str:
    """
    Search for formulas and equations related to a mathematical concept.

    Returns: Formatted formula snippets with sources.
    """
    chunks = rag_search(concept, n=5)
    if not chunks:
        return "No formulas found."

    lines = [f"### Formulas related to: {concept}", ""]
    for i, c in enumerate(chunks, 1):
        year = c.get("year", "?")
        competition = _competition_of(c)
        fn = c.get("filename", "?").replace(".md", "")
        snippet = c["text"][:300]
        lines.append(f"**[Source {i}]** [{competition} {year}] {fn}")
        lines.append(f"{snippet}")
        lines.append("")

    return "\n".join(lines)


def analyze_problem(year: int, label: str, trace=None) -> str:
    """
    Comprehensive analysis of all papers for a specific competition problem.

    Args:
      year: Competition year (e.g. 2024)
      label: Problem label (e.g. "A")

    Returns: DeepSeek-synthesized summary of approaches used.
    """
    # Search across multiple query angles with HyDE expansion
    queries = [
        f"{year}年 {label}题 数学建模",
        f"{year} CUMCM Problem {label}",
    ]
    all_chunks = []
    seen = set()
    for q in queries:
        expanded = generate_hyde_query(q, trace=trace)
        for c in rag_search(expanded, n=8):
            key = f"{c.get('year','')}_{c.get('filename','')}"
            if key not in seen:
                seen.add(key)
                all_chunks.append(c)

    if not all_chunks:
        return f"No papers found for {year} Problem {label}."

    paper_list = []
    for c in all_chunks[:10]:
        fn = c.get("filename", "?").replace(".md", "")
        head = c.get("heading_path", "")[:80]
        paper_list.append(f"- {fn} | Section: {head}")

    prompt = f"""Analyze CUMCM {year} Problem {label} papers.

Papers found in knowledge base:
{chr(10).join(paper_list)}

Provide:
1. Most common modeling approaches used (ranked by frequency)
2. Key assumptions contestants typically make
3. Innovative or distinctive approaches that stand out
4. What MATLAB/Python tools were most frequently employed

Keep it practical and reference specific papers."""
    return call_deepseek_sync(prompt, max_tokens=1000, system_prompt=(
        "You are analyzing CUMCM contest papers. Be specific, cite papers, and focus on actionable insights."
    )) or f"Found {len(all_chunks)} papers but DeepSeek synthesis failed."


def get_rag_context_for_prompt(topic: str, max_tokens: int = 2000, n: int = 5,
                               year_min: int | None = None) -> str:
    """
    Retrieves top RAG chunks and formats them as a clean, prompt-ready Markdown block for Agent3 / Agent4 prompts.
    """
    chunks = search_methods(topic, n=n, year_min=year_min)
    if not chunks:
        return ""

    lines = ["=== RELEVANT CUMCM + MCM/ICM PAPERS & MATHEMATICAL FORMULAS ==="]
    curr_len = 0
    for i, c in enumerate(chunks, 1):
        year = c.get("year", "?")
        competition = _competition_of(c)
        fname = c.get("filename", "?").replace(".md", "")
        heading = c.get("heading_path", "")
        text = c.get("text", "").strip()[:600]

        block = (
            f"\n[Paper {i}] {competition} | Year {year} | {fname} | Section: {heading}\n"
            f"Transfer rule: {c.get('_transfer_rule', '')}\n{text}\n"
        )
        if curr_len + len(block) > max_tokens * 4:
            break
        lines.append(block)
        curr_len += len(block)

    return "\n".join(lines)
