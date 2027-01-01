import unittest
from pathlib import Path
import sys
from unittest.mock import patch

REPO_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(REPO_ROOT))

from agent2 import (
    _keyword_score,
    _hybrid_score,
    search_methods,
    search_multi_angle,
    search_creative_evidence,
    search_progressive_evidence,
    get_rag_context_for_prompt,
    _rerank_with_deepseek,
    _select_diverse_chunks,
    _select_source_balanced_chunks,
    _competition_of,
    _chunk_identity,
    _annotate_transferability,
    expand_query_vocabulary,
    format_creative_evidence,
)
from RAG_Chatbot import (
    _LEXICAL_CACHE,
    _fuse_results,
    _get_lexical_rows,
    _query_terms,
    _source_family,
)
from Modeling_Workbench import build_rag_context


class TestAgent2(unittest.TestCase):
    def test_lexical_cache_pages_large_collection_reads(self):
        class FakeCollection:
            def __init__(self):
                self.calls = []

            def count(self):
                return 2001

            def get(self, *, limit, offset, include):
                self.calls.append((limit, offset, tuple(include)))
                ids = [f"id-{i}" for i in range(offset, min(offset + limit, 2001))]
                return {
                    "ids": ids,
                    "documents": [f"doc-{i}" for i in range(offset, offset + len(ids))],
                    "metadatas": [{"source_path": f"p-{i}"} for i in range(offset, offset + len(ids))],
                }

        collection = FakeCollection()
        previous = dict(_LEXICAL_CACHE)
        try:
            _LEXICAL_CACHE.update({"count": -1, "rows": []})
            rows = _get_lexical_rows(collection)
        finally:
            _LEXICAL_CACHE.update(previous)

        self.assertEqual(len(rows), 2001)
        self.assertEqual(rows[-1]["_chunk_id"], "id-2000")
        self.assertEqual(collection.calls, [
            (2000, 0, ("documents", "metadatas")),
            (1, 2000, ("documents", "metadatas")),
        ])

    def test_creative_vocabulary_expansion(self):
        expanded = expand_query_vocabulary("数据漂移下的分布鲁棒预测优化")
        self.assertIn("不确定性", expanded)
        self.assertIn("动态更新", expanded)
        self.assertIn("联合优化", expanded)
        self.assertIn("robust optimization", expanded)
        self.assertIn("predictive modeling", expanded)

    def test_source_balance_reserves_mcm_evidence(self):
        chunks = [
            {
                "competition": "CUMCM", "source_path": f"CUMCM/{i}.md",
                "filename": f"c{i}.md", "chunk_index": i,
                "_combined_score": 0.95 - i * 0.01, "text": f"国赛证据{i}",
            }
            for i in range(6)
        ] + [
            {
                "competition": "MCMICM", "source_path": f"MCMICM/{i}.md",
                "filename": f"m{i}.md", "chunk_index": i,
                "_combined_score": 0.75 - i * 0.01, "text": f"MCM evidence {i}",
            }
            for i in range(3)
        ]
        selected = _select_source_balanced_chunks(chunks, top_n=4, mcm_share=0.25)
        self.assertEqual(sum(_competition_of(c) == "MCMICM" for c in selected), 1)
        self.assertEqual(len(selected), 4)

    def test_chunk_identity_separates_competitions(self):
        base = {"filename": "same.md", "year": "2020", "chunk_index": 1}
        cumcm = {**base, "competition": "CUMCM", "source_path": "CUMCM/2020/same.md"}
        mcm = {**base, "competition": "MCMICM", "source_path": "MCMICM/2020/same.md"}
        self.assertNotEqual(_chunk_identity(cumcm), _chunk_identity(mcm))

    def test_transferability_annotation_blocks_numeric_copying(self):
        row = _annotate_transferability(
            {"competition": "MCMICM", "filename": "paper.md"}, "analogy"
        )
        self.assertIn("跨领域结构映射", row["_transferable_aspects"])
        self.assertIn("论文中的具体数值结果", row["_non_transferable_aspects"])
        self.assertIn("重新估计", row["_transfer_rule"])

    def test_reciprocal_rank_fusion_recovers_lexical_only_document(self):
        vector = [{"_chunk_id": "v1", "score": 0.8, "_vector_score": 0.8}]
        lexical = [{
            "_chunk_id": "l1", "filename": "投资组合.md",
            "_lexical_score": 0.95, "_lexical_matches": 4,
        }]
        fused = _fuse_results(vector, lexical, n=2)
        self.assertEqual(fused[0]["_chunk_id"], "l1")
        self.assertIn("lexical", fused[0]["_retrieval_sources"])

    def test_long_query_lexical_noise_does_not_evict_vector_leader(self):
        vector = [{
            "_chunk_id": "relevant", "filename": "target.md",
            "score": 0.90, "_vector_score": 0.90,
        }]
        lexical = [{
            "_chunk_id": f"noise-{i}", "filename": f"noise-{i}.md",
            "_lexical_score": 0.95, "_lexical_matches": 5,
            "_lexical_term_count": 20, "_lexical_title_hit": False,
        } for i in range(30)]
        fused = _fuse_results(
            vector, lexical, n=10,
            query="This is a deliberately long semantic modeling query with many distinct "
                  "terms about optimization uncertainty networks prediction robustness and constraints.",
        )
        self.assertEqual(fused[0]["_chunk_id"], "relevant")

    def test_numeric_team_identifier_is_a_query_term(self):
        self.assertIn("2102057", _query_terms("2102057"))

    def test_long_exact_filename_query_keeps_lexical_priority(self):
        vector = [{
            "_chunk_id": "semantic-noise", "filename": "noise.md",
            "score": 0.90, "_vector_score": 0.90,
        }]
        lexical = [{
            "_chunk_id": "named-paper", "filename": "long-paper-title.md",
            "_lexical_score": 0.98, "_lexical_matches": 10,
            "_lexical_term_count": 10, "_lexical_filename_matches": 10,
            "_lexical_filename_hit": True, "_lexical_title_hit": True,
        }]
        fused = _fuse_results(
            vector, lexical, n=2,
            query="一篇很长的中文数学建模优秀论文标题用于精确查找目标来源文档",
        )
        self.assertEqual(fused[0]["_chunk_id"], "named-paper")

    def test_mmr_selection_prefers_distinct_sources(self):
        chunks = [
            {"filename": "same.md", "text": "线性规划信贷风险模型", "_combined_score": 0.90},
            {"filename": "same.md", "text": "线性规划信贷风险模型求解", "_combined_score": 0.89},
            {"filename": "portfolio.md", "text": "投资组合收益风险权衡", "_combined_score": 0.78},
            {"filename": "queue.md", "text": "排队调度资源配置", "_combined_score": 0.76},
        ]
        selected = _select_diverse_chunks(chunks, top_n=3)
        self.assertEqual(len({c["filename"] for c in selected}), 3)

    def test_query_terms_keep_explicit_chinese_concepts(self):
        terms = _query_terms("投资组合 收益 风险 模糊规划")
        self.assertIn("投资组合", terms)
        self.assertIn("模糊规划", terms)

    def test_source_family_collapses_version_and_spacing_variants(self):
        self.assertEqual(_source_family("论文_v1.md"), _source_family("论文.md"))
        self.assertEqual(
            _source_family("基于统计建模的 NIPT 研究.md"),
            _source_family("基于统计建模的NIPT研究.md"),
        )

    def test_creative_evidence_has_all_independent_lanes(self):
        def fake_search(query, n=5):
            return [
                {
                    "filename": f"source_{i}.md",
                    "heading_path": "模型建立",
                    "text": f"{query} 的模型、约束与误差分析证据 {i}",
                    "score": 0.75 - i * 0.01,
                    "year": 2020 + i,
                    "chunk_index": i,
                }
                for i in range(4)
            ]

        with patch("agent2.rag_search", side_effect=fake_search), patch(
            "agent2.generate_mcm_query", return_value="credit risk optimization"
        ):
            portfolio = search_creative_evidence("信贷决策", n_per_lane=2)
        self.assertEqual(
            set(portfolio),
            {"baseline", "analogy", "failure", "robustness", "coupling"},
        )
        self.assertTrue(all(len(rows) == 2 for rows in portfolio.values()))
        for lane, rows in portfolio.items():
            self.assertTrue(all(row["_creative_lane"] == lane for row in rows))
            self.assertTrue(all("_transfer_rule" in row for row in rows))

    def test_creative_context_exposes_source_and_guardrail(self):
        row = _annotate_transferability({
            "competition": "MCMICM", "year": "2024", "filename": "O-paper.md",
            "heading_path": "Robust model", "text": "A robust optimization framework.",
        }, "robustness")
        context = format_creative_evidence({"robustness": [row]})
        self.assertIn("CROSS-CORPUS INNOVATION EVIDENCE", context)
        self.assertIn("[MCMICM 2024]", context)
        self.assertIn("Guardrail:", context)

    def test_progressive_retrieval_preserves_inherited_sources_and_role_lanes(self):
        inherited = [{"source_path": "CUMCM/upstream.md", "role": "baseline"}]
        methods = [
            {"source_path": "CUMCM/upstream.md", "filename": "upstream.md"},
            {"source_path": "MCMICM/new.md", "filename": "new.md"},
        ]
        portfolio = {
            lane: [{"source_path": f"MCMICM/{lane}.md", "filename": f"{lane}.md"}]
            for lane in ("baseline", "analogy", "failure", "robustness", "coupling")
        }
        with patch("agent2.search_methods", return_value=methods) as method_search, patch(
            "agent2.search_creative_evidence", return_value=portfolio
        ):
            result = search_progressive_evidence(
                "topic", role="evaluation", inherited_evidence=inherited
            )
        self.assertEqual(set(result["creative_evidence"]), {"failure", "robustness", "coupling"})
        self.assertEqual(result["inherited_evidence"], inherited)
        self.assertEqual([row["filename"] for row in result["chunks"]], ["new.md"])
        self.assertEqual(method_search.call_args.kwargs["mcm_share"], 0.45)

    def test_workbench_context_preserves_transfer_boundary(self):
        row = _annotate_transferability({
            "competition": "MCMICM", "year": "2024", "filename": "paper.md",
            "heading_path": "Method", "text": "A transferable model structure.",
            "score": 0.8,
        }, "analogy")
        context = build_rag_context([row])
        self.assertIn("MCMICM | 2024", context)
        self.assertIn("Do not transfer:", context)
        self.assertIn("论文中的具体数值结果", context)

    def test_keyword_score_domain_weighting(self):
        """Test domain keyword matching and stop-word filtering."""
        text = "针对中小微企业信贷风险评估问题，本文建立非线性规划模型与熵权TOPSIS综合评价。"
        score1 = _keyword_score("非线性规划 熵权TOPSIS", text)
        self.assertGreater(score1, 0.5)

        # Test stop word filtering
        score2 = _keyword_score("在 与 对 非线性规划", text)
        self.assertGreaterEqual(score2, score1 * 0.8)

    def test_hybrid_score_calculation(self):
        """Test hybrid score combining vector and keyword score."""
        val = _hybrid_score(0.8, 1.0, vector_weight=0.7)
        self.assertAlmostEqual(val, 0.86, places=2)

    def test_rerank_short_circuit(self):
        """Test short-circuiting DeepSeek reranker when combined score is high."""
        high_score_chunks = [
            {"text": "Sample text 1", "score": 0.9, "_combined_score": 0.88, "year": 2020},
            {"text": "Sample text 2", "score": 0.7, "_combined_score": 0.75, "year": 2021},
            {"text": "Sample text 3", "score": 0.6, "_combined_score": 0.65, "year": 2022},
        ]
        # Should short-circuit and return top candidates directly without LLM API call
        res = _rerank_with_deepseek("优化模型", high_score_chunks, top_n=2)
        self.assertEqual(len(res), 2)
        self.assertEqual(res[0]["_combined_score"], 0.88)

    def test_get_rag_context_for_prompt(self):
        """Test formatting RAG results into clean prompt context."""
        ctx = get_rag_context_for_prompt("线性规划", max_tokens=1000, n=3)
        self.assertIsInstance(ctx, str)
        if ctx:
            self.assertIn("=== RELEVANT CUMCM + MCM/ICM PAPERS", ctx)


if __name__ == "__main__":
    unittest.main()
