import json
import copy
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

import agent1 as agent1_module
import RAG_Indexer as rag_indexer
from Grand_Unified_Pipeline import PipelineEngine
from RAG_Indexer import _is_nonpaper_path as is_nonpaper_index_path
from RAG_Indexer import _source_metadata, compute_diff, get_embeddings, upsert_chunk_batch


class _FakeCollection:
    def __init__(self):
        self.rows = {}
        self.fail_ids = set()

    def upsert(self, ids, documents, metadatas, embeddings):
        if any(chunk_id in self.fail_ids for chunk_id in ids):
            raise RuntimeError("injected partial write failure")
        for index, chunk_id in enumerate(ids):
            self.rows[chunk_id] = {
                "document": documents[index],
                "metadata": dict(metadatas[index]),
                "embedding": embeddings[index],
            }

    def get(self, where=None, include=None, **_kwargs):
        def matches(metadata):
            if not where:
                return True
            if "$and" in where:
                return all(
                    all(metadata.get(key) == value for key, value in clause.items())
                    for clause in where["$and"]
                )
            return all(metadata.get(key) == value for key, value in where.items())

        matched = [
            (chunk_id, row) for chunk_id, row in self.rows.items()
            if matches(row["metadata"])
        ]
        return {
            "ids": [chunk_id for chunk_id, _row in matched],
            "metadatas": [row["metadata"] for _chunk_id, row in matched],
        }

    def delete(self, ids):
        for chunk_id in ids:
            self.rows.pop(chunk_id, None)

    def count(self):
        return len(self.rows)


def _two_chunks():
    return [
        {
            "text": "first complete test chunk",
            "meta": {
                "year": "2026", "filename": "paper.md", "chunk_index": 0,
                "anchor_type": "paragraph", "heading_path": "", "priority": 1,
            },
        },
        {
            "text": "second complete test chunk",
            "meta": {
                "year": "2026", "filename": "paper.md", "chunk_index": 1,
                "anchor_type": "paragraph", "heading_path": "", "priority": 1,
            },
        },
    ]


class MCMPipelineTests(unittest.TestCase):
    def test_chroma_batch_upsert_returns_written_count(self):
        collection = MagicMock()
        written = upsert_chunk_batch(
            collection,
            ["a", "b"],
            ["doc-a", "doc-b"],
            [{"i": 0}, {"i": 1}],
            [[1.0, 0.0], [0.0, 1.0]],
        )
        self.assertEqual(written, 2)
        collection.upsert.assert_called_once()

    def test_batch_embedding_preserves_input_order(self):
        response = MagicMock()
        response.read.return_value = json.dumps({
            "embeddings": [[1.0, 0.0], [0.0, 1.0]],
        }).encode("utf-8")
        response.__enter__.return_value = response
        with patch("RAG_Indexer.urllib.request.urlopen", return_value=response) as urlopen:
            vectors = get_embeddings(["first", "second"], batch_size=8)

        self.assertEqual(vectors, [[1.0, 0.0], [0.0, 1.0]])
        request = urlopen.call_args.args[0]
        self.assertTrue(request.full_url.endswith("/api/embed"))
        self.assertEqual(json.loads(request.data.decode("utf-8"))["input"], ["first", "second"])

    def test_nonpaper_directories_are_excluded(self):
        self.assertTrue(PipelineEngine._is_nonpaper_path(Path("2021/problems/problem.pdf")))
        self.assertTrue(PipelineEngine._is_nonpaper_path(Path("2009/Results/results.pdf")))
        self.assertFalse(PipelineEngine._is_nonpaper_path(Path("2010/C-6947-Outstanding.pdf")))

    def test_repository_parent_named_problems_does_not_exclude_papers(self):
        with tempfile.TemporaryDirectory(prefix="Papers-and-Problems-") as tmp:
            source = Path(tmp) / "Database" / "MCMICM"
            paper = source / "2015美赛特等奖" / "C-33900-Outstanding.pdf"
            self.assertFalse(PipelineEngine._is_nonpaper_path(paper, source))
            self.assertTrue(
                PipelineEngine._is_nonpaper_path(
                    source / "2021美赛特等奖" / "problems" / "problem.pdf",
                    source,
                )
            )

    def test_rag_filter_is_scoped_to_database_root(self):
        with tempfile.TemporaryDirectory(prefix="Papers-and-Problems-") as tmp:
            database = Path(tmp) / "Database"
            paper = database / "MCMICM" / "2015美赛特等奖" / "C-33900-Outstanding.md"
            problem = database / "MCMICM" / "2021美赛特等奖" / "problems" / "problem.md"
            self.assertFalse(is_nonpaper_index_path(paper, database))
            self.assertTrue(is_nonpaper_index_path(problem, database))

    def test_scoped_diff_does_not_delete_other_corpus(self):
        manifest = {
            "2020/paper.md": {"mtime": 1, "size": 1},
            "MCMICM/2010/missing.md": {"mtime": 1, "size": 1},
        }
        new_or_modified, deleted = compute_diff(
            manifest, [], scope_prefix="MCMICM/"
        )
        self.assertEqual(new_or_modified, [])
        self.assertEqual(deleted, ["MCMICM/2010/missing.md"])

    def test_canonical_manifest_paths_preserve_legacy_cumcm_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            cumcm = database / "CUMCM" / "2025" / "paper.md"
            mcm = database / "MCMICM" / "2010美赛特等奖" / "paper.md"
            legacy = database / "2024" / "legacy.md"
            for path in (cumcm, mcm, legacy):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("paper", encoding="utf-8")

            self.assertEqual(
                rag_indexer.canonical_manifest_key(cumcm, database),
                "2025/paper.md",
            )
            self.assertEqual(
                rag_indexer.canonical_manifest_key(mcm, database),
                "MCMICM/2010美赛特等奖/paper.md",
            )
            self.assertEqual(
                rag_indexer.canonical_manifest_key(legacy, database),
                "2024/legacy.md",
            )
            self.assertEqual(
                rag_indexer.resolve_manifest_path("2025/paper.md", database), cumcm,
            )
            self.assertEqual(
                rag_indexer.resolve_manifest_path("2024/legacy.md", database), legacy,
            )
            self.assertEqual(
                rag_indexer.resolve_manifest_path(
                    "MCMICM/2010美赛特等奖/paper.md", database
                ),
                mcm,
            )

            scanned = {
                rel: path for path, rel in
                rag_indexer.scan_supported_markdown(db_root=database)
            }
            self.assertEqual(
                set(scanned),
                {
                    "2025/paper.md", "2024/legacy.md",
                    "MCMICM/2010美赛特等奖/paper.md",
                },
            )

    def test_manifest_scopes_follow_canonical_keys_not_physical_prefixes(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            for directory in (
                database / "CUMCM" / "2025",
                database / "MCMICM" / "2010美赛特等奖",
            ):
                directory.mkdir(parents=True)
            manifest = {
                "2024/missing.md": {"mtime": 1, "size": 1},
                "2025/missing.md": {"mtime": 1, "size": 1},
                "MCMICM/2010美赛特等奖/missing.md": {"mtime": 1, "size": 1},
            }

            cumcm_scope = rag_indexer.manifest_scope_filter(
                database / "CUMCM", database
            )
            self.assertEqual(
                compute_diff(manifest, [], scope_filter=cumcm_scope)[1],
                ["2024/missing.md", "2025/missing.md"],
            )
            year_scope = rag_indexer.manifest_scope_filter(
                database / "CUMCM" / "2025", database
            )
            self.assertEqual(
                compute_diff(manifest, [], scope_filter=year_scope)[1],
                ["2025/missing.md"],
            )
            mcm_scope = rag_indexer.manifest_scope_filter(
                database / "MCMICM", database
            )
            self.assertEqual(
                compute_diff(manifest, [], scope_filter=mcm_scope)[1],
                ["MCMICM/2010美赛特等奖/missing.md"],
            )
            self.assertIsNone(rag_indexer.manifest_scope_filter(database, database))
            self.assertEqual(compute_diff(manifest, [], scope_filter=None)[1], list(manifest))

    def test_canonical_collision_fails_before_full_rebuild_mutates_chroma(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            modern = database / "CUMCM" / "2025" / "paper.md"
            legacy = database / "2025" / "paper.md"
            for path in (modern, legacy):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("same identity", encoding="utf-8")

            with self.assertRaises(rag_indexer.ManifestPathCollisionError):
                rag_indexer.scan_supported_markdown(db_root=database)

            with (
                patch.object(rag_indexer, "DB_DIR", database),
                patch.object(rag_indexer, "check_ollama_alive", return_value=True),
            ):
                self.assertFalse(rag_indexer.build_index(full_rebuild=True))
                self.assertFalse(rag_indexer.build_index(
                    full_rebuild=True, source_root=database / "CUMCM"
                ))

    def test_mcm_source_metadata(self):
        competition, year, filename = _source_metadata(
            "MCMICM/2010美赛特等奖/C-6947-Outstanding.md"
        )
        self.assertEqual((competition, year), ("MCMICM", "2010"))
        self.assertEqual(filename, "C-6947-Outstanding.md")

    def test_catalog_uses_first_substantive_h1(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "Database"
            source = db / "MCMICM" / "2010美赛特等奖"
            source.mkdir(parents=True)
            (source / "paper.md").write_text(
                "---\ncompetition: MCMICM\nyear: 2010\n---\n\n"
                "# Summary\n\nShort summary.\n\n# A Creative Modeling Method\n\nBody text.",
                encoding="utf-8",
            )
            engine = PipelineEngine(
                source_dir=db / "MCMICM", db_dir=db,
                competition="MCMICM", in_place=True,
            )
            engine.catalog_in_place()
            self.assertEqual(engine.csv_records[0]["标题"], "A Creative Modeling Method")
            self.assertEqual(
                engine.csv_records[0]["物理路径"],
                "MCMICM/2010美赛特等奖/paper.md",
            )

    def test_default_build_indexes_both_corpora_without_changing_chunk_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "Database"
            cumcm = database / "CUMCM" / "2025" / "cumcm.md"
            mcm = database / "MCMICM" / "2010美赛特等奖" / "mcm.md"
            for path in (cumcm, mcm):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("paper source", encoding="utf-8")
            vectordb = root / "VectorDB"
            collection = _FakeCollection()

            def one_chunk(_content, filename, year):
                return [{
                    "text": f"complete chunk for {filename}",
                    "meta": {
                        "year": year, "filename": filename, "chunk_index": 0,
                        "anchor_type": "paragraph", "heading_path": "", "priority": 1,
                    },
                }]

            with ExitStack() as stack:
                stack.enter_context(patch.object(rag_indexer, "DB_DIR", database))
                stack.enter_context(patch.object(rag_indexer, "VECTORDB_DIR", vectordb))
                stack.enter_context(patch.object(rag_indexer, "MANIFEST_FILE", vectordb / "manifest.json"))
                stack.enter_context(patch.object(rag_indexer, "check_ollama_alive", return_value=True))
                stack.enter_context(patch.object(rag_indexer, "get_chroma_collection", return_value=collection))
                stack.enter_context(patch.object(rag_indexer, "chunk_document", side_effect=one_chunk))
                stack.enter_context(patch.object(rag_indexer, "get_embeddings", return_value=[[1.0, 0.0]]))
                self.assertTrue(rag_indexer.build_index())
                manifest = rag_indexer.load_manifest()

            self.assertEqual(
                set(manifest),
                {"2025/cumcm.md", "MCMICM/2010美赛特等奖/mcm.md"},
            )
            self.assertEqual(
                set(collection.rows),
                {
                    "2025/cumcm.md/chunk_0",
                    "MCMICM/2010美赛特等奖/mcm.md/chunk_0",
                },
            )
            self.assertNotIn("CUMCM/2025/cumcm.md", manifest)

    def test_partial_chunk_write_is_not_committed_and_next_run_recovers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "Database"
            paper = database / "2026" / "paper.md"
            paper.parent.mkdir(parents=True)
            paper.write_text("paper source", encoding="utf-8")
            vectordb = root / "VectorDB"
            manifest_path = vectordb / "manifest.json"
            rel = "2026/paper.md"
            collection = _FakeCollection()
            collection.fail_ids.add(f"{rel}/chunk_1")

            with ExitStack() as stack:
                stack.enter_context(patch.object(rag_indexer, "DB_DIR", database))
                stack.enter_context(patch.object(rag_indexer, "VECTORDB_DIR", vectordb))
                stack.enter_context(patch.object(rag_indexer, "MANIFEST_FILE", manifest_path))
                stack.enter_context(patch.object(rag_indexer, "check_ollama_alive", return_value=True))
                stack.enter_context(patch.object(rag_indexer, "get_chroma_collection", return_value=collection))
                stack.enter_context(patch.object(
                    rag_indexer, "chunk_document",
                    side_effect=lambda *_args: copy.deepcopy(_two_chunks()),
                ))
                stack.enter_context(patch.object(
                    rag_indexer, "get_embeddings",
                    return_value=[[1.0, 0.0], [0.0, 1.0]],
                ))
                stack.enter_context(patch.object(rag_indexer.time, "sleep", return_value=None))

                self.assertFalse(rag_indexer.build_index())
                first_manifest = rag_indexer.load_manifest()
                self.assertNotIn(rel, first_manifest)
                self.assertEqual(set(collection.rows), {f"{rel}/chunk_0"})
                self.assertEqual(
                    rag_indexer.compute_diff(first_manifest, [(paper, rel)])[0],
                    [(paper, rel)],
                )

                collection.fail_ids.clear()
                self.assertTrue(rag_indexer.build_index())
                recovered_manifest = rag_indexer.load_manifest()

            self.assertEqual(recovered_manifest[rel]["chunk_count"], 2)
            self.assertEqual(
                set(collection.rows),
                {f"{rel}/chunk_0", f"{rel}/chunk_1"},
            )
            self.assertEqual(
                rag_indexer.compute_diff(recovered_manifest, [(paper, rel)]),
                ([], []),
            )

    def test_failed_chroma_delete_does_not_commit_manifest_delete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            database = root / "Database"
            (database / "CUMCM" / "2026").mkdir(parents=True)
            vectordb = root / "VectorDB"
            manifest_path = vectordb / "manifest.json"
            rel = "2026/missing.md"
            vectordb.mkdir()
            manifest_path.write_text(json.dumps({
                rel: {"mtime": 1, "size": 1, "chunk_count": 1},
            }), "utf-8")
            collection = MagicMock()
            collection.get.side_effect = RuntimeError("delete unavailable")
            collection.count.return_value = 1

            with (
                patch.object(rag_indexer, "DB_DIR", database),
                patch.object(rag_indexer, "VECTORDB_DIR", vectordb),
                patch.object(rag_indexer, "MANIFEST_FILE", manifest_path),
                patch.object(rag_indexer, "check_ollama_alive", return_value=True),
                patch.object(rag_indexer, "get_chroma_collection", return_value=collection),
            ):
                self.assertFalse(rag_indexer.build_index())
                retained = rag_indexer.load_manifest()

            self.assertIn(rel, retained)
            collection.delete.assert_not_called()

    def test_agent1_repairs_partial_chunk_count_and_backfills_legacy_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            paper = database / "CUMCM" / "2026" / "paper.md"
            paper.parent.mkdir(parents=True)
            paper.write_text("paper source", encoding="utf-8")
            rel = "2026/paper.md"
            collection = _FakeCollection()
            collection.upsert(
                ids=[f"{rel}/chunk_0"],
                documents=["first complete test chunk"],
                metadatas=[{"year": "2026", "filename": "paper.md", "source_path": rel}],
                embeddings=[[1.0, 0.0]],
            )

            with ExitStack() as stack:
                stack.enter_context(patch.object(agent1_module, "DB_DIR", database))
                stack.enter_context(patch.object(
                    agent1_module, "load_manifest",
                    return_value={rel: {"mtime": 1, "size": 1, "chunk_count": 2}},
                ))
                stack.enter_context(patch.object(
                    agent1_module, "chunk_document",
                    side_effect=lambda *_args: copy.deepcopy(_two_chunks()),
                ))
                stack.enter_context(patch.object(agent1_module, "get_embedding", return_value=[1.0, 0.0]))
                stack.enter_context(patch.object(agent1_module, "log_event"))
                repaired = agent1_module.repair_failed_embeddings(collection)

            self.assertEqual(repaired, 1)
            self.assertEqual(
                set(collection.rows),
                {f"{rel}/chunk_0", f"{rel}/chunk_1"},
            )
            self.assertEqual(collection.rows[f"{rel}/chunk_1"]["metadata"]["source_path"], rel)

            legacy_manifest = {rel: {"mtime": 1, "size": 1}}
            saved_manifests = []
            with ExitStack() as stack:
                stack.enter_context(patch.object(agent1_module, "DB_DIR", database))
                stack.enter_context(patch.object(
                    agent1_module, "load_manifest",
                    return_value=legacy_manifest,
                ))
                stack.enter_context(patch.object(
                    agent1_module, "chunk_document",
                    side_effect=lambda *_args: copy.deepcopy(_two_chunks()),
                ))
                stack.enter_context(patch.object(
                    agent1_module, "save_manifest",
                    side_effect=lambda data: saved_manifests.append(copy.deepcopy(data)),
                ))
                stack.enter_context(patch.object(agent1_module, "log_event"))
                self.assertEqual(agent1_module.repair_failed_embeddings(collection), 0)
            self.assertEqual(legacy_manifest[rel]["chunk_count"], 2)
            self.assertEqual(saved_manifests[-1][rel]["chunk_count"], 2)

    def test_agent1_scans_both_physical_corpora_with_canonical_manifest_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            cumcm = database / "CUMCM" / "2025" / "cumcm.md"
            mcm = database / "MCMICM" / "2010美赛特等奖" / "mcm.md"
            for path in (cumcm, mcm):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("ordinary modeling paper", encoding="utf-8")
            manifest = {
                "2025/cumcm.md": {
                    "mtime": cumcm.stat().st_mtime, "size": cumcm.stat().st_size,
                },
                "MCMICM/2010美赛特等奖/mcm.md": {
                    "mtime": mcm.stat().st_mtime, "size": mcm.stat().st_size,
                },
            }

            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "load_manifest", return_value=manifest),
            ):
                diff = agent1_module.scan_manifest_vs_disk()

            self.assertEqual(diff["new"], [])
            self.assertEqual(diff["deleted"], [])
            self.assertEqual(diff["ok_count"], 2)

    def test_agent1_resolver_prevents_false_delete_and_reads_classification_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            paper = database / "CUMCM" / "2025" / "paper.md"
            paper.parent.mkdir(parents=True)
            paper.write_text("distinctive-cumcm-sample", encoding="utf-8")
            rel = "2025/paper.md"
            manifest = {rel: {"mtime": 1, "size": 1}}
            collection = _FakeCollection()

            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "load_manifest", return_value=manifest),
                patch.object(agent1_module, "get_chroma_collection", return_value=collection),
                patch.object(agent1_module, "delete_file_chunks") as delete_chunks,
                patch.object(agent1_module, "save_manifest") as save_manifest,
                patch.object(agent1_module, "log_event"),
            ):
                self.assertEqual(agent1_module.repair_manifest_deletions([rel]), 0)
            delete_chunks.assert_not_called()
            save_manifest.assert_not_called()

            response = json.dumps({
                "files": [{"rel": rel, "year": "2025", "label": "A", "topic": "x"}],
            })
            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "call_deepseek_sync", return_value=response) as deepseek,
            ):
                classified = agent1_module.classify_new_files([rel])
            self.assertEqual(classified["files"][0]["rel"], rel)
            self.assertIn("distinctive-cumcm-sample", deepseek.call_args.args[0])

    def test_agent1_true_delete_uses_legacy_source_path_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            (database / "CUMCM" / "2025").mkdir(parents=True)
            rel = "2025/missing.md"
            manifest = {rel: {"mtime": 1, "size": 1}}
            saved = []
            collection = _FakeCollection()
            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "load_manifest", return_value=manifest),
                patch.object(agent1_module, "get_chroma_collection", return_value=collection),
                patch.object(agent1_module, "delete_file_chunks", return_value=2) as delete_chunks,
                patch.object(agent1_module, "save_manifest", side_effect=lambda data: saved.append(copy.deepcopy(data))),
                patch.object(agent1_module, "log_event"),
            ):
                self.assertEqual(agent1_module.repair_manifest_deletions([rel]), 1)

            delete_chunks.assert_called_once_with(
                collection, "2025", "missing.md", source_path=rel
            )
            self.assertNotIn(rel, saved[-1])

    def test_agent1_retains_manifest_when_chroma_delete_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            (database / "CUMCM" / "2025").mkdir(parents=True)
            rel = "2025/missing.md"
            manifest = {rel: {"mtime": 1, "size": 1}}
            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "load_manifest", return_value=manifest),
                patch.object(agent1_module, "get_chroma_collection", return_value=_FakeCollection()),
                patch.object(agent1_module, "delete_file_chunks", return_value=None),
                patch.object(agent1_module, "save_manifest") as save_manifest,
                patch.object(agent1_module, "log_event") as log_event,
            ):
                self.assertEqual(agent1_module.repair_manifest_deletions([rel]), 0)

            self.assertIn(rel, manifest)
            save_manifest.assert_not_called()
            self.assertTrue(any(
                call.args[1] == "manifest_clean_failed"
                for call in log_event.call_args_list
            ))

    def test_agent1_collision_scan_returns_error_without_deletions(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            for paper in (
                database / "CUMCM" / "2025" / "paper.md",
                database / "2025" / "paper.md",
            ):
                paper.parent.mkdir(parents=True, exist_ok=True)
                paper.write_text("collision", encoding="utf-8")
            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "load_manifest", return_value={
                    "2025/paper.md": {"mtime": 1, "size": 1},
                }),
                patch.object(agent1_module, "log_event"),
            ):
                diff = agent1_module.scan_manifest_vs_disk()
            self.assertIn("scan_error", diff)
            self.assertEqual(diff["deleted"], [])

            status = {"deep_check_round": 0}
            with (
                patch.object(agent1_module, "scan_manifest_vs_disk", return_value=diff),
                patch.object(agent1_module, "load_manifest", return_value={
                    "2025/paper.md": {"mtime": 1, "size": 1},
                }),
                patch.object(agent1_module, "get_chroma_collection") as get_collection,
                patch.object(agent1_module, "write_status"),
                patch.object(agent1_module, "log_event"),
            ):
                agent1_module.run_deep_check(status)
            get_collection.assert_not_called()
            self.assertEqual(status["pending_issues"][0]["type"], "corpus_scan_error")

    def test_agent1_keeps_acknowledged_unindexed_files_pending(self):
        status = {
            "deep_check_round": 0,
            "acknowledged_new_files": ["2026/paper.md"],
            "repair_count": 0,
        }
        manifest = {"2025/complete.md": {"mtime": 1.0, "size": 10}}
        with (
            patch.object(agent1_module, "scan_manifest_vs_disk", return_value={
                "new": ["2026/paper.md"], "deleted": [], "ok_count": 1,
            }),
            patch.object(agent1_module, "load_manifest", return_value=manifest),
            patch.object(agent1_module, "get_chroma_collection", return_value=_FakeCollection()),
            patch.object(agent1_module, "scan_orphan_chunks", return_value=0),
            patch.object(agent1_module, "repair_failed_embeddings", return_value=0),
            patch.object(agent1_module, "write_status"),
            patch.object(agent1_module, "log_event"),
        ):
            agent1_module.run_deep_check(status)

        issue = next(row for row in status["pending_issues"] if row["type"] == "unindexed_files")
        self.assertEqual(issue["count"], 1)
        self.assertEqual(issue["files"], ["2026/paper.md"])
        self.assertEqual(status["manifest_files"], 1)

    def test_agent1_repairs_same_count_wrong_chunk_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            database = Path(tmp) / "Database"
            paper = database / "2026" / "paper.md"
            paper.parent.mkdir(parents=True)
            paper.write_text("paper source", encoding="utf-8")
            rel = "2026/paper.md"
            collection = _FakeCollection()
            collection.upsert(
                ids=[f"{rel}/chunk_0", f"{rel}/chunk_99"],
                documents=["valid", "stale"],
                metadatas=[
                    {"year": "2026", "filename": "paper.md", "source_path": rel},
                    {"year": "2026", "filename": "paper.md", "source_path": rel},
                ],
                embeddings=[[1.0, 0.0], [0.0, 1.0]],
            )
            with (
                patch.object(agent1_module, "DB_DIR", database),
                patch.object(agent1_module, "load_manifest", return_value={
                    rel: {"mtime": 1, "size": 1, "chunk_count": 2},
                }),
                patch.object(
                    agent1_module, "chunk_document",
                    side_effect=lambda *_args: copy.deepcopy(_two_chunks()),
                ),
                patch.object(agent1_module, "get_embedding", return_value=[0.0, 1.0]),
                patch.object(agent1_module, "log_event"),
            ):
                repaired = agent1_module.repair_failed_embeddings(collection)

            self.assertEqual(repaired, 2)
            self.assertEqual(
                set(collection.rows),
                {f"{rel}/chunk_0", f"{rel}/chunk_1"},
            )


if __name__ == "__main__":
    unittest.main()
