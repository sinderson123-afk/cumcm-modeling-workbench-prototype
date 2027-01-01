import unittest
from pathlib import Path

import RAG_Indexer as rag_indexer

CORPUS = Path(__file__).parent / "fixtures" / "corpus"


class FixtureCorpusTests(unittest.TestCase):
    def test_scan_finds_synthetic_papers(self):
        found = rag_indexer.scan_supported_markdown(db_root=CORPUS)
        keys = sorted(key for _, key in found)
        self.assertTrue(any("2099_基于整数规划的仓库选址模型.md" in k for k in keys), keys)
        self.assertTrue(any("Synthetic_Traffic_Flow" in k for k in keys), keys)

    def test_chunk_synthetic_paper(self):
        paper = CORPUS / "CUMCM" / "2099" / "2099_基于整数规划的仓库选址模型.md"
        chunks = rag_indexer.chunk_document(paper.read_text("utf-8"), paper.name, "2099")
        self.assertGreater(len(chunks), 0)


if __name__ == "__main__":
    unittest.main()
