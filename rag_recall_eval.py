"""Reproducible document-level recall evaluation for the local RAG index.

The benchmark uses indexed papers as ground truth and creates two queries per
sampled paper:

* identity: the paper filename/stem, to detect missing or unreachable sources;
* semantic: a title-free passage selected from the paper body.

Because each query has one known relevant source, document-level Recall@K is
equivalent to Hit@K.  This is an index/retriever self-recall benchmark rather
than a substitute for a manually labelled real-user query set.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import RAG_Chatbot as rag
from config import BASE_DIR


DEFAULT_REPORT = BASE_DIR / "workspace" / "rag_recall_report.json"
DEFAULT_K = (1, 5, 10, 20)


def _clean_text(text: str) -> str:
    text = re.sub(r"!\[[^]]*]\([^)]*\)", " ", text)
    text = re.sub(r"\[[^]]+]\([^)]*\)", " ", text)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"^\s{0,3}#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"\s+", " ", text)
    return text.strip(" |-#\t\r\n")


def _passage_query(rows: list[dict]) -> str | None:
    priority = {"abstract": 0, "keyword_anchor": 1, "paragraph": 2, "heading": 3}
    ordered = sorted(
        rows,
        key=lambda row: (
            priority.get(str(row.get("anchor_type", "")), 9),
            int(row.get("priority", 99) or 99),
            int(row.get("chunk_index", 999999) or 999999),
        ),
    )
    filename = Path(str(rows[0].get("filename", ""))).stem.lower() if rows else ""
    candidates: list[tuple[float, str]] = []
    for row in ordered[:12]:
        clean = _clean_text(str(row.get("text", "")))
        for sentence in re.split(r"(?<=[。！？!?;；.])\s+|[\r\n]+", clean):
            sentence = sentence.strip()
            if not 55 <= len(sentence) <= 280:
                continue
            if filename and filename in sentence.lower():
                continue
            latin_words = re.findall(r"[A-Za-z][A-Za-z0-9'-]+", sentence)
            han_chars = re.findall(r"[\u4e00-\u9fff]", sentence)
            if len(latin_words) < 10 and len(han_chars) < 28:
                continue
            token_diversity = len(set(word.lower() for word in latin_words)) + len(set(han_chars))
            formula_bonus = min(15, len(re.findall(r"[$=<>α-ωΑ-Ω]", sentence)))
            candidates.append((token_diversity + formula_bonus, sentence))
        if len(candidates) >= 12:
            break
    if not candidates:
        for row in ordered:
            clean = _clean_text(str(row.get("text", "")))
            if len(clean) >= 80 and (not filename or filename not in clean[:240].lower()):
                return clean[:240]
        return None
    return max(candidates, key=lambda item: item[0])[1]


def _identity_query(filename: str) -> str | None:
    stem = Path(filename).stem
    stem = re.sub(r"[_-]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem if len(stem) >= 4 else None


def _sample_cases(rows: list[dict], per_competition: int, seed: int) -> list[dict]:
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        source = str(row.get("source_path", ""))
        if source:
            by_source[source].append(row)

    pools: dict[str, list[dict]] = defaultdict(list)
    for source, source_rows in by_source.items():
        filename = str(source_rows[0].get("filename", Path(source).name))
        semantic = _passage_query(source_rows)
        identity = _identity_query(filename)
        if not semantic or not identity:
            continue
        competition = str(source_rows[0].get("competition", "CUMCM")).upper()
        pools[competition].append({
            "source_path": source,
            "filename": filename,
            "competition": competition,
            "identity": identity,
            "semantic": semantic,
        })

    rng = random.Random(seed)
    selected = []
    for competition in sorted(pools):
        candidates = sorted(pools[competition], key=lambda row: row["source_path"])
        rng.shuffle(candidates)
        selected.extend(candidates[:per_competition])
    return selected


def _document_ranking(rows: list[dict]) -> list[str]:
    ranking = []
    seen = set()
    for row in rows:
        source = str(row.get("source_path", ""))
        if source and source not in seen:
            seen.add(source)
            ranking.append(source)
    return ranking


def _rank_of(expected: str, ranking: list[str]) -> int | None:
    try:
        return ranking.index(expected) + 1
    except ValueError:
        return None


def _summarize(records: list[dict], ks: tuple[int, ...]) -> dict:
    summary: dict[str, dict] = {}
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        dimensions = (
            "overall",
            f"competition:{record['competition']}",
            f"query_type:{record['query_type']}",
            f"competition_query:{record['competition']}/{record['query_type']}",
        )
        for dimension in dimensions:
            groups[dimension].append(record)

    for group, items in sorted(groups.items()):
        systems = {}
        for system in ("vector", "lexical", "hybrid"):
            ranks = [item["ranks"][system] for item in items]
            metrics = {
                f"recall@{k}": round(sum(rank is not None and rank <= k for rank in ranks) / len(ranks), 4)
                for k in ks
            }
            metrics["mrr@20"] = round(
                sum((1 / rank) if rank is not None and rank <= 20 else 0 for rank in ranks) / len(ranks),
                4,
            )
            systems[system] = metrics
        summary[group] = {"queries": len(items), "systems": systems}
    return summary


def evaluate(per_competition: int, seed: int, ks: tuple[int, ...]) -> dict:
    collection = rag._get_chroma_collection()
    rows = rag._get_lexical_rows(collection)
    cases = _sample_cases(rows, per_competition=per_competition, seed=seed)
    max_k = max(ks)
    candidate_chunks = max(80, max_k * 8)
    return_chunks = max(40, max_k * 2)
    records = []
    started = time.time()

    queries = []
    for case in cases:
        queries.extend((
            (case, "identity", case["identity"]),
            (case, "semantic", case["semantic"]),
        ))

    for index, (case, query_type, query) in enumerate(queries, 1):
        vector_rows = rag.search_vector(query, n=candidate_chunks)
        lexical_rows = rag._lexical_search(query, n=candidate_chunks, collection=collection)
        hybrid_rows = rag._fuse_results(
            vector_rows, lexical_rows, n=return_chunks, query=query
        )
        rankings = {
            "vector": _document_ranking(vector_rows),
            "lexical": _document_ranking(lexical_rows),
            "hybrid": _document_ranking(hybrid_rows),
        }
        records.append({
            "source_path": case["source_path"],
            "filename": case["filename"],
            "competition": case["competition"],
            "query_type": query_type,
            "query": query,
            "ranks": {
                system: _rank_of(case["source_path"], ranking)
                for system, ranking in rankings.items()
            },
        })
        if index % 10 == 0 or index == len(queries):
            print(f"[eval] {index}/{len(queries)} queries", flush=True)

    competitions = defaultdict(set)
    for row in rows:
        competitions[str(row.get("competition", "CUMCM"))].add(row.get("source_path", ""))
    return {
        "benchmark": "document_self_recall_v1",
        "generated_at": datetime.now().astimezone().isoformat(),
        "limitations": (
            "Automatically generated index self-recall benchmark; semantic queries are "
            "title-free source passages, not manually labelled real-user questions."
        ),
        "seed": seed,
        "sampled_documents_per_competition": per_competition,
        "corpus": {
            "chunks": len(rows),
            "documents": len({row.get('source_path', '') for row in rows if row.get('source_path')}),
            "documents_by_competition": {key: len(value) for key, value in sorted(competitions.items())},
        },
        "query_count": len(records),
        "elapsed_seconds": round(time.time() - started, 2),
        "metrics": _summarize(records, ks),
        "records": records,
    }


def _print_summary(report: dict, ks: tuple[int, ...]) -> None:
    print("\nDocument-level recall (one known relevant source per query)")
    header = ["group", "system"] + [f"R@{k}" for k in ks] + ["MRR@20"]
    print("\t".join(header))
    for group, data in report["metrics"].items():
        if group != "overall" and not group.startswith("competition_query:"):
            continue
        for system, metrics in data["systems"].items():
            values = [group, system]
            values.extend(f"{metrics[f'recall@{k}']:.3f}" for k in ks)
            values.append(f"{metrics['mrr@20']:.3f}")
            print("\t".join(values))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-competition", type=int, default=30)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()
    if args.per_competition < 1:
        parser.error("--per-competition must be positive")

    report = evaluate(args.per_competition, args.seed, DEFAULT_K)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_summary(report, DEFAULT_K)
    print(f"\nReport: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
