"""Reproduce retrieval and alias comparisons from the existing local snapshots."""

import argparse
import csv
import json
import re
import sqlite3
import sys
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backend.parsing import digest, tokenize
from backend.quality import fingerprint, graph_snapshot, project_graph
from backend.store import SOURCE_SEARCH_METHOD, Store


def legacy_rank(store, query):
    terms = list(dict.fromkeys(tokenize(query)))[:40]
    expression = " OR ".join(f'"{term}"' for term in terms)
    rows = store.rows(
        """SELECT p.document_id,p.page,p.title,p.text,d.name,bm25(pages_fts) score
           FROM pages_fts JOIN pages p ON p.document_id=pages_fts.document_id AND p.page=pages_fts.page
           JOIN documents d ON d.id=p.document_id
           WHERE pages_fts MATCH ? AND d.removed=0 AND d.status!='source_changed'
           ORDER BY score LIMIT 8""",
        (expression,),
    )
    for rank, row in enumerate(rows, 1):
        row.update(rank=rank, matched_terms=[term for term in terms if term in set(tokenize(row["text"]))])
    return rows


def alias_comparison(snapshot):
    items = snapshot["items"]
    entities = {row["name"]: row for row in items if row["kind"] == "entity"}
    relations = [row for row in items if row["kind"] == "relation"]
    degree = Counter(name for row in relations for name in (row["source"], row["target"]))
    groups = defaultdict(list)
    for name in entities:
        label = unicodedata.normalize("NFKC", name).strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9 -]*", label):
            groups[re.sub(r"[ -]", "", label).casefold()].append(name)
    rules, deferred = [], []
    for names in sorted(groups.values()):
        if len(names) < 2:
            continue
        by_type = defaultdict(list)
        for name in names:
            by_type[entities[name]["type"]].append(name)
        if len(by_type) > 1:
            deferred.append({"variants_by_type": dict(by_type), "reason": "不同抽取类型，跨类型合并待核验"})
        for group in by_type.values():
            canonical = min(group, key=lambda name: (-degree[name], name.casefold(), name))
            rules.extend({"alias": name, "canonical": canonical, "reason": "ASCII 大小写、空格或连字符变体，抽取类型相同"}
                         for name in sorted(group) if name != canonical)

    raw, projected = project_graph(items, []), project_graph(items, rules)

    def chunk_ids(rows):
        return sorted({source["chunk_id"] for row in rows for source in row["sources"]})

    cases = []
    alias_lookup = {rule["alias"]: rule["canonical"] for rule in rules}
    terms = sorted(set(alias_lookup) | set(alias_lookup.values()) | ({"BERT", "Transformer"} & entities.keys()))
    for name in terms:
        case = {"query": name, "normalized": alias_lookup.get(name, name)}
        for key, graph, target in [("raw", raw, name), ("normalized_projection", projected, case["normalized"])]:
            node = next(n for n in graph["nodes"] if n["id"] == target)
            links = [edge for edge in graph["edges"] if target in (edge["source"], edge["target"])]
            case[key] = {"members": node["raw_members"], "edges": len(links), "chunks": chunk_ids([node, *links])}
        assert set(case["raw"]["chunks"]) <= set(case["normalized_projection"]["chunks"])
        cases.append(case)
    assert chunk_ids(raw["nodes"] + raw["edges"]) == chunk_ids(projected["nodes"] + projected["edges"])
    return {
        "kind": "development_structural_alias_comparison",
        "graph_sha256": snapshot["snapshot"], "index_id": snapshot["index_id"],
        "rule_sha256": fingerprint(rules), "rules": rules, "cross_type_deferred": deferred,
        "counts": projected["changes"], "distinct_source_chunks": len(chunk_ids(projected["nodes"] + projected["edges"])),
        "cases": cases, "answer_quality": None, "human_alias_labels": None,
        "semantic_review_candidates": [
            {"members": sorted(name for name in entities if "隐马尔" in name),
             "reason": "中文写法、HMM 缩写与概念层级需人工确认"},
        ],
        "noise_review_candidates": [
            {"name": name, "sources": entities[name]["sources"]}
            for name in sorted(entities)
            if any(value in name for value in ("最大炳", "标注偏执", "12x", "Two Copies"))
        ],
    }


def run():
    material_path = ROOT / "research/stage6/materials.json"
    material = json.loads(material_path.read_text(encoding="utf-8"))
    queries = ["RNN 和 LSTM 有什么区别？", "BERT 和 GPT-1 有什么区别？", "什么是隐马尔可夫模型？", "Self-Attention"]
    with TemporaryDirectory(prefix="nlp-read-only-") as folder:
        data = Path(folder)
        with closing(sqlite3.connect((ROOT / "data/catalog.sqlite").as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(data / "catalog.sqlite")) as destination:
                source.backup(destination)
        store = Store(data)
        index_id = material["index_id"]
        snapshot = graph_snapshot(SimpleNamespace(data_dir=ROOT / "data", index_id=index_id), store)
        index = ROOT / "data/indexes" / index_id / index_id
        return {
            "material_sha256": digest(material_path), "index_id": index_id,
            "indexed_text_sha256": digest(index / "kv_store_text_chunks.json"),
            "vectors_sha256": digest(index / "vdb_chunks.json"),
            "analysis_code_sha256": digest(Path(__file__)),
            "retrieval": {
                "method_before": "sqlite_fts5_lexical", "method_after": SOURCE_SEARCH_METHOD,
                "scope": "original-course-catalog", "human_qrels": None,
                "cases": [{"query": q, "before": legacy_rank(store, q), "after": store.search(q)} for q in queries],
            },
            "alias": alias_comparison(snapshot), "model_requests": 0,
        }


def relevance_template(result, output):
    fields = ["query_id", "query", "scope", "document_id", "page", "document_name", "title",
              "rank_before", "rank_after", "url", "relevance_0_1_2", "evidence_support", "reviewer", "reviewed_at", "notes"]
    with output.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for number, case in enumerate(result["retrieval"]["cases"], 1):
            pages = {}
            for variant in ("before", "after"):
                for hit in case[variant]:
                    key = (hit["document_id"], hit["page"])
                    row = pages.setdefault(key, {
                        "query_id": f"dev-lexical-{number}", "query": case["query"], "scope": "course_catalog_pool",
                        "document_id": hit["document_id"], "page": hit["page"], "document_name": hit["name"],
                        "title": hit["title"], "url": f"http://127.0.0.1:8765/api/documents/{hit['document_id']}/file#page={hit['page']}",
                    })
                    row["rank_" + variant] = hit["rank"]
            writer.writerows(pages.values())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Write the inspection record to this path")
    parser.add_argument("--qrels-template", type=Path, help="Export unjudged pooled pages for human relevance review")
    args = parser.parse_args()
    observations = run()
    result = json.dumps(observations, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
    if args.qrels_template:
        relevance_template(observations, args.qrels_template)
