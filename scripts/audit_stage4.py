"""Zero model requests: source fingerprints, OCR risks, graph and candidate audits."""

import collections
import csv
import json
import re
import sqlite3
import sys
from difflib import SequenceMatcher
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.chunking import make_chunks
from backend.config import Settings
from backend.parsing import digest
from backend.quality import folded, graph_snapshot, project_graph
from backend.store import Store, now

CATEGORIES = (
    "content_missing",
    "formula",
    "english_terms",
    "diagram",
    "repeated_header_footer",
    "reading_order",
    "broken_lines",
    "abnormal_characters",
    "table_structure",
)
SELECTION = {
    1: [44, 45, 65],
    5: [52, 54, 56, 57, 58],
    6: [86, 87, 88, 89],
    7: [18, 25, 29, 53],
    8: [23, 29, 30, 31, 38],
    9: [16, 18, 62, 68, 69, 75, 78],
    10: [13, 18, 22, 31, 33, 43, 66, 67],
    11: [20, 22, 31, 32],
}
REASONS = {
    1: "NLP 定义、NLU/NLG 与任务粒度",
    5: "HMM 状态、转移、发射、要素及基本问题",
    6: "CRF 随机场与全局条件建模；检查公式",
    7: "语言概率、n-gram、平滑与困惑度",
    8: "词表示、CBOW/Skip-gram 架构与负采样",
    9: "RNN 历史依赖、梯度及 LSTM 门控图",
    10: "注意力计算、多头、位置与 BERT/GPT；复用原试点",
    11: "预训练范式与训练阶段；课程叙述需审核",
}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), "utf-8")


def ocr_risks(text, meta, repeated=()):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    risks = {k: [] for k in CATEGORIES}
    if len(text.strip()) < 60:
        risks["content_missing"].append("少于60字符；可能为正常标题/结束页，也可能漏识别")
    if meta.get("formula_markers", 0) or re.search(r"[=∑∏∫αβπθ]|P\(|softmax|sigmoid", text, re.I):
        risks["formula"].append("含数学记号/公式；二维上下标及分式未结构化验证")
    if any(len(w) >= 22 for w in re.findall(r"[A-Za-z]+", text)) or re.search(
        r"moedel|Contert|Softmac|DLDT|DDDT|seq2seg|摘损失", text
    ):
        risks["english_terms"].append("连写长词或疑似术语/OCR替换；需对照原图")
    # All scanned slide pages contain an image. It is NOT proof of a semantic diagram.
    if meta.get("possible_scan") and (len(text) < 180 or len(re.findall(r"\b[a-zA-Z]\d?\b", text)) >= 8):
        risks["diagram"].append("扫描页文字稀疏或符号密集；图结构/箭头未进入线性文本")
    matches = [
        v for v in lines[:2] + lines[-2:] if folded(v) in repeated or re.fullmatch(r"Page\s*\d+", v, re.I)
    ]
    if matches:
        risks["repeated_header_footer"].append("重复边界行候选：" + " / ".join(matches)[:120])
    boxes = meta.get("ocr_boxes") or []
    coords = [(b.get("bbox") or [[0, 0]])[0] for b in boxes]
    if any(coords[i][1] + 45 < coords[i - 1][1] for i in range(1, len(coords))) or risks["formula"]:
        risks["reading_order"].append("OCR框行序回跳或二维公式/多栏；语义阅读顺序待核")
    if sum(len(line) <= 5 for line in lines) >= 5 or re.search(r"[A-Za-z]-\n[A-Za-z]", text):
        risks["broken_lines"].append("短碎行/英文跨行连接候选；可能源于公式或图标签")
    if "\ufffd" in text or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff]", text):
        risks["abnormal_characters"].append("替换字符、控制字符或私用码位")
    if (
        meta.get("tables")
        or sum(len(re.findall(r"\d+\.\d+", line)) for line in lines) >= 8
        or re.search(r"项目\n内容|矩阵|matrix", text, re.I)
    ):
        risks["table_structure"].append(
            "表格/矩阵候选；单元格顺序未验证（table_detection=" + str(meta.get("table_detection")) + "）"
        )
    return {k: v for k, v in risks.items() if v}


def audit():
    s = Settings()
    store = Store(s.data_dir)
    out = s.root / "research/stage4"
    docs = store.rows("SELECT * FROM documents WHERE removed=0 ORDER BY name")
    pages, plan_pages, topic = [], [], {}
    duplicate_page_groups = {}
    for doc in docs:
        lec = int(re.search(r"lec(\d+)", doc["name"]).group(1))
        topic[lec] = doc
        rows = store.pages(doc["id"])
        boundaries = collections.Counter(
            folded(line.strip())
            for r in rows
            for line in (r["text"].splitlines()[:2] + r["text"].splitlines()[-2:])
            if len(line.strip()) >= 3
        )
        repeated = {v for v, n in boundaries.items() if n >= max(4, len(rows) // 5)}
        for row in rows:
            duplicate_text = folded(re.sub(r"(?im)^Page\s*\d+\s*$", "", row["text"]))
            if len(duplicate_text) > 80:
                duplicate_page_groups.setdefault(duplicate_text, []).append(
                    {"name": doc["name"], "document_id": doc["id"], "page": row["page"]}
                )
            meta = row["metadata"] if isinstance(row["metadata"], dict) else json.loads(row["metadata"])
            risk = ocr_risks(row["text"], meta, repeated)
            entry = {
                "document_id": doc["id"],
                "name": doc["name"],
                "page": row["page"],
                "printed_slide": meta.get("printed_slide_number"),
                "title": row["title"],
                "characters": len(row["text"]),
                "risks": risk,
                "risk_count": len(risk),
                "ocr_confidence": meta.get("ocr_confidence_mean"),
                "source_sha256": doc["sha256"],
                "text_sha256": __import__("hashlib").sha256(row["text"].encode()).hexdigest(),
                "image_url": f"/api/documents/{doc['id']}/pages/{row['page']}/image",
                "url": f"/api/documents/{doc['id']}/file#page={row['page']}",
            }
            pages.append(entry)
            if row["page"] in SELECTION.get(lec, []):
                plan_pages.append(
                    {
                        **entry,
                        "topic": REASONS[lec],
                        "selection_reason": REASONS[lec]
                        + (
                            "；公式/图示须保留原图入口"
                            if risk.get("formula") or risk.get("diagram")
                            else "；文本解释较完整"
                        ),
                        "reuse_seed": any(
                            p["document_id"] == doc["id"] and p["page"] == row["page"]
                            for p in s.kg_scope["pages"]
                        ),
                    }
                )
    assert len(plan_pages) == 40, len(plan_pages)
    ocr = {
        "created_at": now(),
        "method": "rule-risk-v1, all physical pages; not OCR accuracy",
        "pages": len(pages),
        "nonempty": sum(p["characters"] > 0 for p in pages),
        "characters": sum(p["characters"] for p in pages),
        "categories": CATEGORIES,
        "risk_counts": {k: sum(k in p["risks"] for p in pages) for k in CATEGORIES},
        "priority_pages": sorted(pages, key=lambda p: (-p["risk_count"], p["name"], p["page"]))[:50],
        "per_document": [
            {
                "name": d["name"],
                "pages": sum(p["document_id"] == d["id"] for p in pages),
                "risk_pages": sum(p["document_id"] == d["id"] and bool(p["risks"]) for p in pages),
            }
            for d in docs
        ],
        "cross_pdf_duplicate_groups": [
            v for v in duplicate_page_groups.values() if len({p["document_id"] for p in v}) > 1
        ],
        "limitations": "规则只标风险。扫描图、表格与公式无法凭线性文本恢复；低字数可能为正常封面。置信度不是准确率。",
    }
    write(out / "ocr_audit.json", ocr)
    (out / "ocr_risks.jsonl").write_text(
        "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pages), "utf-8"
    )
    with (out / "ocr_risks.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["name", "page", "printed_slide", "characters", "risk_count", *CATEGORIES, "url"]
        )
        w.writeheader()
        for p in pages:
            w.writerow(
                {
                    **{k: p[k] for k in ["name", "page", "printed_slide", "characters", "risk_count", "url"]},
                    **{k: " / ".join(p["risks"].get(k, [])) for k in CATEGORIES},
                }
            )
    scope = {
        "name": "course-multichapter-40-raw-v1",
        "pages": [{"document_id": p["document_id"], "page": p["page"]} for p in plan_pages],
    }
    write(s.root / "config/kg_expansion.json", scope)
    chunks = []
    for doc in docs:
        selected = {p["page"] for p in plan_pages if p["document_id"] == doc["id"]}
        chunks.extend(make_chunks(doc["id"], [p for p in store.pages(doc["id"]) if p["page"] in selected], s))
    import tiktoken

    enc = tiktoken.get_encoding("cl100k_base")
    new = [
        c
        for c in chunks
        if not all(
            any(p["document_id"] == c["document_id"] and p["page"] == n for p in s.kg_scope["pages"])
            for n in range(c["page_start"], c["page_end"] + 1)
        )
    ]
    plan = {
        "status": "awaiting_new_authorization",
        "pages": plan_pages,
        "page_count": len(plan_pages),
        "topics": len(SELECTION),
        "documents": len({p["document_id"] for p in plan_pages}),
        "chunks": len(chunks),
        "new_chunks": len(new),
        "seed_pages": sum(p["reuse_seed"] for p in plan_pages),
        "text_tokens_cl100k": sum(len(enc.encode(c["text"], disallowed_special=())) for c in chunks),
        "new_text_tokens_cl100k": sum(len(enc.encode(c["text"], disallowed_special=())) for c in new),
        "new_text_utf8_bytes": sum(len(c["text"].encode()) for c in new),
        "chunk_density": [
            {
                "document_id": d["id"],
                "name": d["name"],
                "chunks": sum(c["document_id"] == d["id"] for c in chunks),
                "text_tokens_cl100k": sum(
                    len(enc.encode(c["text"], disallowed_special=()))
                    for c in chunks
                    if c["document_id"] == d["id"]
                ),
            }
            for d in docs
            if any(p["document_id"] == d["id"] for p in plan_pages)
        ],
        "caps": {
            "llm_requests": 160,
            "input_tokens": 800000,
            "output_tokens": 240000,
            "usd": 0.60,
            "embedding_requests": 500,
            "embedding_input_tokens": 300000,
            "cny": 0,
            "concurrency": 1,
            "llm_retries": 1,
            "embedding_retries": 1,
        },
        "price": {
            "input_usd_per_million": 0.3,
            "output_usd_per_million": 1.2,
            "cache_hit_usd_per_million": 0.006,
            "checked_at": now(),
            "url": "https://api-docs.deepseek.com/quick_start/pricing/",
            "basis": "peak non-cache conservative; BGE free price must be reconfirmed before execution",
        },
        "estimated_range": {
            "llm_attempts": [len(new), len(new) * 2 + 25],
            "input_tokens": [len(new) * 1900, len(new) * 6000],
            "output_tokens": [len(new) * 500, len(new) * 2200],
            "embedding_attempts": [len(new) * 4, len(new) * 10],
            "usd": [
                round((len(new) * 1900 * 0.3 + len(new) * 500 * 1.2) / 1e6, 4),
                round((len(new) * 6000 * 0.3 + len(new) * 2200 * 1.2) / 1e6, 4),
            ],
        },
        "scope_note": "Build and reload only, no batch QA or alias-vector ablation calls authorized. Seed5 reused without API calls. Query experiments require a separate plan.",
    }
    prior_path = out / "expansion_plan.json"
    if prior_path.exists():
        prior = json.loads(prior_path.read_text("utf-8"))

        def page_versions(value):
            return [
                (p["document_id"], p["page"], p.get("text_sha256"), p.get("source_sha256"))
                for p in value.get("pages", [])
            ]

        if prior.get("status") == "built_and_reloaded" and page_versions(prior) == page_versions(plan):
            plan["status"] = prior["status"]
            plan["actual"] = prior["actual"]
    write(out / "expansion_plan.json", plan)
    snap = graph_snapshot(s, store)
    rules = [
        {
            "alias": "TransformerBlock",
            "canonical": "Transformer Block",
            "origin": "agent_evidence_review",
            "reason": "同一物理页66同一图示，描述一致；只合并空格形式，不据相似字面合并其他概念",
            "reviewer": None,
            "conflict": None,
        }
    ]
    write(out / "aliases.json", {"snapshot": snap["snapshot"], "rules": rules})
    projection = project_graph(snap["items"], rules)
    write(out / "normalized_graph.json", {"snapshot": snap["snapshot"], **projection})
    write(out / "graph_items.json", snap)
    # Persistent ledgers, not past reports, are the source of request counts.
    ledgers = {}
    for kind, path, campaign in [
        ("llm", "llm_usage.sqlite", s.llm_budget_id),
        ("embedding", "kg_embedding_tokens.sqlite", s.kg_embedding_budget_id),
    ]:
        with sqlite3.connect(s.data_dir / path) as db:
            rows = db.execute("SELECT event FROM requests WHERE campaign=?", (campaign,)).fetchall()
        events = [json.loads(raw) for (raw,) in rows if raw]
        build = [e for e in events if e.get("operation_id", "").startswith("index-")]
        ledgers[kind] = {
            "campaign": campaign,
            "attempts": len(rows),
            "successful": sum(e.get("error") is None for e in events),
            "input_tokens": sum(e.get("input_tokens") or 0 for e in events),
            "output_tokens": sum(e.get("output_tokens") or 0 for e in events),
            "estimated_cost": sum(e.get("estimated_cost") or 0 for e in events),
            "currency": "USD" if kind == "llm" else "CNY",
            "retry_attempts": sum(e.get("retry", 0) > 0 for e in events),
            "build_only": {
                "attempts": len(build),
                "input_tokens": sum(e["input_tokens"] or 0 for e in build),
                "output_tokens": sum(e["output_tokens"] or 0 for e in build),
                "estimated_cost": sum(e["estimated_cost"] or 0 for e in build),
            },
        }
    candidates = [
        json.loads(line)
        for line in (s.root / "research/datasets/candidates.jsonl").read_text("utf-8-sig").splitlines()
        if line.strip()
    ]
    index_scope = {(p["document_id"], p["page"]) for p in s.kg_scope["pages"]}
    new_scope = {(p["document_id"], p["page"]) for p in plan_pages}
    checked = []
    seen = {}
    duplicates = []
    for q in candidates:
        key = folded(q["question"])
        if key in seen:
            duplicates.append([seen[key], q["id"]])
        seen[key] = q["id"]
        ev = q.get("candidate_evidence", [])
        valid = []
        for e in ev:
            p = store.rows(
                "SELECT text FROM pages WHERE document_id=? AND page=?", (e.get("document_id"), e.get("page"))
            )
            valid.append(
                {
                    "document_id": e.get("document_id"),
                    "page": e.get("page"),
                    "page_exists": bool(p),
                    "quote_exact": bool(p and e.get("quote") and e["quote"] in p[0]["text"]),
                    "existing5": (e.get("document_id"), e.get("page")) in index_scope,
                    "proposed40": (e.get("document_id"), e.get("page")) in new_scope,
                }
            )
        checked.append(
            {
                "id": q["id"],
                "question_type": q["question_type"],
                "reference_answer_present": bool(q.get("reference_answer")),
                "gold_present": bool(q.get("gold_evidence")),
                "review_status": q["review_status"],
                "evidence_checks": valid,
                "semantic_consistency": "requires_human",
                "ambiguity": "requires_human",
                "notes": ["候选页匹配不等于答案证据", "多证据问题需要人工确认全部推理环节"]
                if q["question_type"] in ("multi_hop", "cross_chapter")
                else ["证据语义支持尚待人工确认"],
            }
        )
    qa = {
        "count": len(candidates),
        "duplicate_questions": duplicates,
        "near_duplicate_candidates": [
            [a["id"], b["id"]]
            for i, a in enumerate(candidates)
            for b in candidates[i + 1 :]
            if SequenceMatcher(None, folded(a["question"]), folded(b["question"])).ratio() >= 0.78
        ],
        "duplicate_ids": len(candidates) - len({q["id"] for q in candidates}),
        "types": dict(collections.Counter(q["question_type"] for q in candidates)),
        "missing_reference_answers": sum(not q.get("reference_answer") for q in candidates),
        "human_approved": sum(q["review_status"] == "approved" for q in candidates),
        "invalid_candidate_pages": sum(not e["page_exists"] for q in checked for e in q["evidence_checks"]),
        "inexact_quotes": sum(not e["quote_exact"] for q in checked for e in q["evidence_checks"]),
        "candidate_any_existing5": sum(any(e["existing5"] for e in q["evidence_checks"]) for q in checked),
        "candidate_any_proposed40": sum(any(e["proposed40"] for e in q["evidence_checks"]) for q in checked),
        "items": checked,
        "warning": "候选证据范围命中不能代替金标准召回；原始候选内容未修改",
    }
    write(out / "candidate_audit.json", qa)
    audit = {
        "created_at": now(),
        "source_index": s.index_id,
        "source_snapshot": snap["snapshot"],
        "documents": len(docs),
        "pdf_hashes_match": all(digest(Path(d["path"])) == d["sha256"] for d in docs),
        "ocr": {k: ocr[k] for k in ["pages", "nonempty", "characters"]},
        "entities": sum(i["kind"] == "entity" for i in snap["items"]),
        "relations": sum(i["kind"] == "relation" for i in snap["items"]),
        "entity_types": dict(collections.Counter(i["type"] for i in snap["items"] if i["kind"] == "entity")),
        "invalid_relationships": sum(
            i["source"] == i["target"] for i in snap["items"] if i["kind"] == "relation"
        ),
        "isolated": len(snap["isolated"]),
        "missing_source_mappings": sum(
            bool(i["missing_chunk_ids"]) or not i["sources"] for i in snap["items"]
        ),
        "direction": "undirected GraphML; semantic direction needs evidence adjudication",
        "normalization": projection["changes"],
        "ledgers": ledgers,
        "llm_spec": s.llm_spec,
        "embedding_spec": s.embedding_spec,
        "quality": {
            "entity_accuracy": None,
            "relation_accuracy": None,
            "alias_conflict_rate": None,
            "no_evidence_relation_ratio": None,
        },
        "noise_candidates": [
            "12x",
            "Mask (opt.)",
            "Devlin",
            "Chang",
            "Lee",
            "Toutanova",
            "ACL 2019",
            "Transformer应用",
        ],
        "ambiguous_aliases": [
            ["Transformer", "Transformer模型"],
            ["多头自注意力", "Multi-Head Attention"],
            ["全连接层", "全连接网络"],
        ],
        "protected_distinctions": [
            ["BERT", "Transformer的编码器"],
            ["Self-Attention", "Multi-Head Attention"],
            ["Transformer", "Transformer Block"],
        ],
        "cost_note": "Provider token logs and configured peak-price estimates; not an account invoice.",
    }
    write(out / "audit.json", audit)
    print(
        json.dumps(
            {
                k: audit[k]
                for k in [
                    "documents",
                    "pdf_hashes_match",
                    "ocr",
                    "entities",
                    "relations",
                    "normalization",
                    "ledgers",
                ]
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    audit()
