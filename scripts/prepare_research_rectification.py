"""Write additive research annotations and local-only plans; never approve or call models."""

import json
import copy
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
import tiktoken

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.store import Store, now
from backend.expansion import expansion_settings
from backend.text_baseline import TextBaseline
from backend.research_schema import ResearchLabels, EXPOSURES, PROTOCOL
from backend.quality import fingerprint, folded
from backend.parsing import digest
from backend.chunking import make_chunks


def scope_inventory(settings, store, sources):
    encoder = tiktoken.get_encoding("cl100k_base")
    result = {}
    for strategy in ["fixed", "structure"]:
        cfg = copy.copy(settings)
        cfg.strategy = strategy
        chunks = []
        for source in sources:
            pages = {p["page"] for p in source["pages"]}
            doc = source["pages"][0]["document_id"]
            chunks += make_chunks(doc, [p for p in store.pages(doc) if p["page"] in pages], cfg)
        result[strategy] = {
            "chunks": len(chunks),
            "tokens_including_source": sum(
                len(encoder.encode(c["text"], disallowed_special=())) for c in chunks
            ),
        }
    n = result["structure"]["chunks"]
    budget = {
        "status": "not_authorized; historical rates for sizing only",
        "excludes": ["question answering", "reranker", "ablation", "other pages"],
        "structure_chunks": n,
        "llm_attempt_range": [n, n * 6],
        "input_token_envelope": [n * 1900, n * 12000],
        "output_token_envelope": [n * 500, n * 4400],
        "usd_envelope_historical": [
            round(n * (inp * settings.llm_input_price + out * settings.llm_output_price) / 1e6, 6)
            for inp, out in [(1900, 500), (12000, 4400)]
        ]
        if settings.llm_input_price is not None and settings.llm_output_price is not None
        else None,
        "bge_attempt_envelope": [n, n * 12],
        "bge_input_token_upper_envelope": n * 8192 * 3,
        "basis": "35 new chunks previously used 35 LLM attempts, 68540 input/19899 output tokens and 156 BGE attempts; upper envelope allows extra extraction/merge and one retry. Actual plan must bind chunks, current model pricing, new campaign and explicit authorization.",
    }
    return result, budget


def main():
    s = Settings()
    store = Store(s.data_dir)
    out = s.root / "research/rectification"
    out.mkdir(exist_ok=True)
    original = [
        json.loads(line)
        for line in (s.root / "research/datasets/candidates.jsonl").read_text("utf-8-sig").splitlines()
        if line.strip()
    ]
    current = json.loads((s.root / "research/stage6/materials.json").read_text("utf-8"))
    scope = {(p["document_id"], p["page"]) for p in current["scope_pages"]}
    historical = json.loads(
        (s.root / "research/deepseek/runs/6e273870910702a5/retrieval.json").read_text("utf-8")
    )["results"]
    history_text = json.dumps(historical, ensure_ascii=False)
    full = {}
    for row in original:
        peers = [
            {
                "id": other["id"],
                "similarity": round(
                    SequenceMatcher(None, folded(row["question"]), folded(other["question"])).ratio(), 3
                ),
            }
            for other in original
            if other["id"] != row["id"]
        ]
        evidence = row.get("gold_evidence") or row.get("candidate_evidence", [])
        findings = []
        if not row.get("reference_answer", "").strip():
            findings.append("缺参考答案；完整答案正确性待人工")
        if not evidence:
            findings.append("缺候选证据；需要先定位原文")
        checks = []
        for e in evidence:
            page = store.rows(
                "SELECT text FROM pages WHERE document_id=? AND page=?", (e["document_id"], e["page"])
            )
            checks.append(
                {
                    "document_id": e["document_id"],
                    "page": e["page"],
                    "in_current40": (e["document_id"], e["page"]) in scope,
                    "quote_exact": bool(page and e.get("quote") and e["quote"] in page[0]["text"]),
                }
            )
        near = sorted(peers, key=lambda r: -r["similarity"])[:3]
        full[row["id"]] = {
            "question": row["question"],
            "exact_duplicate_ids": [
                r["id"]
                for r in original
                if r["id"] != row["id"] and folded(row["question"]) == folded(r["question"])
            ],
            "near_wording_candidates": near,
            "evidence_checks": checks,
            "findings": findings,
            "semantic_duplicate_status": "pending_human_review",
            "answer_correctness": "pending_human_review",
            "split": "development" if any(c["in_current40"] for c in checks) else "unassigned",
            "independence": "not_certified; candidate pool already visible during development",
        }
    amendments = {}
    for row in current["items"]:
        category = row["category"]
        content = {"unanswerable": "application", "cross_chapter": "synthesis", "multi_hop": "synthesis"}.get(
            category, category
        )
        if row["id"] in {"nlp-025", "nlp-053", "nlp-057", "nlp-058", "nlp-059"}:
            content = "formula"
        chapters = {e["document_id"] for e in row["gold_evidence"]}
        types = (
            ["insufficient"]
            if category == "unanswerable"
            else ["integration" if len(row["gold_evidence"]) > 1 else "single"]
        )
        if len(chapters) > 1:
            types.append("cross_chapter")
        if row["requires_image"]:
            types.append("diagram")
        labels = ResearchLabels(
            content_type=content,
            evidence_types=types,
            split="development",
            split_basis="已用于当前40页范围及候选题开发；未声明独立测试",
            exposures={k: True if k == "page_selection" else None for k in EXPOSURES},
            exposure_notes="同主题已参与早期开发；其余逐项用途需审核人核实，未知不当作未使用",
            point_evidence_groups={
                p["id"]: [p["evidence_indices"]] for p in row["scoring_points"] if p["evidence_indices"]
            },
        )
        findings = [x["finding"] for x in row["review_checks"]]
        if category == "multi_hop":
            findings.append("重新分类为多证据整合：尚无逐步中间结论和移除证据必要性的人工证明；不计严格多跳")
        if row["requires_image"]:
            findings.append("必须判断模型实际可读的OCR是否足够；人工可看原图不能代替文本输入可答性")
        findings += [
            "权重当前均为1；信息完整性、重复计分、多解及课程依赖性需人工逐点确认",
            "高通用知识题存在LLM常识直接作答风险；建议由独立LLM-only诊断量化，尚未执行",
        ]
        amendments[row["id"]] = {
            "automatic_check": "passed" if not full[row["id"]]["exact_duplicate_ids"] else "flagged",
            "ai_recommendation": "review" if row["requires_image"] else "accept_draft",
            "findings": findings,
            "suggested_action": "核对证据、标签和开发记录后由人批准；风险题可标需进一步核验",
            "debug_similarity": "history contains related terms"
            if any(
                term in history_text
                for term in re.findall(r"BERT|GPT|Transformer|Self-Attention", row["question"])
            )
            else "unknown",
            "amendment": {
                "research": labels.model_dump(),
                "category": "cross_chapter"
                if category == "multi_hop" and len(chapters) > 1
                else "principle"
                if category == "multi_hop"
                else category,
            },
        }
    audit = {
        "at": now(),
        "protocol": PROTOCOL,
        "full100": full,
        "current40": amendments,
        "source_sha256": {
            name: digest(s.root / name)
            for name in ["research/datasets/candidates.jsonl", "research/stage6/materials.json"]
        },
        "human_approved": 0,
        "strict_multi_hop_confirmed": 0,
    }
    (out / "question_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), "utf-8")
    text = TextBaseline.build(expansion_settings(s), store)
    independent = []
    for number, start, end in [(2, 35, 46), (4, 16, 27)]:
        doc = next(
            d
            for d in store.rows("SELECT * FROM documents WHERE removed=0")
            if d["name"].startswith(f"lec{number} ")
        )
        pages = [{"document_id": doc["id"], "page": n} for n in range(start, end + 1)]
        assert not any((p["document_id"], p["page"]) in scope for p in pages)
        independent.append(
            {
                "name": doc["name"],
                "source_sha256": doc["sha256"],
                "pages": pages,
                "page_titles": [
                    {"page": p["page"], "title": p["title"]}
                    for p in store.pages(doc["id"])
                    if start <= p["page"] <= end
                ],
            }
        )
    plan = {
        "scope_fixed_at": now(),
        "rule": "预先固定两个连续12页段，来自未进入40页图谱的lec2/lec4；此后再出题，不根据模型答案换页",
        "id": fingerprint(independent)[:20],
        "sources": independent,
        "status": "scope_planned_not_indexed",
        "questions_generated": 0,
        "model_calls": 0,
        "split": "candidate_validation_or_held_out; human exposure audit required",
        "budget_state": "pending_new_plan_after_chunk_inventory; no new request authorized",
    }
    plan["offline_chunk_inventory"], plan["provisional_build_only_budget"] = scope_inventory(
        expansion_settings(s), store, independent
    )
    (out / "independent_scope.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), "utf-8")
    print(
        json.dumps(
            {
                "audited_full": len(full),
                "audited_current": len(amendments),
                "content_types": dict(
                    Counter(a["amendment"]["research"]["content_type"] for a in amendments.values())
                ),
                "text_baseline": text.manifest,
                "independent_scope": plan["id"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
