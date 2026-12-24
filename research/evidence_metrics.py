"""Page relevance, literal evidence coverage and semantic sufficiency remain separate."""

from research.metrics import retrieval_metrics
from backend.research_schema import evidence_groups, evidence_id


def evidence_metrics(chunks, question, k=8):
    pages = list(
        dict.fromkeys(
            f"{c['document_id']}:{p}" for c in chunks for p in range(c["page_start"], c["page_end"] + 1)
        )
    )
    gold = question.get("gold_evidence", [])
    relevant = [f"{e['document_id']}:{e['page']}" for e in gold]
    result = retrieval_metrics(pages, relevant, k)
    ranked = pages[:k]
    result["returned_precision_at_k"] = (
        len(set(ranked) & set(relevant)) / len(ranked) if ranked and relevant else (0.0 if relevant else None)
    )
    result["returned_pages"] = len(ranked)
    hits = [
        any(
            c["document_id"] == e["document_id"]
            and c["page_start"] <= e["page"] <= c["page_end"]
            and bool(e.get("quote"))
            and e["quote"] in c.get("text", c.get("content", ""))
            for c in chunks
        )
        for e in gold
    ]
    result["evidence_recall"] = sum(hits) / len(hits) if hits else None
    result["all_gold_evidence_found"] = all(hits) if hits else None
    labels = question.get("research") or {}
    groups = evidence_groups(labels, gold)
    necessary = [group for point_groups in groups.values() for group in point_groups]
    matched = {evidence_id(e) for e, hit in zip(gold, hits) if hit}
    covered = [bool(matched.intersection(group)) for group in necessary]
    result["necessary_evidence_coverage"] = sum(covered) / len(covered) if covered else None
    result["structural_evidence_complete"] = all(covered) if covered else None
    steps = (
        labels.get("reasoning_steps", [])
        if "multi_hop" in labels.get("evidence_types", []) and labels.get("human_necessity_confirmed")
        else []
    )
    step_hits = [all(0 <= i < len(hits) and hits[i] for i in step["evidence_indices"]) for step in steps]
    result["multi_hop_evidence_coverage"] = sum(step_hits) / len(step_hits) if step_hits else None
    result["evidence_sufficiency"] = None  # Semantic sufficiency must be judged by a human.
    result["gold_excerpt_hits"] = hits
    return result
