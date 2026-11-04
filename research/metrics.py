"""Deterministic metrics only; semantic accuracy/faithfulness need reviewed judgments."""

import math
import re
import unicodedata
from collections import Counter


def normalized(text):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", text).lower()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def answer_metrics(prediction, reference):
    if not reference:
        return {"exact_match": None, "token_f1": None}

    def tokens(text):
        return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", unicodedata.normalize("NFKC", text).lower())

    pred, gold = tokens(prediction), tokens(reference)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    f1 = 2 * overlap / (len(pred) + len(gold)) if pred or gold else 1.0
    return {"exact_match": float(normalized(prediction) == normalized(reference)), "token_f1": f1}


def retrieval_metrics(retrieved, relevant, k=8):
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError("K must be a positive integer")
    if not relevant:
        return {"recall_at_k": None, "precision_at_k": None, "mrr_at_k": None, "ndcg_at_k": None}
    ranked = list(dict.fromkeys(retrieved))[:k]
    relevant = set(relevant)
    rel = [int(item in relevant) for item in ranked]
    hits = sum(rel)
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return {
        "recall_at_k": hits / len(relevant),
        "precision_at_k": hits / k,
        "mrr_at_k": next((1 / (i + 1) for i, value in enumerate(rel) if value), 0.0),
        "ndcg_at_k": dcg / ideal if ideal else None,
    }
