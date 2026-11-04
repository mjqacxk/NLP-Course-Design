import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.store import Store


def main():
    store = Store(Settings().data_dir)
    store.execute("""UPDATE documents SET status='needs_ocr' WHERE status='parsed'
      AND id NOT IN (SELECT document_id FROM pages WHERE length(text)>0)""")
    cases = [("lec1 ", "自然语言"), ("lec2 ", "自然语言处理"), ("lec3 ", "自然语言"),
             ("lec4 ", "分词"), ("lec5 ", "HMM"), ("lec6 ", "CRF"),
             ("lec7 ", "语言模型"), ("lec8 ", "word2vec"), ("lec9 ", "LSTM"),
             ("lec10 ", "Transformer"), ("lec11 ", "训练"), ("lec12 ", "模型")]
    docs = store.rows("SELECT * FROM documents WHERE removed=0")
    results = []
    for prefix, query in cases:
        doc = next(d for d in docs if d["name"].startswith(prefix))
        start = time.perf_counter()
        hits = store.search(query, 3, doc["id"])
        results.append({"document": doc["name"], "query": query, "method": "sqlite_fts5_lexical",
                        "matched": bool(hits), "elapsed_s": time.perf_counter()-start,
                        "evidence": [{"document_id": h["document_id"], "page": h["page"], "title": h["title"],
                                      "quote": h["text"], "url": h["url"]} for h in hits],
                        "interpretation": "Operational search smoke check only; not a relevance gold label or LightRAG quality score."})
    output = ROOT / "research/offline_smoke.json"
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), "utf-8")
    print(f"Original-text lexical search returned passages in {sum(r['matched'] for r in results)}/{len(results)} course-file checks. No model used.")


if __name__ == "__main__":
    main()
