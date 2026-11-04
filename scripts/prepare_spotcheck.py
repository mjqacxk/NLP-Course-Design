import json
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import ROOT, Settings
from backend.store import Store

store = Store(Settings().data_dir)
checks = []
for chapter, keyword in [(1, "位移性"), (5, "Viterbi"), (8, "CBOW")]:
    doc = next(d for d in store.rows("SELECT * FROM documents WHERE removed=0") if d["name"].startswith(f"lec{chapter} "))
    hits = store.search(keyword, 1, doc["id"])
    if not hits:
        raise RuntimeError(f"No parsed passage for {keyword}")
    hit = hits[0]
    image = ROOT / f"data/previews/spotcheck-lec{chapter}-page{hit['page']}.png"
    image.parent.mkdir(exist_ok=True)
    with pymupdf.open(doc["path"]) as pdf:
        pdf[hit["page"]-1].get_pixmap().save(image)
    checks.append({"document_id": doc["id"], "name": doc["name"], "page": hit["page"],
                   "query": keyword, "ocr_text": hit["text"], "image": str(image),
                   "verification": "pending_agent_visual_review", "human_gold_label": False})
    print(json.dumps(checks[-1], ensure_ascii=False), flush=True)
(ROOT / "research/parsing_spotcheck.json").write_text(json.dumps({"checks": checks,
    "scope": "Agent visual spot-check, not human gold-standard annotation"}, ensure_ascii=False, indent=2), "utf-8")
