import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.config import Settings
from backend.rag import RAGService
from backend.store import Store


async def main(args):
    s = Settings()
    store = Store(s.data_dir)
    docs = store.rows("SELECT id,name FROM documents WHERE removed=0 AND status='parsed' ORDER BY name")
    allowed = {p["document_id"] for p in (s.kg_scope or {}).get("pages", [])}
    docs = [d for d in docs if d["id"] in allowed]
    docs = [d for d in docs if not args.document_id or d["id"] == args.document_id]
    if not args.allow_model_calls:
        print(f"计划只索引白名单 {len((s.kg_scope or {}).get('pages', []))} 页、{len(docs)} 份课件，版本 {s.index_id}。未调用模型。详细计划用 scripts/deepseek_pilot.py plan。")
        return
    service = RAGService(s, store)
    try:
        for doc in docs:
            result = await service.index(doc["id"])
            print(doc["name"], result, flush=True)
    finally:
        await service.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--document-id")
    p.add_argument("--allow-model-calls", action="store_true")
    asyncio.run(main(p.parse_args()))
