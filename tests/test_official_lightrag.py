"""Contract tests use the REAL official core and deterministic FAKE model responses.

Never import these providers in the production application. Every index is under tmp_path.
"""
import hashlib
import json

import numpy as np
import pytest

from backend.config import ROOT, Settings
from backend.rag import RAGService
from backend.store import Store
from tests.test_core import pdf_bytes


class FixtureProvider:
    def __init__(self):
        self.fail = False
        self.calls = []

    def require(self):
        pass

    def usage(self, op):
        return {"mock": True, "api_calls": 0, "input_tokens": None, "output_tokens": None}

    async def llm(self, prompt, system_prompt=None, **kwargs):
        if self.fail:
            raise RuntimeError("Injected fixture failure")
        self.calls.append("llm")
        system = system_prompt or ""
        if "high_level_keywords" in prompt or kwargs.get("keyword_extraction"):
            return json.dumps({"high_level_keywords": ["sequence models"], "low_level_keywords": ["HMM", "CRF"]})
        if "Knowledge Graph Specialist" in system or "entity" in system.lower() and "extract" in system.lower():
            return ("entity<|#|>HMM<|#|>Method<|#|>HMM is a sequence model.\n"
                    "entity<|#|>CRF<|#|>Method<|#|>CRF is a sequence model.\n"
                    "relation<|#|>HMM<|#|>CRF<|#|>sequence models<|#|>HMM and CRF are discussed as sequence models.\n<|COMPLETE|>")
        return "[MOCK CONTRACT RESPONSE] HMM and CRF are sequence models."

    async def embed(self, texts, **kwargs):
        self.calls.append("embed")
        # Deliberately non-semantic, high-overlap vectors to exercise retrieval plumbing.
        # These are not used for research quality metrics.
        return np.array([[1.0 + b / 2550 for b in hashlib.sha256(t.encode()).digest()] for t in texts])


@pytest.mark.asyncio
async def test_official_index_modes_provenance_incremental_recovery_and_delete(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.embed_dim, s.embed_model, s.llm_model = 32, "fixture-only", "fixture-only"
    store, provider = Store(s.data_dir), FixtureProvider()
    path = tmp_path / "one.pdf"
    path.write_bytes(pdf_bytes("HMM and CRF are sequence models. This is a fixture, not course evidence."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    service = RAGService(s, store, provider)
    try:
        state = await service.index(doc["id"])
        assert state["status"] == "ready"
        rag = await service.get()
        from lightrag import QueryParam
        chunk_rows = store.rows("SELECT * FROM chunk_sources")
        assert chunk_rows and await rag.text_chunks.get_by_id(chunk_rows[0]["chunk_id"])
        for mode in ["naive", "local", "global", "hybrid", "mix"]:
            data = await rag.aquery_data("Compare HMM and CRF sequence models", QueryParam(mode=mode, top_k=5, chunk_top_k=5, enable_rerank=False))
            assert data["status"] == "success", data
            assert data["data"]["chunks"], (mode, data)
            if mode == "naive":
                assert not data["data"]["entities"]
            else:
                assert data["data"]["entities"]
                assert data["data"]["relationships"]
            assert service.sources(data["data"])[0]["page_start"] == 1
        initial_calls = len(provider.calls)
        await service.index(doc["id"])
        assert len(provider.calls) == initial_calls  # duplicate operation is a no-op
        second = tmp_path / "two.pdf"
        second.write_bytes(pdf_bytes("A second fixture explains HMM and CRF."))
        new_doc = store.register(second)
        store.parse_document(new_doc["id"])
        provider.fail = True
        with pytest.raises(Exception):
            await service.index(new_doc["id"])
        assert service.state(new_doc["id"])["status"] == "failed"
        provider.fail = False
        await service.index(new_doc["id"])
        assert service.state(new_doc["id"])["status"] == "ready"
        await service.close()
        service.instance = None
        # Reload actual disk-backed index and retain source identity.
        rag = await service.get()
        assert await rag.text_chunks.get_by_id(chunk_rows[0]["chunk_id"])
        await service.archive(doc["id"])
        assert path.exists()
        assert not await rag.text_chunks.get_by_id(chunk_rows[0]["chunk_id"])
        assert service.state(new_doc["id"])["status"] == "ready"
        assert await rag.chunk_entity_relation_graph.get_node("HMM")
    finally:
        await service.close()
