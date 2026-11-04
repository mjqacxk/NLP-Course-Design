import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.embedding import EmbeddingClient
from backend.main import create_app
from backend.semantic import SemanticService
from backend.store import Store
from tests.test_core import pdf_bytes
from tests.test_embedding import config


async def mock_vectors(texts):
    rows = []
    for text in texts:
        vector = np.zeros(1024)
        vector[0] = 1
        vector[1] = 0.2 if "attention" in text else 0.1
        rows.append(vector)
    return np.array(rows)


async def test_persistence_model_isolation_and_source_mapping(tmp_path):
    s = config(tmp_path, mock=True)
    store = Store(s.data_dir)
    path = tmp_path / "attention.pdf"
    path.write_bytes(pdf_bytes("Transformer uses attention for sequence processing."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    scope = {"id": "isolated-test", "pages": [{"document_id": doc["id"], "page": 1}]}
    client = EmbeddingClient(s, token_counter=len, mock_embed=mock_vectors)
    service = SemanticService(s, store, client, testing=True)
    manifest = await service.build(scope)
    assert manifest["dimension"] == 1024 and manifest["completed"] == 1
    second = await service.build(scope)
    assert second["reused"] and not client.events
    query = (await mock_vectors(["attention"]))[0]
    reloaded = SemanticService(s, store, client, testing=True)
    hits = reloaded.retrieve(query)
    assert hits[0]["page_start"] == 1 and "#page=1" in hits[0]["url"]
    assert "Transformer" in hits[0]["text"]
    assert -1 <= hits[0]["score"] <= 1.000001
    with TestClient(create_app(s, embedding_client=client)) as browser:
        response = browser.post("/api/semantic/search", json={"query": "attention"})
        assert response.status_code == 200
        assert response.json()["results"][0]["document_id"] == doc["id"]
        chat = browser.post("/api/chat", json={"question": "attention", "retrieval": "semantic"})
        assert "semantic_search" in chat.text and "cosine_similarity" in chat.text
        assert browser.get(f"/api/documents/{doc['id']}/pages/1/image").status_code == 200
        assert s.embed_key not in json.dumps(browser.get("/api/models/status").json())
    target = service.active()
    s.embed_revision = "different-weights-same-dimension"
    with pytest.raises(ValueError, match="语义空间"):
        service.load(target)


def test_pilot_rejects_full_course_scope(tmp_path):
    s = config(tmp_path)
    with pytest.raises(ValueError, match="5–10"):
        SemanticService(s, Store(s.data_dir)).prepare(
            {"pages": [dict(document_id="none", page=i) for i in range(891)]}
        )


async def test_live_embedding_opt_in(tmp_path, request):
    if not request.config.getoption("--run-live-embedding"):
        pytest.skip(
            "Real API test requires explicit --run-live-embedding; default suite makes no model calls"
        )
    from backend.config import Settings

    s = Settings()
    s.embed_enabled = True
    client = EmbeddingClient(s)
    vectors = await client.embed("Transformer 使用自注意力机制处理序列信息。")
    assert vectors.shape == (1, 1024) and np.isfinite(vectors).all()
    assert client.events[-1]["response_model"] == "BAAI/bge-m3"
