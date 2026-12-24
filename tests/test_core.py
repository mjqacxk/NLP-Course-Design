from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient

from backend.chunking import make_chunks
from backend.config import ROOT, Settings
from backend.main import create_app
from backend.models import ModelUnavailable, Provider
from backend.store import Store


def pdf_bytes(text="Hidden Markov Models are sequence models."):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((40, 50), text)
    result = doc.tobytes()
    doc.close()
    return result


def settings(tmp_path):
    s = Settings(root=ROOT, data_dir=tmp_path / "data")
    s.enabled = False
    s.max_calls = 0
    return s


def test_source_search_ranks_topic_coverage_above_generic_comparison(tmp_path):
    app = create_app(settings(tmp_path))
    store = app.state.store
    topic = tmp_path / "topic.pdf"
    topic.write_bytes(pdf_bytes("RNN and LSTM model comparison"))
    noise = tmp_path / "quiz.pdf"
    noise.write_bytes(pdf_bytes("Transformer quiz: differences, RNN, vs vs vs vs"))
    for path in (topic, noise):
        store.parse_document(store.register(path)["id"])
    with TestClient(app) as client:
        hits = client.get("/api/search", params={"q": "RNN 和 LSTM 有什么区别？"}).json()["results"]
        filtered = client.get("/api/search", params={"q": "RNN", "doc_id": hits[0]["document_id"]}).json()
    assert filtered["scope"]["page_count"] == filtered["scope"]["document_count"] == 1
    assert filtered["results"][0]["document_id"] == hits[0]["document_id"]
    assert [hit["name"] for hit in hits] == ["topic.pdf", "quiz.pdf"]
    assert hits[0]["matched_terms"] == ["rnn", "lstm"] and hits[0]["rank"] == 1
    assert hits[1]["topic_coverage"] == 0.5


def test_upload_parse_duplicate_search_source_and_archive(tmp_path):
    s = settings(tmp_path)
    app = create_app(s)
    with TestClient(app) as client:
        content = pdf_bytes()
        upload = client.post("/api/documents/upload", files={"file": ("lesson.pdf", content, "application/pdf")})
        assert upload.status_code == 202
        doc_id = upload.json()["id"]
        # Complete parsing deterministically in isolation; background may already have done it.
        app.state.store.parse_document(doc_id)
        pages = client.get(f"/api/documents/{doc_id}/pages").json()
        assert pages[0]["page"] == 1 and "Hidden Markov" in pages[0]["text"]
        duplicate = client.post("/api/documents/upload", files={"file": ("copy.pdf", content)})
        assert duplicate.json()["duplicate"]
        assert len(client.get("/api/documents").json()) == 1
        hits = client.get("/api/search", params={"q": "Hidden Markov"}).json()["results"]
        assert hits[0]["document_id"] == doc_id and hits[0]["page"] == 1
        assert client.get(f"/api/documents/{doc_id}/file").content == content
        assert client.get(f"/api/documents/{doc_id}/pages/1/image").headers["content-type"] == "image/png"
        assert client.get(f"/api/documents/{doc_id}/pages/2/image").status_code == 404
        assert client.post(f"/api/documents/{doc_id}/index").status_code == 409
        chat = client.post("/api/chat", json={"question": "Hidden Markov", "search_only": True})
        assert chat.status_code == 200 and 'event: evidence' in chat.text and doc_id in chat.text
        assert client.post("/api/chat", json={"question": "Hidden Markov", "search_only": False}).status_code == 409
        assert client.post("/api/chat", json={"question": "xx", "mode": "unknown"}).status_code == 400
        graph = client.get("/api/graph").json()
        assert graph["nodes"] == [] and graph["state"] == "awaiting_index"
        original = Path(app.state.store.document(doc_id)["path"])
        assert client.post(f"/api/documents/{doc_id}/archive").status_code == 200
        assert original.exists()
        assert client.get("/api/search", params={"q": "Hidden"}).json()["results"] == []
        assert client.get(f"/api/documents/{doc_id}/file").status_code == 404


@pytest.mark.parametrize("name,content,code", [("../escape.pdf", b"%PDF-1", 400),
    ("a.exe", b"hello", 400), ("bad.pdf", b"not a pdf", 400)])
def test_upload_validation(tmp_path, name, content, code):
    with TestClient(create_app(settings(tmp_path))) as client:
        assert client.post("/api/documents/upload", files={"file": (name, content)}).status_code == code


def test_upload_size_and_local_origin(tmp_path):
    s = settings(tmp_path)
    s.max_upload = 100
    with TestClient(create_app(s)) as client:
        assert client.post("/api/documents/upload", files={"file": ("huge.pdf", pdf_bytes())}).status_code == 413
        assert client.post("/api/chat", headers={"Origin": "https://unrelated.example"}, json={"question": "test"}).status_code == 403


def test_changed_source_version_and_persistence(tmp_path):
    s = settings(tmp_path)
    store = Store(s.data_dir)
    path = tmp_path / "source.pdf"
    path.write_bytes(pdf_bytes("Transformer uses attention."))
    doc = store.register(path)
    store.parse_document(doc["id"])
    assert Store(s.data_dir).search("attention")
    path.write_bytes(pdf_bytes("A changed source document."))
    new = store.register(path)
    assert new["id"] != doc["id"]
    assert store.document(doc["id"])["status"] == "source_changed"
    assert not store.search("attention")
    with TestClient(create_app(s)) as client:
        assert client.get(f"/api/documents/{doc['id']}/file").status_code == 409


def test_chunking_and_model_version_isolation(tmp_path):
    s = settings(tmp_path)
    pages = [{"page": 1, "title": "HMM", "text": "隐马尔可夫模型 " * 100},
             {"page": 2, "title": "CRF", "text": "条件随机场 " * 100}]
    s.chunk_tokens = 120
    s.overlap = 20
    chunks = make_chunks("doc1", pages, s)
    assert all(c["page_start"] == c["page_end"] for c in chunks)
    assert all("[SOURCE document=doc1" in c["text"] for c in chunks)
    id1 = s.index_id
    s.strategy = "fixed"
    assert s.index_id != id1
    assert any(c["page_end"] > c["page_start"] for c in make_chunks("doc1", pages, s))
    id2 = s.index_id
    s.embed_dim += 1
    assert s.index_id != id2


async def test_disabled_provider_never_calls_http(tmp_path):
    p = Provider(settings(tmp_path))
    with pytest.raises(ModelUnavailable):
        await p.llm("Do not call a model")
    with pytest.raises(ModelUnavailable):
        await p.embed(["Do not call a model"])
    assert p.attempts == 0 and p.events == []


def test_job_recovery_preserves_live_process(tmp_path):
    import os
    store = Store(settings(tmp_path).data_dir)
    path = tmp_path / "job.pdf"
    path.write_bytes(pdf_bytes())
    doc = store.register(path)
    store.execute("UPDATE documents SET status='parsing',owner_pid=? WHERE id=?", (os.getpid(), doc["id"]))
    Store(store.data_dir).recover_interrupted()
    assert store.document(doc["id"])["status"] == "parsing"
    store.execute("UPDATE documents SET owner_pid=99999999 WHERE id=?", (doc["id"],))
    store.recover_interrupted()
    assert store.document(doc["id"])["status"] == "interrupted"

