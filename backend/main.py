import asyncio
import json
import logging
import mimetypes
from contextlib import asynccontextmanager
from pathlib import Path
import uuid
from urllib.parse import urlparse

import pymupdf
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .config import Settings
from .models import ModelUnavailable
from .embedding import EmbeddingClient, EmbeddingError
from .llm import LLMError
from .parsing import digest
from .rag import MODES, RAGService
from .semantic import SemanticService
from .store import Store, now
from .quality import quality_router, ReviewDB, graph_snapshot
from .stage5 import stage5_router
from .review6 import review6_router
from .answer_review import answer_review_router
from .research_evidence import evidence_router

logger = logging.getLogger("nlp_course")
logging.getLogger("nano-vectordb").setLevel(logging.WARNING)
# Windows registry can register .js as text/plain; ES modules require a JS MIME.
mimetypes.init()
mimetypes.add_type("application/javascript", ".js")
mimetypes.add_type("text/css", ".css")


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    mode: str = "mix"
    conversation_id: str | None = None
    search_only: bool = False
    retrieval: str | None = None


class SemanticQuestion(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(5, ge=1, le=20)


def create_app(settings=None, embedding_client=None):
    settings = settings or Settings()
    store = Store(settings.data_dir)
    rag = RAGService(settings, store)
    semantic = SemanticService(settings, store, client=embedding_client or EmbeddingClient(settings))
    tasks = set()
    expanded_settings = None

    @asynccontextmanager
    async def lifespan(app):
        store.recover_interrupted()
        if settings.embedding_missing:
            logger.warning("Embedding 配置未就绪：%s", "、".join(settings.embedding_missing))
        yield
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await rag.close()

    app = FastAPI(title="NLP Course · LightRAG", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.state.store, app.state.rag, app.state.semantic = store, rag, semantic
    app.include_router(quality_router(settings, store))
    app.include_router(stage5_router(settings, store))
    app.include_router(review6_router(settings, store))
    app.include_router(answer_review_router(settings))
    app.include_router(evidence_router(settings, store))
    if ((settings.root/'research/stage4/expansion_plan.json').exists()
            and (settings.root/'config/kg_expansion.json').exists()):
        # Review the isolated expansion without changing the existing paid-query profile.
        from .expansion import expansion_settings
        expanded_settings = expansion_settings(settings)
        app.include_router(quality_router(expanded_settings, store), prefix='/api/expanded')

    @app.middleware("http")
    async def local_origin(request: Request, call_next):
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            origin = request.headers.get("origin")
            parsed_origin = urlparse(origin) if origin else None
            same_origin = origin == f"{request.url.scheme}://{request.url.netloc}"
            dev_origin = origin in {"http://127.0.0.1:5173", "http://localhost:5173"}
            if parsed_origin and not (same_origin or dev_origin):
                return Response("Origin not allowed", status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        if request.url.path.startswith('/api/') or request.url.path in ('/','/index.html'):
            response.headers['Cache-Control']='no-store'
        return response

    @app.exception_handler(ModelUnavailable)
    async def unavailable(request, exc):
        return Response(json.dumps({"detail": str(exc)}, ensure_ascii=False), status_code=409, media_type="application/json")

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return Response('{"detail":"文档不存在"}', status_code=404, media_type="application/json")

    @app.exception_handler(EmbeddingError)
    @app.exception_handler(LLMError)
    async def embedding_failure(request, exc):
        return Response(json.dumps({"detail": str(exc)}, ensure_ascii=False), status_code=502, media_type="application/json")

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return Response(json.dumps({"detail": str(exc)}, ensure_ascii=False), status_code=400, media_type="application/json")

    def launch(coroutine):
        task = asyncio.create_task(coroutine)
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    async def parse_job(doc_id):
        try:
            await asyncio.to_thread(store.parse_document, doc_id)
        except Exception:
            logger.exception("Document parsing failed: %s", doc_id)

    async def index_job(doc_id):
        try:
            await rag.index(doc_id)
        except Exception:
            logger.exception("Document indexing failed: %s", doc_id)

    @app.get("/api/health")
    def health():
        return {"status": "ok", "model_ready": rag.s.ready and settings.llm_authorization.exists(), "model_calls_enabled": settings.enabled,
                "missing_configuration": settings.llm_missing + rag.s.embedding_missing, "index_id": settings.index_id,
                "modes": MODES, "lightrag_version": "1.5.7"}

    @app.get("/api/stats")
    def stats():
        docs = store.rows("SELECT COUNT(*) n,SUM(page_count) pages FROM documents WHERE removed=0")[0]
        indexed = store.rows("SELECT COUNT(*) n FROM index_documents WHERE index_id=? AND status='ready'", (settings.index_id,))[0]["n"]
        vector_state = semantic.status()
        return {"documents": docs["n"], "pages": docs["pages"] or 0, "indexed": indexed,
                "model_ready": rag.s.ready and settings.llm_authorization.exists(), "active_index": settings.index_id,
                "semantic": vector_state}

    @app.get("/api/models/status")
    def model_status():
        available, reason = rag.query_availability()
        return {**semantic.status(), "llm": rag.provider.llm_client.status(),
                "knowledge_graph": rag.index_status(), "graph_query_available": available,
                "graph_query_reason": reason}

    @app.post("/api/semantic/search")
    async def semantic_search(body: SemanticQuestion):
        return {"method": "bge_m3_dense_cosine", "results": await semantic.search(body.query, body.limit)}

    @app.get("/api/documents")
    def documents():
        docs = store.rows("SELECT * FROM documents WHERE removed=0 ORDER BY name")
        indexed_pages = {}
        try:
            _, manifest = semantic.load(semantic.active())
            for p in manifest["spec"]["scope_pages"]:
                indexed_pages.setdefault(p["document_id"], []).append(p["page"])
        except (ModelUnavailable, ValueError):
            pass
        for doc in docs:
            doc.pop("path")
            doc["index"] = rag.state(doc["id"])
            doc["aliases"] = json.loads(doc["aliases"])
            doc["semantic_pages"] = indexed_pages.get(doc["id"], [])
            doc["kg_pages"] = [p["page"] for p in (settings.kg_scope or {}).get("pages", []) if p["document_id"] == doc["id"]]
        return docs

    @app.post("/api/documents/upload", status_code=202)
    async def upload(file: UploadFile = File(...)):
        name = (file.filename or "").replace("\\", "/")
        if name != Path(name).name or Path(name).suffix.lower() not in {".pdf", ".pptx"}:
            raise HTTPException(400, "请选择 PDF 或 PPTX 文件，文件名不能包含路径")
        uploads = settings.data_dir / "uploads"
        uploads.mkdir(exist_ok=True)
        target = uploads / (uuid.uuid4().hex + Path(name).suffix.lower())
        size, head = 0, b""
        try:
            with target.open("xb") as output:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > settings.max_upload:
                        raise HTTPException(413, "文件超过上传大小上限")
                    if not head:
                        head = chunk[:8]
                    output.write(chunk)
            if (target.suffix == ".pdf" and not head.startswith(b"%PDF-")) or (target.suffix == ".pptx" and not head.startswith(b"PK")):
                raise HTTPException(400, "文件内容与扩展名不一致")
            doc = store.register(target)
            if doc.get("duplicate"):
                # Keep duplicate metadata, but don't create another knowledge source.
                target.unlink()
                store.execute("UPDATE documents SET aliases=? WHERE id=?", (json.dumps(json.loads(doc["aliases"]) + [name]), doc["id"]))
                return {"id": doc["id"], "duplicate": True, "status": doc["status"]}
            store.execute("UPDATE documents SET name=? WHERE id=?", (name, doc["id"]))
            launch(parse_job(doc["id"]))
            return {"id": doc["id"], "duplicate": False, "status": "uploaded"}
        except Exception:
            if target.exists():
                target.unlink()
            raise

    @app.post("/api/documents/{doc_id}/parse", status_code=202)
    async def reparse(doc_id: str):
        doc = store.document(doc_id)
        if doc["status"] == "parsing":
            raise HTTPException(409, "正在解析")
        if digest(Path(doc["path"])) != doc["sha256"]:
            raise HTTPException(409, "源文件内容已更改，请作为新版本上传；原索引不会覆盖")
        launch(parse_job(doc_id))
        return {"status": "queued"}

    @app.post("/api/documents/{doc_id}/index", status_code=202)
    async def index(doc_id: str):
        store.document(doc_id)
        rag.authorize("build")
        rag.prepared_chunks(doc_id)
        rag.provider.require()
        if rag.state(doc_id)["status"] == "indexing":
            raise HTTPException(409, "正在索引")
        launch(index_job(doc_id))
        return {"status": "queued", "index_id": settings.index_id}

    @app.post("/api/documents/{doc_id}/archive")
    async def archive(doc_id: str):
        store.document(doc_id)
        await rag.archive(doc_id)
        return {"status": "archived", "original_preserved": True}

    @app.get("/api/documents/{doc_id}/pages")
    def pages(doc_id: str):
        store.document(doc_id)
        return store.pages(doc_id)

    def source(doc_id):
        doc = store.document(doc_id)
        path = Path(doc["path"])
        if not path.exists() or digest(path) != doc["sha256"]:
            raise HTTPException(409, "原始文件已变更，请重新导入以更新来源版本")
        return doc, path

    @app.get("/api/documents/{doc_id}/file")
    def document_file(doc_id: str):
        doc, path = source(doc_id)
        return FileResponse(path, filename=doc["name"], content_disposition_type="inline")

    @app.get("/api/documents/{doc_id}/pages/{page}/image")
    def page_image(doc_id: str, page: int):
        doc, path = source(doc_id)
        if doc["format"] != ".pdf":
            raise HTTPException(415, "PPTX 请下载查看原始幻灯片")
        if not 1 <= page <= doc["page_count"]:
            raise HTTPException(404, "页码不存在")
        with pymupdf.open(path) as pdf:
            pix = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
        return Response(pix.tobytes("png"), media_type="image/png")

    @app.get("/api/search")
    def search(q: str = Query(min_length=1, max_length=2000), limit: int = Query(8, ge=1, le=30), doc_id: str | None = None):
        return {"method": "sqlite_fts5_lexical", "results": store.search(q, limit, doc_id)}

    @app.get("/api/conversations")
    def conversations():
        return store.rows("SELECT * FROM conversations ORDER BY created_at DESC LIMIT 100")

    @app.get("/api/conversations/{conversation_id}")
    def messages(conversation_id: str):
        result = store.rows("SELECT * FROM messages WHERE conversation_id=? ORDER BY id", (conversation_id,))
        for row in result:
            row["metadata"] = json.loads(row["metadata"])
        return result

    @app.post("/api/chat")
    async def chat(body: Question):
        if body.mode not in MODES:
            raise HTTPException(400, "无效检索模式")
        retrieval = body.retrieval or ("source" if body.search_only else "lightrag")
        if retrieval not in {"source", "semantic", "lightrag"}:
            raise HTTPException(400, "无效检索类型")
        if retrieval == "lightrag":
            rag.authorize("query")
            rag.provider.require()
        if retrieval == "semantic":
            semantic.client.require()
            semantic.active()
        conversation_id = body.conversation_id or uuid.uuid4().hex
        history = store.rows("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 12", (conversation_id,))
        history.reverse()
        with store.connect() as db:
            db.execute("INSERT OR IGNORE INTO conversations VALUES (?,?,?)", (conversation_id, body.question[:50], now()))
            db.execute("INSERT INTO messages (conversation_id,role,content,metadata,created_at) VALUES (?,'user',?,'{}',?)",
                       (conversation_id, body.question, now()))

        async def events():
            def event(kind, data):
                return "event: " + kind + "\ndata: " + json.dumps(data, ensure_ascii=False) + "\n\n"
            yield event("start", {"conversation_id": conversation_id})
            try:
                if retrieval == "source":
                    hits = store.search(body.question)
                    answer = "找到以下课件原文，可点击来源逐页核对。" if hits else "未找到匹配的课件原文，请尝试英文术语或更短的关键词。"
                    citations = [{**r, "page_start": r["page"], "page_end": r["page"]} for r in hits]
                    metadata = {"method": "sqlite_fts5_lexical", "citations": citations, "mode": "source_search"}
                    yield event("evidence", metadata)
                    yield event("token", {"text": answer})
                elif retrieval == "semantic":
                    citations = await semantic.search(body.question)
                    answer = "找到以下语义相关的课件片段。分数为余弦相似度，可打开原页核对内容。"
                    metadata = {"method": "bge_m3_dense_cosine", "citations": citations, "mode": "semantic_search"}
                    yield event("evidence", metadata)
                    yield event("token", {"text": answer})
                else:
                    result = await rag.query(body.question, body.mode, history, stream=True)
                    metadata = {"citations": result["citations"], "mode": body.mode, "index_id": settings.index_id}
                    yield event("evidence", metadata)
                    answer = result["answer"]
                    if result["iterator"]:
                        async for token in result["iterator"]:
                            answer += token
                            yield event("token", {"text": token})
                    else:
                        yield event("token", {"text": answer})
                    metadata["usage"] = rag.provider.usage(result["operation_id"])
                store.execute("INSERT INTO messages (conversation_id,role,content,metadata,created_at) VALUES (?,'assistant',?,?,?)",
                              (conversation_id, answer, json.dumps(metadata, ensure_ascii=False), now()))
                yield event("done", metadata)
            except Exception as exc:
                logger.exception("Chat failed")
                yield event("error", {"message": str(exc) if isinstance(exc, (ModelUnavailable, EmbeddingError, LLMError, ValueError)) else "查询失败，请检查配置并重试。"})
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/graph")
    async def graph(label: str = Query("*", max_length=200), limit: int = Query(100, ge=1, le=300)):
        result=await rag.graph(label, limit)
        original=graph_snapshot(settings,store)
        references={tuple(sorted((i['source'],i['target']))):i['sources'] for i in original['items'] if i['kind']=='relation'}
        for edge in result.get('edges',[]):
            edge['sources']=references.get(tuple(sorted((edge['source'],edge['target']))),[])
        return result

    @app.get('/api/expanded/graph')
    def expanded_graph(label: str = Query('*', max_length=200), limit: int = Query(100, ge=1, le=300)):
        if expanded_settings is None:
            raise HTTPException(404, '扩展计划未准备')
        snap=graph_snapshot(expanded_settings, store)
        entities={i['name']:i for i in snap['items'] if i['kind']=='entity'}
        relations=[i for i in snap['items'] if i['kind']=='relation']
        neighbors={name:set() for name in entities}
        for edge in relations:
            neighbors[edge['source']].add(edge['target'])
            neighbors[edge['target']].add(edge['source'])
        chosen=set(entities) if label=='*' else {name for name in entities if label.casefold() in name.casefold()}
        if label!='*':
            for _ in range(2):
                chosen.update({neighbor for name in list(chosen) for neighbor in neighbors[name]})
        names=sorted(chosen,key=lambda name:(-len(neighbors[name]),name))[:limit]
        keep=set(names)
        return {'index_id':expanded_settings.index_id,'state':'readonly_real_graph',
                'nodes':[{'id':name,'labels':[name],'properties':entities[name]['properties'],'sources':entities[name]['sources']} for name in names],
                'edges':[{'source':edge['source'],'target':edge['target'],'properties':edge['properties'],'sources':edge['sources']} for edge in relations
                         if edge['source'] in keep and edge['target'] in keep],
                'total_nodes':len(entities),'total_edges':len(relations),
                'message':'' if entities else '扩展图谱尚未写入；不会为可视化调用模型'}

    @app.get("/api/research")
    def research():
        report = settings.root / "research/status.json"
        result = json.loads(report.read_text("utf-8")) if report.exists() else {"gates": [], "runs": []}
        result["model_ready"] = settings.ready
        runs = []
        for summary_path in sorted((settings.root / "research/runs").glob("*/summary.json")):
            manifest_path = summary_path.parent / "manifest.json"
            if manifest_path.exists():
                manifest = json.loads(manifest_path.read_text("utf-8"))
                if manifest.get("run_type") == "real_model":
                    summary = json.loads(summary_path.read_text("utf-8"))
                    if summary:
                        runs.append({"id": summary_path.parent.name, "summary": summary})
        result["runs"] = runs
        reviewed_path = settings.root / "research/datasets/reviewed.jsonl"
        if reviewed_path.exists():
            result["reviewed_count"] = sum(json.loads(line).get("review_status") == "approved"
                                           for line in reviewed_path.read_text("utf-8").splitlines() if line.strip())
        approved_rows = {}
        if reviewed_path.exists():
            approved_rows = {r['id']:r for line in reviewed_path.read_text('utf-8').splitlines()
                             if line.strip() for r in [json.loads(line)]}
        approved_rows.update(ReviewDB(settings.data_dir/'review.sqlite').qa_state())
        result['reviewed_count'] = sum(r.get('review_status')=='approved' for r in approved_rows.values())
        return result

    @app.get('/api/review')
    def review_workspace():
        return RedirectResponse('/#quality')

    @app.get("/api/review/legacy")
    def review():
        path = settings.root / "research/datasets/review.html"
        if not path.exists():
            raise HTTPException(404, "评测候选集尚未生成")
        return FileResponse(path, media_type="text/html")

    dist = settings.root / "frontend/dist"
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str):
            if path.startswith("api/"):
                raise HTTPException(404)
            return FileResponse(dist / "index.html")
    return app


app = create_app()
