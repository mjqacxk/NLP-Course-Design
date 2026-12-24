import asyncio
import json
import logging
import mimetypes
import time
from contextlib import asynccontextmanager
from pathlib import Path
import uuid
from urllib.parse import urlparse
from typing import Literal
from types import SimpleNamespace

import httpx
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
from .store import SOURCE_SEARCH_METHOD, Store, now
from .runtime_status import runtime_status
from .quality import quality_router, ReviewDB, graph_snapshot
from .research_workspace import research_router
from .stage5 import stage5_router
from .review6 import review6_router
from .answer_review import answer_review_router
from .research_evidence import evidence_router
from .course_demo import folder as course_folder
from .course_numeric import public_numeric_research
from .runtime_numeric import RuntimeNumericLab
from .course_text_index import ALIAS as COURSE_TEXT_MODEL, CourseTextService
from .chapter_graph import chapter_preview, chapter_status
from .checked_release import ReleasedCheckedAnswerService
from .course_parts import CoursePartsAnswerService
from .course_graph import CourseGraphService, course_graph_router
from .course_rule_lab import rules_router
from .followup_status import followup_router
from .reviewed_course import ReviewedCourseDemo
from .source_focus import focus_regions, text_hash
from .learning import learning_router
from .chat_runs import ChatRuns
from .source_state import answer_metadata
from .extra_chapters import chapters_router
from .page_notes import page_notes_router
from .round_status import rounds_router
from .bc_status import bc_router
from .release_review import release_router, reviewed_graph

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
    document_ids: list[str] = Field(default_factory=list, max_length=100)
    course_method: str = 'fusion'
    answer_policy: Literal['standard', 'evidence_checked'] = 'standard'
    request_id: str | None = Field(default=None, pattern='^[a-f0-9]{32}$')


class SemanticQuestion(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    limit: int = Field(5, ge=1, le=20)


class DemoQuestion(BaseModel):
    question: str = Field(min_length=2, max_length=4000)
    mode: str = 'hybrid'
    method: str = 'fusion'


class NumericQuestion(BaseModel):
    question: str = Field(min_length=2, max_length=1200)
    mode: str = 'mix'
    calibrate: bool = True


async def query_progress(call, tasks):
    progress = asyncio.Queue()
    began = time.perf_counter()

    async def phase(stage, message):
        await progress.put({'stage': stage, 'message': message, 'elapsed_s': time.perf_counter() - began})

    task = asyncio.create_task(call(phase))
    tasks.add(task)

    def finished(done):
        tasks.discard(done)
        progress.put_nowait(None)
        if not done.cancelled():
            done.exception()

    task.add_done_callback(finished)
    while True:
        update = await progress.get()
        if update is None:
            break
        yield 'status', update
    yield 'result', await task


def create_app(settings=None, embedding_client=None):
    settings = settings or Settings()
    store = Store(settings.data_dir)
    rag = RAGService(settings, store)
    semantic = SemanticService(settings, store, client=embedding_client or EmbeddingClient(settings))
    course = ReviewedCourseDemo(settings.root, enabled=getattr(settings, 'course_demo_enabled', False), store=store)
    course_text = CourseTextService(settings.root, store, enabled=course.enabled, lock=course.lock)
    full_answers = CoursePartsAnswerService(settings.root, course_text, explain=True)
    full_graph = CourseGraphService(settings.root, store)
    checked_answers = ReleasedCheckedAnswerService(course)
    numeric = RuntimeNumericLab(settings.root, enabled=course.enabled, lock=course.lock, store=store)
    tasks = set()
    full_runs = ChatRuns(store, full_answers, tasks)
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
        await course.close()
        await numeric.close()

    app = FastAPI(title="NLP Course · LightRAG", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
    app.state.store, app.state.rag, app.state.semantic = store, rag, semantic
    app.include_router(quality_router(settings, store))
    app.include_router(stage5_router(settings, store))
    app.include_router(review6_router(settings, store))
    app.include_router(answer_review_router(settings))
    app.include_router(evidence_router(settings, store))
    app.include_router(learning_router(store))
    app.include_router(chapters_router(settings.root, store))
    app.include_router(course_graph_router(settings.root, store, full_graph))
    app.include_router(page_notes_router(settings.root, store))
    app.include_router(rounds_router(settings.root))
    app.include_router(bc_router(settings.root))
    app.include_router(rules_router(settings.root, store))
    app.include_router(followup_router(settings.root))
    app.include_router(release_router(settings.root))

    @app.get('/api/chat-runs/{ident}')
    def chat_run(ident: str):
        return full_runs.get(ident)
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
        if (not response.headers.get('Cache-Control', '').startswith('private,')
                and (request.url.path.startswith('/api/') or request.url.path in ('/','/index.html'))):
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
        runtime = model_status()
        return {"status": "ok", "model_ready": runtime["graph_query_available"], "model_calls_enabled": runtime["llm"]["calls_enabled"],
                "missing_configuration": [] if course.enabled else settings.llm_missing + rag.s.embedding_missing,
                "index_id": runtime.get('course_demo', {}).get('index_id', settings.index_id),
                "modes": MODES, "lightrag_version": "1.5.7", "services": runtime["services"]}

    @app.get("/api/stats")
    def stats():
        docs = store.rows("SELECT COUNT(*) n,SUM(page_count) pages FROM documents WHERE removed=0")[0]
        indexed = store.rows("SELECT COUNT(*) n FROM index_documents WHERE index_id=? AND status='ready'", (settings.index_id,))[0]["n"]
        vector_state = semantic.status()
        active = rag.s.index_id
        runtime = model_status()
        if course.enabled:
            vector_state = runtime['services']['semantic']
            active = runtime['index'].get('id', active)
            try:
                target = course_folder(settings.root)
                sources = json.loads((target / 'sources.json').read_text('utf-8')) if (target / 'ready.json').exists() else []
                indexed = len({row['document_id'] for row in sources})
            except ValueError:
                indexed = 0
        return {"documents": docs["n"], "pages": docs["pages"] or 0, "indexed": indexed,
                "model_ready": runtime["graph_query_available"], "active_index": active,
                "semantic": vector_state}

    @app.get("/api/models/status")
    def model_status():
        state = runtime_status(store, rag, semantic)
        local = course.status()
        state['course_demo'] = local
        state['services']['course_graph'] = full_graph.status()
        if local['enabled']:
            ready = local['ready']
            index = {'state': 'ready' if ready else 'not_ready', 'pages': 40, 'chunks': 40, 'id': local.get('index_id')}
            state.update(graph_query_available=ready, graph_query_reason=local.get('reason', ''),
                         semantic_search_available=ready, semantic_search_reason=local.get('reason', ''),
                         index=index, knowledge_graph={'state': 'ready' if ready else 'not_ready'},
                         llm={**state['llm'], 'configured': True, 'connected': ready, 'calls_enabled': ready},
                         embedding={**state['embedding'], 'provider': '本地 BGE-M3', 'model': local['embedding_model'],
                                    'configured': True, 'connected': ready, 'calls_enabled': ready})
            state['llm'].update(provider='本地 Qwen', model=local['model'], connection_check='local_health_cache')
            state['embedding']['checked_at'] = None
            state['connection_probe'] = 'local_health_cache'
            used = local.get('requests_used', 0)
            state['budget'] = {'limit': local.get('request_cap', 600), 'used': used, 'remaining': max(0, local.get('request_cap', 600) - used)}
            state['services']['graph'] = {'available': ready, 'reason': local.get('reason', ''), 'index': index}
            state['services']['semantic'] = {'available': ready, 'reason': local.get('reason', ''), 'index': index}
            published = course_text.status()
            if published is not None:
                state['services']['semantic'] = published
                state['semantic_search_available'] = published['available']
                state['semantic_search_reason'] = published['reason']
                state['embedding']['connected'] = published['available']
                state['embedding']['calls_enabled'] = published['available']
            chapter = chapter_status(settings.root, store)
            if chapter is not None:
                state['chapter_graph'] = chapter
            state['services']['course_answer'] = full_answers.status()
        return state

    @app.get('/api/course-demo/status')
    def course_demo_status():
        report = settings.root / 'research/course_design/comparison_results.json'
        quality = {}
        for name, filename, key in (('v1','results.json','summaries'),('v2','v2_results.json','summary'),
                                    ('ranking','ranking_results.json','splits')):
            path = settings.root / 'research/answer_quality' / filename
            if path.exists():
                value = json.loads(path.read_text('utf-8'))
                quality[name] = {'id':value['id'],'summary':value[key]}
        return {**course.status(), 'comparison': json.loads(report.read_text('utf-8')) if report.exists() else None,
                'answer_quality':quality}

    @app.post('/api/course-demo/query')
    async def course_demo_query(body: DemoQuestion):
        if not course.enabled:
            raise HTTPException(409, '本地课程演示尚未启用')
        try:
            return await course.query(body.question, mode=body.mode, method=body.method)
        except (ValueError, RuntimeError) as error:
            raise HTTPException(503, str(error)) from error

    @app.get('/api/course-numeric/status')
    def course_numeric_status():
        return {**numeric.status(), 'models_ready': course.status().get('ready', False),
                'public_research': public_numeric_research(settings.root)}

    @app.get('/api/course-numeric/report')
    def course_numeric_report():
        path = settings.root / 'docs/GROUNDED_DIFFERENCE_STUDY.md'
        if not path.is_file():
            raise HTTPException(404, '数值研究报告尚未生成')
        return FileResponse(path, media_type='text/markdown; charset=utf-8')

    @app.post('/api/course-numeric/query')
    async def course_numeric_query(body: NumericQuestion):
        if not numeric.enabled:
            raise HTTPException(409, '请使用本地课程演示配置开启数值试点')
        try:
            return await numeric.query(body.question, mode=body.mode, calibrate=body.calibrate)
        except RuntimeError as error:
            raise HTTPException(503, '本地数值试点已停止：' + str(error)) from error
        except httpx.HTTPError as error:
            raise HTTPException(503, '本地模型连接失败，请检查 8777 与 8779 服务后重试') from error

    @app.post("/api/semantic/search")
    async def semantic_search(body: SemanticQuestion):
        if course_text.configured:
            try:
                scope, hits = await course_text.search(body.query, body.limit)
            except (ValueError, RuntimeError) as error:
                raise HTTPException(503, str(error)) from error
            return {'method': 'local_bge_m3_dense_cosine', 'results': hits, 'scope': scope}
        if course.enabled:
            result = await course.query(body.query, method='bge', search_only=True)
            return {'method': 'local_bge_m3_dense_cosine', 'results': result['citations'][:body.limit],
                    'scope': {**result['scope'], 'kind': 'semantic_index'}}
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
        local_pages = None
        if course.enabled:
            try:
                sources = json.loads((course_folder(settings.root) / 'sources.json').read_text('utf-8'))
                local_pages = {}
                for source in sources:
                    local_pages.setdefault(source['document_id'], []).append(source['page_start'])
                indexed_pages = local_pages
            except ValueError:
                local_pages = {}
            if course_text.configured:
                indexed_pages = course_text.pages_by_document()
        for doc in docs:
            doc.pop("path")
            doc["index"] = rag.state(doc["id"])
            doc["aliases"] = json.loads(doc["aliases"])
            doc["semantic_pages"] = indexed_pages.get(doc["id"], [])
            doc["kg_pages"] = [p["page"] for p in (settings.kg_scope or {}).get("pages", []) if p["document_id"] == doc["id"]]
            if local_pages is not None:
                pages = local_pages.get(doc['id'], [])
                doc['kg_pages'] = pages
                doc['index'] = {'status': 'ready' if pages else 'not_indexed', 'completed': len(pages), 'total': len(pages)}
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
                if not doc.get('source_recovered'):
                    target.unlink()
                store.execute("UPDATE documents SET aliases=? WHERE id=?", (json.dumps(json.loads(doc["aliases"]) + [name]), doc["id"]))
                if doc.get('source_recovered') and doc['status'] != 'parsed':
                    launch(parse_job(doc['id']))
                return {"id": doc["id"], "duplicate": True, "status": doc["status"],
                        'source_recovered': doc.get('source_recovered', False)}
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

    @app.get('/api/documents/{doc_id}/page-directory')
    def page_directory(doc_id: str):
        store.document(doc_id)
        return [{'page': row['page'], 'title': row['title'],
                 'printed': json.loads(row['metadata']).get('printed_slide_number')}
                for row in store.rows('SELECT page,title,metadata FROM pages WHERE document_id=? ORDER BY page', (doc_id,))]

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
    def page_image(doc_id: str, page: int, request: Request):
        doc, path = source(doc_id)
        if doc["format"] != ".pdf":
            raise HTTPException(415, "PPTX 请下载查看原始幻灯片")
        if not 1 <= page <= doc["page_count"]:
            raise HTTPException(404, "页码不存在")
        cache = settings.data_dir / 'page_previews' / doc['sha256']
        cache.mkdir(parents=True, exist_ok=True)
        rendered = cache / f'{page}-1.4-{pymupdf.VersionBind}.png'
        if not rendered.exists():
            with pymupdf.open(path) as pdf:
                pix = pdf[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.4, 1.4), alpha=False)
            temporary = rendered.with_suffix('.' + uuid.uuid4().hex + '.tmp')
            temporary.write_bytes(pix.tobytes('png'))
            temporary.replace(rendered)
        etag = '"' + doc['sha256'] + f'-{page}-1.4-{pymupdf.VersionBind}' + '"'
        headers = {'ETag': etag, 'Cache-Control': 'private, max-age=0, must-revalidate'}
        if request.headers.get('if-none-match') == etag:
            return Response(status_code=304, headers=headers)
        return FileResponse(rendered, media_type='image/png', headers=headers)

    @app.get('/api/documents/{doc_id}/pages/{page}/focus')
    def page_focus(doc_id: str, page: int, quote: str = Query(min_length=4, max_length=500),
                   ocr_sha256: str | None = Query(default=None, pattern='^[a-f0-9]{64}$'),
                   document_sha256: str | None = Query(default=None, pattern='^[a-f0-9]{64}$')):
        doc, path = source(doc_id)
        if document_sha256 and document_sha256 != doc['sha256']:
            raise HTTPException(409, '该引用的 PDF 版本已变更，请重新检索。')
        rows = store.rows('SELECT text,metadata FROM pages WHERE document_id=? AND page=?', (doc_id, page))
        if doc['format'] != '.pdf' or not rows:
            raise HTTPException(404, '课件原页不存在')
        row = rows[0]
        current_hash = text_hash(row['text'])
        if ocr_sha256 and ocr_sha256 != current_hash:
            raise HTTPException(409, '该引用的 OCR 版本已变更，请重新检索后定位。')
        with pymupdf.open(path) as pdf:
            rect = pdf[page - 1].rect
            result = focus_regions(row['text'], json.loads(row['metadata']), quote, rect.width, rect.height)
        return {**result, 'ocr_sha256': current_hash, 'document_sha256': doc['sha256'],
                'page': page, 'kind': 'literal_ocr_line_locator'}

    @app.get("/api/search")
    def search(q: str = Query(min_length=1, max_length=2000), limit: int = Query(8, ge=1, le=30), doc_id: str | None = None):
        return {"method": SOURCE_SEARCH_METHOD, "scope": store.search_scope(doc_id), "results": store.search(q, limit, doc_id)}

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
        if retrieval not in {"source", "semantic", "lightrag", "course"}:
            raise HTTPException(400, "无效检索类型")
        selected_ids = sorted(set(body.document_ids))
        if retrieval == 'course' and body.conversation_id and 'document_ids' not in body.model_fields_set:
            previous = store.rows("""SELECT metadata FROM messages WHERE conversation_id=? AND role='assistant'
                                     AND json_extract(metadata,'$.mode')='course_text' ORDER BY id DESC LIMIT 1""",
                                  (body.conversation_id,))
            if previous:
                scope = json.loads(previous[0]['metadata']).get('scope') or {}
                selected_ids = scope.get('document_ids', [])
        if selected_ids and retrieval != 'course':
            raise HTTPException(400, '指定课件范围仅用于课程问答。')
        if selected_ids and not set(selected_ids) <= course_text.pages_by_document().keys():
            raise HTTPException(400, '所选课件不在已发布索引中，请更新选择。')
        if body.answer_policy == 'evidence_checked' and (not course.enabled or retrieval != 'lightrag'):
            raise HTTPException(400, '逐条证据校验仅用于本地课程智能问答。')
        if retrieval == 'course' or (retrieval == 'lightrag' and course.enabled):
            service = None
            if retrieval == 'lightrag':
                def ready():
                    state = course.status()
                    return {'available': state['ready'], 'reason': state.get('reason', '')}
                async def graph_answer(question, *, history, on_stage):
                    if body.answer_policy == 'evidence_checked':
                        return await checked_answers.query(question, mode=body.mode, method=body.course_method,
                                                           history=history, on_stage=on_stage)
                    await on_stage('retrieval_generation', '正在检索课件并核对原文')
                    return await course.query(question, mode=body.mode, method=body.course_method,
                                              history=history, verify_short_facts=True)
                service = SimpleNamespace(status=ready, query=graph_answer)
            execution = 'course' if retrieval == 'course' else {'retrieval': retrieval, 'mode': body.mode,
                'method': body.course_method, 'answer_policy': body.answer_policy}
            if selected_ids:
                service = full_answers.within_documents(selected_ids)
                execution = {"retrieval": retrieval, "document_ids": selected_ids}
            prepared = full_runs.start(body.request_id or uuid.uuid4().hex, body.question, body.conversation_id,
                                       service=service, execution_identity=execution)
            return StreamingResponse(full_runs.stream(prepared),
                                     media_type='text/event-stream', headers={'Cache-Control': 'no-cache', 'X-Accel-Buffering': 'no'})
        if retrieval == "lightrag" and not course.enabled:
            rag.authorize("query")
            rag.provider.require()
        if retrieval == "semantic" and not course.enabled:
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
            request_began = time.perf_counter()
            try:
                if retrieval == "source":
                    hits = store.search(body.question)
                    answer = "找到以下课件原文，可点击来源逐页核对。" if hits else "未找到匹配的课件原文，请尝试英文术语或更短的关键词。"
                    citations = [{**r, "page_start": r["page"], "page_end": r["page"]} for r in hits]
                    metadata = {"method": SOURCE_SEARCH_METHOD, "scope": store.search_scope(), "citations": citations, "mode": "source_search"}
                    yield event("evidence", metadata)
                    yield event("token", {"text": answer})
                elif retrieval == 'semantic' and course_text.configured:
                    yield event('status', {'stage': 'retrieval', 'message': '正在检索全课语义索引'})
                    scope, citations = await course_text.search_for_chat(body.question)
                    answer = ('找到以下语义相关课件，可点击来源打开原页。' if citations
                              else '已发布的语义索引没有可检索的课件页。')
                    method = 'local_bge_m3_dense_cosine'
                    if scope.get('retrieval_parts'):
                        method = 'local_bge_m3_split_top4'
                        if citations:
                            answer = '已按两个子问题分别检索，交替选取并合并以下课件页。'
                    metadata = {'method': method, 'scope': scope, 'citations': citations,
                                'mode': 'semantic_search', 'model': COURSE_TEXT_MODEL, 'index_id': scope['id'],
                                'timings': {'total_s': time.perf_counter() - request_began}}
                    yield event('evidence', metadata)
                    yield event('token', {'text': answer})
                elif course.enabled:
                    if body.answer_policy == 'evidence_checked':
                        async for kind, data in query_progress(
                            lambda phase: checked_answers.query(body.question, mode=body.mode,
                                method=body.course_method, history=history, on_stage=phase), tasks):
                            if kind == 'status':
                                yield event(kind, data)
                            else:
                                result = data
                    else:
                        yield event('status', {'stage':'retrieval_generation', 'message':
                            '正在检索课件片段' if retrieval == 'semantic' else '正在检索课件并组织回答'})
                        result = await course.query(body.question, mode=body.mode, method='bge' if retrieval == 'semantic' else body.course_method,
                                                    history=history, search_only=retrieval == 'semantic',
                                                    verify_short_facts=retrieval == 'lightrag')
                    answer = result['answer']
                    metadata = answer_metadata(result)
                    if retrieval == 'semantic':
                        metadata.update(mode='semantic_search', scope={**result['scope'], 'kind': 'semantic_index'},
                                        model='bge-m3-fp16-local')
                        if not result['citations']:
                            answer = '当前40页语义索引没有找到相关片段，可以换用原文检索。'
                    else:
                        metadata['model'] = result['model']
                        if result.get('grounding'):
                            metadata['grounding'] = result['grounding']
                    metadata['usage'] = result.get('usage_total', result['usage_after'])
                    for key in ('answer_policy', 'verification', 'timings', 'quality_usage_before', 'quality_usage_after'):
                        if key in result:
                            metadata[key] = result[key]
                    if result.get('raw_reader') and 'quality_usage_after' in result:
                        metadata['answer_cache_hit'] = result['quality_usage_after']['requests'] == result['quality_usage_before']['requests']
                    if 'timings' not in metadata:
                        metadata['timings'] = {'total_s':time.perf_counter()-request_began}
                    yield event('evidence', metadata)
                    yield event('token', {'text': answer})
                elif retrieval == "semantic":
                    citations = await semantic.search(body.question)
                    answer = "找到以下语义相关的课件片段。分数为余弦相似度，可打开原页核对内容。"
                    metadata = {"method": "bge_m3_dense_cosine", "scope": semantic.status()["index"], "citations": citations, "mode": "semantic_search"}
                    yield event("evidence", metadata)
                    yield event("token", {"text": answer})
                else:
                    result = await rag.query(body.question, body.mode, history, stream=True)
                    metadata = {"citations": result["citations"], "mode": body.mode, "index_id": rag.s.index_id,
                                "scope": {"kind": "knowledge_graph", "index_id": rag.s.index_id,
                                          "pages": (rag.s.kg_scope or {}).get("pages", [])}}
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
                message = str(exc) if isinstance(exc, (ModelUnavailable, EmbeddingError, LLMError, ValueError, RuntimeError)) else '查询失败，请检查配置并重试。'
                if 'Persistent local request/token cap reached' in message:
                    message = '本地问答运行额度已用完，请切换原文检索，或调整本地工作区的运行上限。'
                yield event('error', {'message':message})
        return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/graph")
    async def graph(label: str = Query("*", max_length=200), limit: int = Query(100, ge=1, le=300)):
        result=await rag.graph(label, limit)
        original=graph_snapshot(settings,store)
        return graph_provenance(result, original)

    @app.get('/api/chapter/graph')
    def course_chapter_graph(label: str = Query('*', min_length=1, max_length=200),
                             limit: int = Query(100, ge=1, le=300)):
        if not course.enabled:
            raise HTTPException(404, '章节图谱未发布')
        try:
            return reviewed_graph(settings.root, chapter_preview(settings.root, store, label, limit))
        except FileNotFoundError as error:
            raise HTTPException(404, '章节图谱未发布') from error
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise HTTPException(409, '章节图谱版本或课件来源无法核验') from error

    def graph_provenance(result, snap):
        entities = {r["id"]: r for r in snap["items"] if r["kind"] == "entity"}
        relations = {
            tuple(sorted((r["source"], r["target"]))): r
            for r in snap["items"] if r["kind"] == "relation"
        }
        reviews = ReviewDB(settings.data_dir / "stage5_review.sqlite").reviews(snap["snapshot"])
        pages = {
            (r["document_id"], r["page"]): json.loads(r["metadata"]).get("printed_slide_number")
            for r in store.rows("SELECT document_id,page,metadata FROM pages")
        }

        def attach(row, raw):
            if raw is None:
                return
            judgment = reviews.get(raw["id"])
            row.update(raw_id=raw["id"], review_status=judgment["label"] if judgment else "pending",
                       missing_chunk_ids=raw["missing_chunk_ids"], properties=raw["properties"],
                       sources=[{**source, "printed_slide": pages.get((source["document_id"], source["page_start"]))}
                                for source in raw["sources"]])

        for row in result.get("nodes", []):
            attach(row, entities.get(row["id"]))
        for row in result.get("edges", []):
            attach(row, relations.get(tuple(sorted((row["source"], row["target"])))))
        result = {**result, "snapshot": snap["snapshot"], "directed": snap["directed"],
                  "total_nodes": len(entities), "total_edges": len(relations)}
        return reviewed_graph(settings.root, result, store) if course.enabled else result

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
        result = {'index_id':expanded_settings.index_id,'state':'readonly_real_graph',
                'nodes':[{'id':name,'labels':[name],'properties':entities[name]['properties'],'sources':entities[name]['sources']} for name in names],
                'edges':[{'source':edge['source'],'target':edge['target'],'properties':edge['properties'],'sources':edge['sources']} for edge in relations
                         if edge['source'] in keep and edge['target'] in keep],
                'message':'' if entities else '扩展图谱尚未写入；不会为可视化调用模型'}
        return graph_provenance(result, snap)

    app.include_router(research_router(settings, store, semantic, expanded_settings, model_status))

    @app.get('/api/review')
    def review_workspace():
        return RedirectResponse('/#review')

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
