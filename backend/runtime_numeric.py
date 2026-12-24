"""Live numeric pilot with retryable inference and final source validation."""
from backend.course_numeric import CourseNumericLab, QUERY_CAPS, WORKSPACE, lab_folder, read
from backend.release_review import release
from backend.runtime_client import RuntimeModelSession
from backend.source_state import valid_sources, published_sources
from backend.store import Store
from research.local_graph_runtime import make_rag


class RuntimeNumericLab(CourseNumericLab):
    def __init__(self, root, enabled=False, lock=None, store=None):
        super().__init__(root, enabled, lock)
        self.store = store

    async def get(self):
        if not self.enabled:
            raise ValueError('请使用本地课程演示配置开启数值试点')
        target = lab_folder(self.root)
        if not (target / 'ready.json').is_file():
            raise ValueError('课程数值试点图谱尚未构建完成')
        if self.rag is None:
            self.client = RuntimeModelSession(target / 'query_runtime_v2', caps=QUERY_CAPS)
            self.rag = make_rag(target / 'graph', WORKSPACE, self.client)
            await self.rag.initialize_storages()
        return self.rag, target

    def status(self):
        value = super().status()
        if self.client is None and value.get('indexed'):
            target = lab_folder(self.root) / 'query_runtime_v2'
            value['historical_usage'] = value['usage']
            value['usage'] = RuntimeModelSession(target, caps=QUERY_CAPS).stats() if (target / 'ledger.sqlite').is_file() else {'requests': 0}
        value['runtime_version'] = 'gap-repairs-v1'
        return value

    async def query(self, question, mode='mix', calibrate=True):
        if not self.enabled:
            raise ValueError('请使用本地课程演示配置开启数值试点')
        state = release(self.root)
        if state is None:
            raise ValueError('数值试点来源尚无发布审核记录')
        if self.store is None:
            self.store = Store(self.root / 'data')
        expected = {r['document_id']: r['source_sha256'] for r in state['ocr_pages']}
        target = lab_folder(self.root)
        valid_sources(self.store, read(target / 'sources.json'), expected=expected, strict=True)
        value = dict(await super().query(question, mode, calibrate))
        published_sources(self.store, value, expected=expected)
        value['numeric_sources'] = valid_sources(self.store, value['numeric_sources'], expected=expected, strict=True)
        value['source_validation'] = 'current_pdf_sha256_checked'
        return value
