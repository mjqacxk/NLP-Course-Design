"""Keep the failed mixed workspace and rebuild with a globally unique workspace key."""
import asyncio

from research import course_round_chapters as original
from research.course_rounds import frozen
from research.local_graph_runtime import make_rag
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from backend.course_text_index import read_json


class ReuseSuccessful(LocalModelSession):
    def __init__(self, folder, old):
        super().__init__(folder, caps=original.CAPS)
        self.old = LocalModelSession(old, caps=original.CAPS)
        self.reused = set()

    def request(self, endpoint, body, kind, *, output_reserve=0):
        key = content_hash([endpoint, body])
        with self.old.db() as db:
            row = db.execute('SELECT state FROM requests WHERE id=?', (key,)).fetchone()
        if row and row[0] == 'success':
            result = self.old.request(endpoint, body, kind, output_reserve=output_reserve)
            self.reused.add(key)
            write_json(self.folder / 'reuse.json', sorted(self.reused))
            return result
        return super().request(endpoint, body, kind, output_reserve=output_reserve)


async def recover():
    parent, _, _ = frozen()
    chapters = read_json(parent / 'chapters.json')
    registry = {}
    for lecture, sources in chapters.items():
        target = parent / ('chapters' if lecture == '7' else 'chapters_v2') / lecture
        workspace = 'chapter' if lecture == '7' else 'chapter_10_' + parent.name[:12]
        original.WORKSPACE = workspace
        if lecture == '10':
            spec = {'sources_sha256': content_hash(sources), 'workspace': workspace,
                'recovery_code_sha256': sha256(ROOT / 'research/course_chapter_recovery.py'),
                'original_code_sha256': sha256(ROOT / 'research/course_round_chapters.py'),
                'reason': 'LightRAG process-wide storage cache is keyed by workspace; duplicate keys mixed the two working directories.',
                'old_folder_retained': str((parent / 'chapters/10').relative_to(ROOT)), 'caps': original.CAPS}
            if (target / 'protocol.json').exists() and read_json(target / 'protocol.json')['spec'] != spec:
                raise ValueError('Recovery protocol changed')
            if not (target / 'protocol.json').exists():
                write_json(target / 'protocol.json', {'spec': spec, 'at': now()})
                write_json(target / 'sources.json', sources)
            client = ReuseSuccessful(target / 'build_inference', parent / 'chapters/10/build_inference')
            rag = make_rag(target / 'graph', workspace, client)
            await rag.initialize_storages()
            try:
                for source in sources:
                    path = target / 'graph' / workspace / 'kv_store_doc_status.json'
                    if path.exists() and read_json(path).get(source['chunk_id'], {}).get('status') == 'processed':
                        continue
                    await rag.ainsert(source['text'], ids=source['chunk_id'], file_paths=source['chunk_id'] + '.pdf')
                    print('isolated', lecture, source['page_start'], flush=True)
            finally:
                await rag.finalize_storages()
        graph, mapping, report = original.audit(target, sources)
        write_json(target / 'source-map.json', mapping)

        def provenance(attrs):
            return {'properties': attrs, 'review_status': 'pending', 'direction_status': 'unreviewed', 'missing_chunk_ids': [],
                    'sources': [mapping[key] for key in dict.fromkeys(attrs['source_id'].split('<SEP>'))]}
        nodes = [{'id': key, 'raw_id': key, 'labels': [key], **provenance(attrs)} for key, attrs in sorted(graph.nodes(data=True))]
        edges = [{'source': a, 'target': b, 'raw_id': f'edge-{i}', **provenance(attrs)} for i, (a, b, attrs) in enumerate(sorted(graph.edges(data=True)))]
        write_json(target / 'preview.json', {'index_id': parent.name + '-' + lecture + '-isolated', 'snapshot': report['graph_sha256'],
            'directed': graph.is_directed(), 'total_nodes': len(nodes), 'total_edges': len(edges), 'nodes': nodes, 'edges': edges})
        release = {**report, 'id': parent.name + '-' + lecture + '-isolated', 'preview_sha256': sha256(target / 'preview.json'),
            'documents': {s['document_id']: s['document_sha256'] for s in sources}}
        write_json(target / 'release.json', release)
        registry[lecture] = {'title': '第 ' + lecture + ' 讲 · ' + ('语言模型' if lecture == '7' else 'Transformer / Attention'),
            'folder': str(target.relative_to(ROOT)), **release}
        query = LocalModelSession(target / 'query_v2_inference', caps=original.QUERY_CAPS)
        rag = make_rag(target / 'graph', workspace, query)
        await rag.initialize_storages()
        checks = []
        try:
            from lightrag import QueryParam
            for mode in original.MODES:
                for i, source in enumerate(sources[:3]):
                    path = target / 'retrieval_v2' / f'{mode}-{i}.json'
                    question = source['title'] + '：课件主要介绍了什么概念和方法？'
                    if not path.exists():
                        raw = await rag.aquery_data(question, QueryParam(mode=mode, enable_rerank=False, top_k=8, chunk_top_k=3,
                            max_entity_tokens=800, max_relation_tokens=800, max_total_tokens=3600))
                        write_json(path, raw)
                    data = read_json(path).get('data', {})
                    pages = [mapping[row['chunk_id']]['page_start'] for row in data.get('chunks', [])]
                    checks.append({'mode': mode, 'reference_page': source['page_start'], 'pages': pages,
                        'hit': source['page_start'] in pages, 'entities': len(data.get('entities', [])), 'relations': len(data.get('relationships', []))})
        finally:
            await rag.finalize_storages()
        # The graph must remain isolated after storage reload and all five query modes.
        original.audit(target, sources)
        write_json(target / 'checks-v2.json', {'observations': checks, 'usage': query.stats(), 'at': now()})
    dest = ROOT / 'data/course_chapters/active.json'
    dest.parent.mkdir(parents=True, exist_ok=True)
    write_json(dest.with_suffix('.candidate.json'), {'chapters': registry, 'published_at': now()})
    dest.with_suffix('.candidate.json').replace(dest)
    return registry


if __name__ == '__main__':
    print(asyncio.run(recover()))
