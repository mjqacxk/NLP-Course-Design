"""Verified full-course graph: one learning view and independently counted relation layers."""
from collections import Counter
from pathlib import Path
import re
from threading import RLock

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse
import networkx as nx

from backend.course_text_index import read_json
from backend.parsing import digest
from backend.source_focus import text_hash
from backend.source_state import valid_sources

COURSE_ID = 'course:nlp'


class CourseGraphService:
    def __init__(self, root, store):
        self.root, self.store = Path(root), store
        self._lock = RLock()
        self._cache = None

    def load(self):
        with self._lock:
            base = self.root / 'data/course_graph'
            pointer = read_json(base / 'active.json')
            ident = pointer.get('id')
            if not isinstance(ident, str) or not re.fullmatch(r'[a-f0-9]{24}', ident):
                raise ValueError('全课图谱版本标识无效。')
            target = base / 'releases' / ident
            ready_path = target / 'ready.json'
            if digest(ready_path) != pointer['ready_sha256']:
                raise ValueError('全课图谱发布清单已变更。')
            ready = read_json(ready_path)
            if ready['id'] != ident:
                raise ValueError('全课图谱版本不一致。')
            signature = tuple((name, (target / name).stat().st_mtime_ns, (target / name).stat().st_size)
                              for name in sorted(ready['files']))
            if self._cache is None or self._cache[0] != (ident, signature):
                for name, sha in ready['files'].items():
                    path = (target / name).resolve()
                    if not path.is_relative_to(target.resolve()) or digest(path) != sha:
                        raise ValueError('全课图谱文件完整性校验失败。')
                graph = read_json(target / 'graph.json')
                sources = {row['chunk_id']: row for row in read_json(target / 'sources.json')}
                self._cache = ((ident, signature), graph, sources)
            _, graph, sources = self._cache
            if read_json(self.root / 'data/course_text/active.json')['id'] != ready['text_index_id']:
                raise ValueError('课件文本索引已更新，请重建全课图谱。')
            valid_sources(self.store, list(sources.values()), expected=ready['documents'], strict=True)
            return target, ready, graph, sources

    def status(self):
        try:
            _, ready, graph, _ = self.load()
            return {'available': True, 'published': True, 'id': ready['id'],
                    'version': graph['version'], 'metrics': graph['metrics'], 'chapters': graph['chapters'],
                    'reason': '', 'method': graph['review']['method']}
        except FileNotFoundError:
            return {'available': False, 'published': False, 'reason': '全课程图谱尚未发布。'}
        except (OSError, ValueError, KeyError, TypeError) as error:
            return {'available': False, 'published': True, 'reason': str(error)}

    @staticmethod
    def citations(refs, sources, limit=4):
        result, seen = [], set()
        # Prefer multiple lectures over several copies of the same concept on one slide deck.
        ordered = sorted(refs, key=lambda r: (int(re.search(r'lec(\d+)', sources[r['page_key']]['name'])[1]),
                                             sources[r['page_key']]['page_start']))
        first_per_doc = {}
        for ref in ordered:
            first_per_doc.setdefault(sources[ref['page_key']]['document_id'], ref)
        ordered = [*first_per_doc.values(), *ordered]
        for ref in ordered:
            key = ref['page_key']
            if key in seen:
                continue
            source = sources[key]
            excerpt = source['text'][ref['start']:ref['end']]
            result.append({**source, 'excerpt': excerpt, 'ocr_sha256': text_hash(source['text']),
                           'excerpt_kind': 'graph_original_span'})
            seen.add(key)
            if len(result) == limit:
                break
        return result

    def preview(self, query='*', *, chapter=None, view='overview', limit=300, depth=1, include_chapters=False):
        _, ready, graph, sources = self.load()
        all_nodes = {n['id']: n for n in graph['nodes']}
        pool = {key: row for key, row in all_nodes.items() if chapter is None or chapter in row['chapter_ids']}
        eligible_edges = [e for e in graph['edges'] if e['source'] in pool and e['target'] in pool
                          and (chapter is None or any(self.chapter_of(sources[r['page_key']]['name']) == chapter for r in e['evidence']))]
        degree = Counter(node for edge in eligible_edges for node in (edge['source'], edge['target']))
        searched = query.strip() not in ('', '*')
        if searched:
            term = query.strip().casefold()
            def relevance(row):
                names = [row['id'], row['label'], *row['aliases'], *row['observed_forms']]
                return (not any(term == s.casefold() for s in names), -degree[row['id']], row['label'])
            matched = [n for n in pool.values() if any(term in s.casefold() for s in [n['id'], n['label'], *n['aliases'], *n['observed_forms']])]
            matched.sort(key=relevance)
            selected = {n['id'] for n in matched}
            frontier = set(selected)
            for _ in range(depth):
                neighbors = {e['target'] for e in eligible_edges if e['source'] in frontier}
                neighbors |= {e['source'] for e in eligible_edges if e['target'] in frontier}
                frontier = neighbors - selected
                selected |= frontier
            ordered = [*matched, *sorted((pool[n] for n in selected if n not in {r['id'] for r in matched}), key=relevance)]
            chosen = ordered[:limit]
        elif view == 'overview' and chapter is None:
            selected = set()
            for ch in range(1, 13):
                local_degree = Counter(node for edge in eligible_edges
                    if any(self.chapter_of(sources[r['page_key']]['name']) == ch for r in edge['evidence'])
                    for node in (edge['source'], edge['target']))
                ranked = sorted((n for n in pool.values() if ch in n['chapter_ids']),
                                key=lambda n: (-local_degree[n['id']], len(n['chapter_ids']), n['id']))
                selected.update(n['id'] for n in ranked[:3])
            chosen = [pool[key] for key in sorted(selected)][:limit]
        else:
            chosen = sorted(pool.values(), key=lambda n: (-degree[n['id']], n['label']))[:limit]
        chosen_ids = {n['id'] for n in chosen}
        edges = [e for e in eligible_edges if e['source'] in chosen_ids and e['target'] in chosen_ids]
        node_rows = []
        for node in chosen:
            refs = [r for r in node['evidence'] if chapter is None or self.chapter_of(sources[r['page_key']]['name']) == chapter]
            citations = self.citations(refs, sources)
            node_rows.append({'id': node['id'], 'raw_id': node['id'], 'labels': [node['label']],
                'properties': {'entity_type': node['type'], 'description': citations[0]['excerpt'] if citations else '',
                               'chapter_ids': node['chapter_ids'], 'aliases': node['aliases'],
                               'mention_pages': len(node['evidence']),
                               'normalization_note': node.get('normalization_note', '')}, 'sources': citations,
                'review_status': 'source_verified', 'kind': 'concept', 'missing_chunk_ids': []})
        edge_rows = []
        for edge in edges:
            refs = [r for r in edge['evidence'] if chapter is None or self.chapter_of(sources[r['page_key']]['name']) == chapter]
            edge_rows.append({'id': edge['id'], 'raw_id': edge['id'], 'source': edge['source'], 'target': edge['target'],
                'properties': {'relation_type': edge['predicate'], 'relation_label': edge['label'],
                    'description': f"{all_nodes[edge['source']]['label']} — {edge['label']} → {all_nodes[edge['target']]['label']}"},
                'sources': self.citations(refs, sources), 'review_status': edge.get('review_status', 'model_cross_checked'), 'kind': 'semantic',
                'missing_chunk_ids': []})
        # Membership is a navigation layer and is never included in semantic relationship counts.
        if not searched or include_chapters:
            chapters = [row for row in graph['chapters'] if chapter is None or row['chapter'] == chapter]
            if searched:
                used = {c for n in chosen for c in n['chapter_ids']}
                chapters = [c for c in chapters if c['chapter'] in used]
            if chapter is None and not searched:
                node_rows.append({'id': COURSE_ID, 'raw_id': COURSE_ID, 'labels': ['自然语言处理 · 全课程'],
                    'properties': {'entity_type': 'course', 'description': '12讲课程总览。选择章节查看概念及原文关系。'},
                    'sources': [], 'kind': 'course', 'review_status': 'curriculum_structure', 'missing_chunk_ids': []})
            for ch in chapters:
                ident = f"chapter:{ch['chapter']}"
                source = next(s for s in sources.values() if s['document_id'] == ch['id'])
                node_rows.append({'id': ident, 'raw_id': ident, 'labels': [f"第{ch['chapter']}讲 · {ch['title']}"],
                    'properties': {'entity_type': 'chapter', 'chapter': ch['chapter'],
                        'description': f"{ch['text_pages']}页文本，{ch['concepts']}个概念，{ch['relation_count']}条有证据的知识关系。"},
                    'sources': [source], 'kind': 'chapter', 'review_status': 'curriculum_structure', 'missing_chunk_ids': []})
                if chapter is None and not searched:
                    edge_rows.append(self.membership(COURSE_ID, ident, '包含章节'))
                for node in chosen:
                    if ch['chapter'] in node['chapter_ids']:
                        edge_rows.append(self.membership(ident, node['id'], '本讲涉及'))
        return {'index_id': ready['id'], 'snapshot': ready['files']['graph.json'], 'directed': True,
                'total_nodes': graph['metrics']['concepts'], 'total_edges': graph['metrics']['semantic_relations'],
                'nodes': node_rows, 'edges': edge_rows, 'course_graph': {'metrics': graph['metrics'],
                    'chapter': chapter, 'view': view, 'chapters': graph['chapters'],
                    'semantic_edges_in_view': len(edges), 'concepts_in_view': len(chosen),
                    'truncated': len(pool) > len(chosen) and (view != 'overview' or chapter is not None),
                    'structural_edges_in_view': sum(e.get('kind') == 'membership' for e in edge_rows),
                    'automatic_review': True},
                'message': '' if node_rows else '没有匹配的课程概念，请尝试中文名称、英文名称或缩写。'}

    @staticmethod
    def chapter_of(name):
        return int(re.match(r'lec(\d+)', name, re.I)[1])

    @staticmethod
    def membership(source, target, label):
        ident = 'membership:' + source + ':' + target
        return {'id': ident, 'raw_id': ident, 'source': source, 'target': target,
                'properties': {'relation_type': 'membership', 'relation_label': label, 'description': label},
                'sources': [], 'kind': 'membership', 'review_status': 'curriculum_structure', 'missing_chunk_ids': []}

    def path(self, source, target, *, max_hops=6):
        _, ready, graph, sources = self.load()
        def resolve(name):
            for n in graph['nodes']:
                if name.casefold() in {s.casefold() for s in [n['id'], n['label'], *n['aliases']]}:
                    return n['id']
            raise ValueError('未找到课程概念：' + name)
        a, b = resolve(source), resolve(target)
        network = nx.Graph()
        network.add_nodes_from(n['id'] for n in graph['nodes'])
        network.add_edges_from((e['source'], e['target']) for e in graph['edges'])
        try:
            path = nx.shortest_path(network, a, b)
        except nx.NetworkXNoPath:
            path = []
        if len(path) > max_hops + 1:
            path = []
        selected = []
        for left, right in zip(path, path[1:]):
            edge = next(e for e in graph['edges'] if {e['source'], e['target']} == {left, right})
            selected.append({**edge, 'traversed_reverse': edge['source'] != left,
                             'sources': self.citations(edge['evidence'], sources)})
        labels = {n['id']: n['label'] for n in graph['nodes']}
        return {'index_id': ready['id'], 'nodes': [{'id': key, 'label': labels[key]} for key in path],
                'edges': selected, 'semantic_only': True, 'message': '' if path else '未找到当前证据支持的关联路径。',
                'meaning': '路径表示知识关联，逐条保留原始关系方向，不表示自动推出新的结论。'}


def course_graph_router(root, store, service=None):
    service = service or CourseGraphService(root, store)
    router = APIRouter(prefix='/api/course-graph')

    def checked(call):
        try:
            return call()
        except FileNotFoundError as error:
            raise HTTPException(404, '全课图谱尚未发布。') from error
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise HTTPException(409, str(error)) from error

    @router.get('/status')
    def status():
        return service.status()

    @router.get('')
    def graph(label: str = Query('*', min_length=1, max_length=200), chapter: int | None = Query(None, ge=1, le=12),
              view: str = Query('overview', pattern='^(overview|concepts)$'), limit: int = Query(300, ge=1, le=500),
              depth: int = Query(1, ge=0, le=3), include_chapters: bool = False):
        return checked(lambda: service.preview(label, chapter=chapter, view=view, limit=limit, depth=depth, include_chapters=include_chapters))

    @router.get('/concepts')
    def concepts():
        return checked(lambda: [{'id': n['id'], 'label': n['label'], 'aliases': n['aliases']}
                                for n in service.load()[2]['nodes']])

    @router.get('/path')
    def path(source: str = Query(min_length=1, max_length=120), target: str = Query(min_length=1, max_length=120),
             max_hops: int = Query(6, ge=1, le=8)):
        return checked(lambda: service.path(source, target, max_hops=max_hops))

    @router.get('/coverage')
    def coverage():
        return checked(lambda: read_json(service.load()[0] / 'pages.json'))

    @router.get('/export/{format}')
    def export(format: str):
        names = {'json': ('graph.json', 'application/json'), 'graphml': ('graph.graphml', 'application/xml'),
                 'nodes.csv': ('nodes.csv', 'text/csv'), 'relations.csv': ('relations.csv', 'text/csv'),
                 'zip': ('course-graph.zip', 'application/zip')}
        if format not in names:
            raise HTTPException(404, '不支持的导出格式。')
        target = checked(lambda: service.load()[0])
        filename, media_type = names[format]
        return FileResponse(target / filename, media_type=media_type, filename='NLP-course-' + filename)

    return router
