"""Read-only chapter graph preview tied to its audited source snapshot."""

import re
from pathlib import Path

from backend.course_text_index import read_json
from backend.parsing import digest


def chapter_release(root, store):
    base = Path(root) / 'research/course_chapter_graph'
    ident = read_json(base / 'pointer.json')['id']
    if not isinstance(ident, str) or not re.fullmatch(r'[a-f0-9]{24}', ident):
        raise ValueError('章节图谱版本无效')
    target = base / ident
    release = read_json(target / 'preview-release.json')
    if release['id'] != ident:
        raise ValueError('章节图谱版本不一致')
    docs = {row['id']: row['sha256'] for row in store.rows(
        "SELECT id,sha256 FROM documents WHERE removed=0 AND status='parsed'")}
    if any(docs.get(key) != sha for key, sha in release['documents'].items()):
        raise ValueError('章节图谱的课件版本已变更')
    return target, release


def chapter_status(root, store):
    try:
        target, release = chapter_release(root, store)
        if not (target / 'preview.json').is_file():
            return None
        return {key: release[key] for key in ('id', 'pages', 'nodes', 'edges')}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def chapter_preview(root, store, label, limit):
    target, release = chapter_release(root, store)
    preview = target / 'preview.json'
    if digest(preview) != release['preview_sha256']:
        raise ValueError('章节图谱预览未通过完整性检查')
    graph = read_json(preview)
    nodes = graph['nodes']
    if label != '*':
        term = label.casefold()
        matches = [row['id'] for row in nodes if term in row['id'].casefold()]
        matches.sort(key=lambda ident: (ident.casefold() != term, ident.casefold()))
        match_ids = set(matches)
        neighbors = {edge['target'] for edge in graph['edges'] if edge['source'] in match_ids}
        neighbors.update(edge['source'] for edge in graph['edges'] if edge['target'] in match_ids)
        order = dict.fromkeys(matches + sorted(neighbors))
        by_id = {row['id']: row for row in nodes}
        nodes = [by_id[ident] for ident in order]
    nodes = nodes[:limit]
    visible = {row['id'] for row in nodes}
    edges = [edge for edge in graph['edges'] if edge['source'] in visible and edge['target'] in visible]
    return {**graph, 'nodes': nodes, 'edges': edges}
