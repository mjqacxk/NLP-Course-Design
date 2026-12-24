"""Fixed-budget graph context ablations; uses questions and provenance, never labels."""

import json

import tiktoken

from research.evidence_selector import bm25

METHODS = ('relation_first', 'balanced', 'query_relations')


def entries(graph, sources):
    result = {'entities': [], 'relationships': []}
    for kind in result:
        for row in graph.get(kind, []):
            ids = [key for key in row.get('source_id', '').split('<SEP>') if key]
            if not ids or any(key not in sources for key in ids):
                raise ValueError('Graph record requires tracked source IDs')
            result[kind].append({'kind': kind, 'name': row.get('entity_name'), 'from': row.get('src_id'),
                                 'to': row.get('tgt_id'), 'description': row.get('description', ''),
                                 'sources': sorted({sources[key]['sid'] for key in ids})})
    return result


def ranked(question, rows):
    docs = [{'id': str(index).zfill(5), 'title': ' '.join(str(row.get(k) or '') for k in ('name', 'from', 'to')),
             'text': row['description']} for index, row in enumerate(rows)]
    order, _ = bm25(question, docs, title_weight=1)
    return [rows[int(key)] for key in order]


def pack(question, documents, ranking, graph, sources, method, *, graph_tokens=1500, relation_tokens=1000,
         context_tokens=6000, limit=2):
    if method not in METHODS or not 0 < relation_tokens < graph_tokens:
        raise ValueError('Valid graph packing variant and explicit quotas required')
    encoder = tiktoken.get_encoding('cl100k_base')

    def size(value):
        return len(encoder.encode(json.dumps(value, ensure_ascii=False), disallowed_special=()))

    groups = entries(graph, sources)
    if method == 'query_relations':
        groups = {kind: ranked(question, values) for kind, values in groups.items()}
    selected, kind_selected = [], {'entities': [], 'relationships': []}
    for kind in ('relationships', 'entities'):
        cap = graph_tokens if method == 'relation_first' else relation_tokens if kind == 'relationships' else graph_tokens - relation_tokens
        for row in groups[kind]:
            if size(selected + [row]) > graph_tokens or size(kind_selected[kind] + [row]) > cap:
                continue
            selected.append(row)
            kind_selected[kind].append(row)
    by_id = {row['id']: row for row in documents}
    passages, selected_paragraphs = [], []
    for ident in ranking[:limit]:
        row = by_id[ident]
        passage = {'id': row['sid'], 'title': row['title'], 'text': row['text']}
        if size({'graph': selected, 'passages': passages + [passage]}) <= context_tokens:
            passages.append(passage)
            selected_paragraphs.append(ident)
    payload = {'question': question, 'graph': selected, 'passages': passages}
    visible = sorted({key for row in selected for key in row['sources']} | {row['id'] for row in passages})
    return json.dumps(payload, ensure_ascii=False), {
        'method': method, 'selected_paragraphs': selected_paragraphs, 'visible_source_ids': visible,
        'graph_tokens': size(selected), 'context_tokens': size({'graph': selected, 'passages': passages}),
        'entities': len(kind_selected['entities']), 'relationships': len(kind_selected['relationships']),
        'relation_token_cap': graph_tokens if method == 'relation_first' else relation_tokens,
        'entity_token_cap': graph_tokens if method == 'relation_first' else graph_tokens - relation_tokens,
        'label_accessed': False}
