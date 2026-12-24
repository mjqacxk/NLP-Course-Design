import copy
import csv
import json
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient
import networkx as nx
import pymupdf
import pytest

from backend.atomic_io import write_json
from backend.course_graph import COURSE_ID, CourseGraphService, course_graph_router
from backend.course_graph_build import bind_relation, match_vocabulary, page_kind
from backend.course_graph_publish import apply_editorial_vocabulary, export_graph, filter_graph, predicate_gate, refresh_metrics, validate_graph
from backend.course_ontology import CHAPTERS, vocabulary
from backend.parsing import digest
from backend.store import Store


@pytest.fixture
def release_fixture(tmp_path):
    store = Store(tmp_path / 'data')
    entries = {row['id']: row for row in vocabulary()}
    sources = []
    for chapter, text in [(9, 'RNN vs LSTM\nLSTM uses input gate.\nLSTM retains distant information.'),
                          (10, 'Transformer uses self-attention.\nRNN vs Transformer.')]:
        path = tmp_path / f'lec{chapter} lesson.pdf'
        with pymupdf.open() as pdf:
            pdf.new_page()
            pdf.new_page().insert_text((40, 50), text)
            pdf.save(path)
        doc = store.register(path)
        store.execute("UPDATE documents SET status='parsed',page_count=2 WHERE id=?", (doc['id'],))
        sources.append({'document_id': doc['id'], 'document_sha256': doc['sha256'],
            'chunk_id': f"{doc['id']}-p2", 'page_start': 2, 'page_end': 2,
            'name': path.name, 'title': text.splitlines()[0], 'text': text,
            'url': f"/api/documents/{doc['id']}/file#page=2"})
    source_map = {s['chunk_id']: s for s in sources}
    texts = [s['text'] for s in sources]
    node_ids = ('rnn', 'lstm', 'input-gate', 'transformer', 'self-attention')
    nodes = []
    for ident in node_ids:
        refs = [{'page_key': s['chunk_id'], 'start': 0, 'end': len(s['text'])} for s in sources
                if ident in match_vocabulary(s['text'], [entries[ident]])]
        nodes.append({**entries[ident], 'chapter_ids': [9 + i for i, s in enumerate(sources)
                if ident in match_vocabulary(s['text'], [entries[ident]])], 'evidence': refs,
                'observed_forms': entries[ident]['aliases'], 'kind': 'concept'})
    edges = []
    for ident, a, predicate, b, index in [
        ('e1', 'rnn', 'contrasts_with', 'lstm', 0), ('e2', 'lstm', 'uses', 'input-gate', 0),
        ('e3', 'transformer', 'uses', 'self-attention', 1), ('e4', 'rnn', 'contrasts_with', 'transformer', 1),
    ]:
        edges.append({'id': ident, 'source': a, 'target': b, 'predicate': predicate,
            'label': predicate, 'kind': 'semantic', 'review_status': 'model_cross_checked',
            'evidence': [{'page_key': sources[index]['chunk_id'], 'start': 0, 'end': len(texts[index])}]})
    chapters = [{'chapter': 9 + i, 'id': s['document_id'], 'name': s['name'], 'sha256': s['document_sha256'],
        'title': CHAPTERS[9 + i], 'physical_pages': 2, 'text_pages': 1,
        'concepts': sum(9 + i in n['chapter_ids'] for n in nodes), 'relation_count': 2} for i, s in enumerate(sources)]
    graph = {'version': 'fixture', 'nodes': nodes, 'edges': edges, 'chapters': chapters,
        'metrics': {'documents': 2, 'physical_pages': 4, 'scanned_text_pages': 2, 'concepts': 5,
                    'semantic_relations': 4, 'cross_chapter_concepts': 1, 'pages_with_concepts': 2},
        'review': {'method': 'fixture'}, 'spec': {'text_index_id': 'a' * 24}}
    refresh_metrics(graph, source_map)
    pages = {'text_pages': [{'key': s['chunk_id'], 'concept_ids': [n['id'] for n in nodes
        if any(r['page_key'] == s['chunk_id'] for r in n['evidence'])]} for s in sources],
        'physical_pages': [{'chapter': n, 'page': p} for n in (9, 10) for p in (1, 2)]}
    target = tmp_path / 'data/course_graph/releases' / ('b' * 24)
    target.mkdir(parents=True)
    write_json(target / 'graph.json', graph)
    write_json(target / 'sources.json', sources)
    write_json(target / 'pages.json', pages)
    export_graph(target, graph, source_map)
    ready = {'id': target.name, 'text_index_id': 'a' * 24,
        'documents': {s['document_id']: s['document_sha256'] for s in sources},
        'files': {p.name: digest(p) for p in target.iterdir() if p.is_file()}}
    write_json(target / 'ready.json', ready)
    write_json(tmp_path / 'data/course_graph/active.json', {'id': target.name, 'ready_sha256': digest(target / 'ready.json')})
    write_json(tmp_path / 'data/course_text/active.json', {'id': 'a' * 24})
    return CourseGraphService(tmp_path, store), target, graph, source_map, pages, store


def test_alias_matching_keeps_original_word_boundaries_and_avoids_substrings():
    entries = [e for e in vocabulary() if e['id'] in ('bert', 'encoder', 'decoder', 'self-attention', 'prior')]
    found = match_vocabulary('BERT Encoder\nDECODER\nSelf Attention. ALBERT. zero prior knowledge.', entries)
    assert {'bert', 'encoder', 'decoder', 'self-attention'} <= set(found)
    assert len(found['bert']) == 1 and 'prior' not in found


def test_generic_kg_words_require_knowledge_context():
    entries = [e for e in vocabulary() if e['id'] in ('entity', 'relation', 'attribute')]
    assert match_vocabulary('人类语言的属性与多重逻辑关系。', entries) == {}
    assert set(match_vocabulary('知识图谱包含实体、关系、属性。', entries)) == {'entity', 'relation', 'attribute'}


def test_ocr_compounds_are_opt_in_and_short_alias_boundaries_still_apply():
    entries = [{'id': 'cell', 'aliases': ['conveyor belt']}, {'id': 'bert', 'aliases': ['BERT']}]
    text = 'flowoftheconveyorbeltweALBERT'
    assert not match_vocabulary(text, entries)
    assert set(match_vocabulary(text, entries, allow_compound_ocr=True)) == {'cell'}


def test_editorial_scope_excludes_retrieval_query_derivation_and_field_substrings():
    sources = {str(i): {'name': 'lec1 demo.pdf', 'page_start': i + 2, 'text': text}
               for i, text in enumerate(['Information Retrieval query and key value.',
                   '自然语言处理派生词的分析。', '自然语言有歧义。', 'Self Attention Query Key Value'])}
    graph = {'nodes': [], 'chapters': [], 'spec': {}, 'metrics': {}}
    pages = apply_editorial_vocabulary(graph, sources, {'vocabulary_updates': [
        {'id': 'key', 'aliases': ['Key']}, {'id': 'value', 'aliases': ['Value']}]})
    assert not {'query', 'key', 'value'} & set(pages['0'])
    assert not {'natural-language', 'oov'} & set(pages['1'])
    assert 'natural-language' in pages['2']
    assert {'query', 'key', 'value'} <= set(pages['3'])


def test_unselected_model_edges_are_closed_and_curated_facts_have_provenance(release_fixture):
    _, _, graph, sources, pages, _ = release_fixture
    relation = graph['edges'][1]
    result, audit = filter_graph(graph, sources, {'require_agent_review': True, 'decisions': {},
        'relations': [{'source': relation['source'], 'target': relation['target'],
            'predicate': relation['predicate'], 'evidence': relation['evidence'], 'reason': 'Checked original LSTM input gate statement.'}]})
    assert len(result['edges']) == 1
    assert result['edges'][0]['review_status'] == 'agent_reviewed'
    assert sum(row['disposition'] == 'excluded' for row in audit) == 4
    validate_graph(result, sources, pages, require_full=False)
    result['edges'][0]['evidence'][0]['end'] = 1
    with pytest.raises(ValueError, match='原文片段'):
        validate_graph(result, sources, pages, require_full=False)


def test_original_context_can_complete_a_line_citation_without_inventing_text():
    source = {'chunk_id': 'p', 'text': 'LSTM\nThe model uses an input gate.\nPage 9'}
    entries = {e['id']: e for e in vocabulary() if e['id'] in ('lstm', 'input-gate')}
    matches = {'p': match_vocabulary(source['text'], list(entries.values()))}
    row = {'subject': 'lstm', 'object': 'input-gate', 'predicate': 'uses', 'page': 'P1', 'start': 2, 'end': 2}
    candidate, reason = bind_relation(row, {'P1': source}, matches, entries)
    assert reason is None and candidate['evidence']['quote'] == 'LSTM\nThe model uses an input gate.'
    assert source['text'][candidate['evidence']['start']:candidate['evidence']['end']] == candidate['evidence']['quote']
    wrong, reason = bind_relation({**row, 'object': 'bert'}, {'P1': source}, matches, entries)
    assert wrong is None and reason == 'invalid_entity_or_relation'


@pytest.mark.parametrize('title,expected', [('目录', 'contents'), ('Thanks', 'closing'), ('课程考核', 'administration'),
    ('主观题', 'exercise'), ('Transformer模型', 'teaching')])
def test_page_dispositions_are_explicit(title, expected):
    assert page_kind({'page_start': 2, 'title': title}) == expected


def test_preview_has_twelve_lecture_navigation_not_false_semantic_membership(release_fixture):
    service, _, _, _, _, _ = release_fixture
    graph = service.preview()
    assert graph['course_graph']['metrics']['semantic_relations'] == 4
    assert graph['course_graph']['semantic_edges_in_view'] == 4
    assert any(n['id'] == COURSE_ID for n in graph['nodes'])
    assert sum(e['kind'] == 'semantic' for e in graph['edges']) == 4
    assert sum(e['kind'] == 'membership' for e in graph['edges']) == 8
    chapter = service.preview(chapter=9, view='concepts')
    assert {n['id'] for n in chapter['nodes'] if n['kind'] == 'concept'} == {'rnn', 'lstm', 'input-gate'}
    assert all(s['name'].startswith('lec9 ') for n in chapter['nodes'] for s in n['sources'])


def test_alias_search_and_semantic_path_preserve_relation_direction(release_fixture):
    service = release_fixture[0]
    graph = service.preview('LSTM')
    assert {n['id'] for n in graph['nodes']} == {'lstm', 'rnn', 'input-gate'}
    assert all(e['kind'] == 'semantic' for e in graph['edges'])
    path = service.path('LSTM', 'Transformer')
    assert [n['id'] for n in path['nodes']] == ['lstm', 'rnn', 'transformer']
    assert path['edges'][0]['traversed_reverse'] and path['edges'][0]['source'] == 'rnn'
    assert service.path('LSTM', 'Transformer', max_hops=1)['nodes'] == []
    assert service.preview('not-in-the-course')['nodes'] == []


@pytest.mark.parametrize('change', ['archive', 'source_bytes', 'snapshot_bytes', 'text_index'])
def test_live_graph_never_serves_stale_sources_even_after_cache_load(release_fixture, change):
    service, target, _, sources, _, store = release_fixture
    assert service.status()['available']
    source = next(iter(sources.values()))
    if change == 'archive':
        store.execute('UPDATE documents SET removed=1 WHERE id=?', (source['document_id'],))
    elif change == 'source_bytes':
        path = Path(store.document(source['document_id'])['path'])
        path.write_bytes(path.read_bytes() + b' changed')
    elif change == 'snapshot_bytes':
        (target / 'graph.json').write_text('{}', encoding='utf-8')
    else:
        write_json(service.root / 'data/course_text/active.json', {'id': 'c' * 24})
    assert service.status()['available'] is False
    with pytest.raises(ValueError):
        service.preview()


def test_export_files_are_round_trippable_and_layers_are_separate(release_fixture):
    _, target, _, _, _, _ = release_fixture
    semantic = nx.read_graphml(target / 'semantic.graphml')
    whole = nx.read_graphml(target / 'graph.graphml')
    assert semantic.number_of_nodes() == 5 and semantic.number_of_edges() == 4
    assert whole.number_of_nodes() == 8 and whole.number_of_edges() == 12
    with (target / 'relations.csv').open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    assert sum(r['relation_kind'] == 'semantic' for r in rows) == 4
    assert all(json.loads(r['evidence']) for r in rows if r['relation_kind'] == 'semantic')


def test_publication_validation_requires_actual_all_course_coverage(release_fixture):
    _, _, graph, sources, pages, _ = release_fixture
    assert validate_graph(graph, sources, pages, require_full=False)['passed']
    with pytest.raises(ValueError, match='12讲'):
        validate_graph(graph, sources, pages)
    damaged = copy.deepcopy(graph)
    damaged['edges'][0]['evidence'][0]['end'] = 99999
    with pytest.raises(ValueError, match='偏移'):
        validate_graph(damaged, sources, pages, require_full=False)
    damaged = copy.deepcopy(graph)
    damaged['edges'].append(damaged['edges'][0])
    with pytest.raises(ValueError, match='重复'):
        validate_graph(damaged, sources, pages, require_full=False)


def test_predicate_gate_rejects_known_cooccurrence_errors():
    entries = {n['id']: n for n in vocabulary()}
    assert not predicate_gate({'source': 'gpt', 'target': 'corpus', 'predicate': 'represents'},
                              'ARC is a reasoning corpus. GPT scored highly.', entries)
    assert not predicate_gate({'source': 'gpt', 'target': 'llm', 'predicate': 'extends'},
                              '现在的大模型。GPT is a model.', entries)
    assert predicate_gate({'source': 'lstm', 'target': 'vanishing', 'predicate': 'mitigates'},
                          'LSTM有助于缓解梯度消失问题。', entries)


def test_http_scope_paths_and_exports(release_fixture):
    service, _, _, _, _, store = release_fixture
    app = FastAPI()
    app.include_router(course_graph_router(service.root, store, service))
    with TestClient(app) as client:
        assert client.get('/api/course-graph/status').json()['available']
        response = client.get('/api/course-graph?chapter=9&view=concepts')
        assert response.status_code == 200 and response.json()['course_graph']['chapter'] == 9
        assert client.get('/api/course-graph?chapter=13').status_code == 422
        assert client.get('/api/course-graph/path?source=LSTM&target=Transformer').json()['edges']
        assert client.get('/api/course-graph/path?source=unknown&target=Transformer').status_code == 409
        assert client.get('/api/course-graph/export/graphml').status_code == 200
        assert client.get('/api/course-graph/export/unknown').status_code == 404
