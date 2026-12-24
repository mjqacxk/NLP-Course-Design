import copy
import hashlib
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.release_review import digest, graph_item, release, release_router, reviewed_graph


def sample():
    source = {'document_id': 'course', 'page_start': 3, 'page_end': 3, 'text': 'A connects B'}
    return {'nodes': [{'id': name, 'properties': {'description': 'generated'},
                       'sources': [source], 'review_status': 'pending'} for name in ['A', 'B']],
            'edges': [{'source': 'A', 'target': 'B', 'properties': {'description': 'generated edge'},
                       'sources': [source], 'review_status': 'pending'}]}


def publish(root, graph):
    decisions = {}
    for kind, rows in [('entity', graph['nodes']), ('relation', graph['edges'])]:
        for row in rows:
            decisions[digest(graph_item(kind, row))] = {
                'properties_sha256': digest(row.get('properties', {})),
                'disposition': 'published', 'display_description': 'source excerpt',
                'review_status': 'source_verified', 'reason': 'matched source'}
    state = {'id': 'v1', 'graph_decisions': decisions, 'ocr_pages': [], 'legacy_records': [],
             'completion': {'open_items': 0}}
    save(root, state)
    return state


def save(root, state):
    base = root / 'research/release_review'
    (base / 'v1').mkdir(parents=True, exist_ok=True)
    raw = json.dumps(state).encode()
    (base / 'v1/release.json').write_bytes(raw)
    (base / 'active.json').write_text(json.dumps({'folder': 'v1', 'sha256': hashlib.sha256(raw).hexdigest()}))


def test_published_view_replaces_generated_text_without_mutating_research_graph(tmp_path):
    graph = sample()
    original = copy.deepcopy(graph)
    publish(tmp_path, graph)
    output = reviewed_graph(tmp_path, graph)
    assert graph == original
    assert len(output['nodes']) == 2 and len(output['edges']) == 1
    assert output['nodes'][0]['properties']['description'] == 'source excerpt'
    assert output['nodes'][0]['review_origin'] == 'autonomous'
    assert output['release_review']['raw_nodes_in_response'] == 2


@pytest.mark.parametrize('change', ['description', 'text', 'page', 'new_node', 'entity_type'])
def test_changed_inputs_do_not_inherit_previous_approval(tmp_path, change):
    graph = sample()
    publish(tmp_path, graph)
    if change == 'entity_type':
        graph['nodes'][0]['properties']['entity_type'] = 'person'
    elif change == 'description':
        graph['nodes'][0]['properties']['description'] = 'new claim'
    elif change == 'text':
        graph['nodes'][0]['sources'] = [dict(graph['nodes'][0]['sources'][0], text='different')]
    elif change == 'page':
        graph['nodes'][0]['sources'] = [dict(graph['nodes'][0]['sources'][0], page_start=9)]
    else:
        graph['nodes'][0]['id'] = 'new node'
    output = reviewed_graph(tmp_path, graph)
    assert [r['id'] for r in output['nodes']] == ['B']
    assert output['edges'] == []


def test_excluded_entity_removes_incident_edge(tmp_path):
    graph = sample()
    state = publish(tmp_path, graph)
    state['graph_decisions'][digest(graph_item('entity', graph['nodes'][0]))]['disposition'] = 'isolated'
    save(tmp_path, state)
    assert reviewed_graph(tmp_path, graph)['edges'] == []


def test_missing_release_preserves_original_behavior(tmp_path):
    graph = sample()
    assert reviewed_graph(tmp_path, graph) == graph


def test_corrupt_or_outside_release_is_rejected(tmp_path):
    publish(tmp_path, sample())
    base = tmp_path / 'research/release_review'
    (base / 'v1/release.json').write_text('{}')
    with pytest.raises(ValueError, match='校验失败'):
        release(tmp_path)
    (base / 'active.json').write_text(json.dumps({'folder': '../../../outside', 'sha256': 'irrelevant'}))
    with pytest.raises(ValueError, match='路径无效'):
        release(tmp_path)


def test_api_exposes_supported_sections_only(tmp_path):
    publish(tmp_path, sample())
    app = FastAPI()
    app.include_router(release_router(tmp_path))
    client = TestClient(app)
    summary = client.get('/api/release-review')
    assert summary.status_code == 200
    assert 'graph_decisions' not in summary.json()
    assert len(client.get('/api/release-review/graph_decisions').json()) == 3
    assert client.get('/api/release-review/ocr_pages').json() == []
    assert client.get('/api/release-review/active.json').status_code == 404
