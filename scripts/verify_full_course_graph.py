"""Exercise the published course graph through its actual HTTP interface."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import zipfile

import httpx
import networkx as nx

from backend.atomic_io import write_json
from backend.store import now


def verify(base_url, output):
    checks = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append({'name': name, 'passed': True})
    with httpx.Client(base_url=base_url, timeout=30, trust_env=False) as client:
        def get(path, **params):
            response = client.get(path, params=params)
            response.raise_for_status()
            return response.json()
        status = get('/api/course-graph/status')
        check('published_12_lectures', status['available'] and len(status['chapters']) == 12)
        m = status['metrics']
        check('all_physical_and_text_pages', m['physical_pages'] == 891 and m['scanned_text_pages'] == 890)
        overview = get('/api/course-graph')
        check('curriculum_overview', sum(n['kind'] == 'chapter' for n in overview['nodes']) == 12)
        for chapter in range(1, 13):
            data = get('/api/course-graph', chapter=chapter, view='concepts')
            concepts = [n for n in data['nodes'] if n['kind'] == 'concept']
            edges = [e for e in data['edges'] if e['kind'] == 'semantic']
            check(f'chapter_{chapter}_source_bound', len(concepts) >= 8 and len(edges) >= 3 and
                  all(chapter in n['properties']['chapter_ids'] for n in concepts) and
                  all(e['sources'] and all(s['name'].startswith(f'lec{chapter} ') for s in e['sources']) for e in edges))
        for alias, ident in [('LSTM', 'lstm'), ('长短时记忆网络', 'lstm'), ('BERT', 'bert'), ('词素', 'morpheme')]:
            data = get('/api/course-graph', label=alias)
            check('alias_' + alias, any(n['id'] == ident for n in data['nodes']))
        check('no_result_query', not get('/api/course-graph', label='不存在的课程概念abcxyz')['nodes'])
        path = get('/api/course-graph/path', source='RNN', target='LSTM')
        check('semantic_path_only', path['semantic_only'] and len(path['edges']) > 0 and
              all(e['kind'] == 'semantic' and e['sources'] for e in path['edges']))
        check('invalid_chapter_rejected', client.get('/api/course-graph', params={'chapter': 13}).status_code == 422)
        coverage = get('/api/course-graph/coverage')
        check('page_ledger', len(coverage['text_pages']) == 890 and len(coverage['physical_pages']) == 891)
        exported = {}
        for format in ('json', 'graphml', 'nodes.csv', 'relations.csv', 'zip'):
            response = client.get('/api/course-graph/export/' + format)
            response.raise_for_status()
            exported[format] = response.content
            check('export_' + format, len(response.content) > 100)
        graph = json.loads(exported['json'])
        check('release_counts_match', len(graph['nodes']) == m['concepts'] and len(graph['edges']) == m['semantic_relations'])
        check('agent_adjudicated_relations', all(e['review_status'] == 'agent_reviewed' for e in graph['edges']))
        keys = [(e['source'], e['predicate'], e['target']) for e in graph['edges']]
        check('known_curriculum_facts', all(key in keys for key in [('lstm', 'mitigates', 'vanishing'),
             ('bert', 'has_task', 'mlm'), ('transformer', 'uses', 'self-attention')]))
        network = nx.parse_graphml(exported['graphml'].decode('utf-8'))
        check('graphml_layer_counts', sum(a['kind'] == 'concept' for _, a in network.nodes(data=True)) == m['concepts'] and
              sum(a['relation_kind'] == 'semantic' for _, _, a in network.edges(data=True)) == m['semantic_relations'])
        with zipfile.ZipFile(io.BytesIO(exported['zip'])) as archive:
            manifest = json.loads(archive.read('bundle-manifest.json'))
            check('zip_manifest_integrity', all(hashlib.sha256(archive.read(name)).hexdigest() == sha for name, sha in manifest['files'].items()))
        sample = get('/api/course-graph', label='LSTM')
        source = next(s for n in sample['nodes'] if n['id'] == 'lstm' for s in n['sources'])
        pdf = client.get('/api/documents/' + source['document_id'] + '/file')
        check('original_pdf_sha256', pdf.status_code == 200 and hashlib.sha256(pdf.content).hexdigest() == source['document_sha256'])
        html = client.get('/')
        check('frontend_assets', html.status_code == 200 and all(client.get(url).status_code == 200 for url in
              re.findall(r'(?:src|href)="(/assets/[^\"]+)"', html.text)))
    result = {'passed': True, 'graph_id': status['id'], 'metrics': m, 'checks': checks,
              'base_url': base_url, 'at': now(), 'model_requests': 0,
              'scope': 'HTTP functional acceptance; not an independent semantic accuracy evaluation'}
    write_json(output, result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8768')
    parser.add_argument('--output', type=Path, default=Path('data/acceptance/full-course-graph/live-verification.json'))
    args = parser.parse_args()
    result = verify(args.url, args.output)
    print(json.dumps({'passed': result['passed'], 'graph_id': result['graph_id'], 'checks': len(result['checks'])}))
