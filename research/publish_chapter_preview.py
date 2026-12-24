"""Export the audited chapter workspace into a read-only UI payload."""

import networkx as nx

from backend.course_text_index import read_json
from research.course_chapter_graph import OUT, WORKSPACE, audit_graph, frozen
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json


def publish():
    target = OUT / read_json(OUT / 'pointer.json')['id']
    _, originals = frozen(target)
    mapping, report = audit_graph(target, originals)
    graph_path = target / 'graph' / WORKSPACE / 'graph_chunk_entity_relation.graphml'
    graph = nx.read_graphml(graph_path)
    snap = sha256(graph_path)

    def provenance(attrs):
        return {'properties': attrs, 'review_status': 'pending', 'missing_chunk_ids': [],
                'sources': [mapping[key] for key in dict.fromkeys(attrs['source_id'].split('<SEP>'))]}

    nodes = [{'id': ident, 'raw_id': ident, 'labels': [ident], **provenance(attrs)}
             for ident, attrs in sorted(graph.nodes(data=True))]
    edges = [{'source': source, 'target': target_id, 'raw_id': f'edge-{i}', **provenance(attrs)}
             for i, (source, target_id, attrs) in enumerate(sorted(graph.edges(data=True)))]
    output = target / 'preview.json'
    write_json(output, {'index_id': target.name, 'snapshot': snap, 'directed': graph.is_directed(),
                        'total_nodes': len(nodes), 'total_edges': len(edges), 'nodes': nodes, 'edges': edges})
    release = {'id': target.name, **report, 'preview_sha256': sha256(output), 'graph_sha256': snap,
               'documents': {row['document_id']: row['document_sha256'] for row in originals}, 'published_at': now()}
    write_json(target / 'preview-release.json', release)
    return release


if __name__ == '__main__':
    print(publish())
