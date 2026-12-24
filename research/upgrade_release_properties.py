"""Publish property-bound review as a new version; retain the original release."""
import copy
import json
from pathlib import Path

from backend.release_review import digest, graph_item, release
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def main():
    state = release(ROOT)
    if state.get('schema_version') == 2:
        return
    base = ROOT / 'research/release_review'
    old = base / state['id']
    inputs = json.loads((old / 'inputs.json').read_text('utf-8'))
    state = copy.deepcopy(state)
    for graph in inputs['graphs'].values():
        for kind, rows in [('entity', graph['nodes']), ('relation', graph['edges'])]:
            for row in rows:
                state['graph_decisions'][digest(graph_item(kind, row))]['properties_sha256'] = digest(row.get('properties', {}))
    state.update(schema_version=2, parent_release=state['id'], published_at=now())
    state['id'] = digest({'parent': state['parent_release'], 'decisions': state['graph_decisions']})[:24]
    target = base / state['id']
    target.mkdir(parents=True, exist_ok=True)
    (target / 'inputs.json').write_bytes((old / 'inputs.json').read_bytes())
    write_json(target / 'release.json', state)
    write_json(base / 'active.json', {'folder': state['id'], 'sha256': sha256(target / 'release.json')})
    print(state['id'])


if __name__ == '__main__':
    main()
