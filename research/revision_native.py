"""Replay a three-project release change through native LightRAG storage and retrieval."""
import asyncio
import json
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import networkx as nx

from research.four_domain_mini import GRAPH_OPTIONS, MiniSession, retrieve
from research.local_graph_runtime import make_rag
from research.reproduction_io import now
from research.revision_sources import OUT, WORK, content_hash, read, sha256, write_json
from research.withdrawn_native_check import provenance


FAMILIES = ('scikit-learn', 'pandas', 'pytest')
NAMESPACE = 'releaseprobe'
FOLDER = WORK / 'native'


def material():
    editions = read(WORK / 'editions.json')
    result = {}
    for family in FAMILIES:
        result[family] = {}
        for stage, edition in editions[family].items():
            docs = edition['documents']
            header = family + ' ' + edition['origin']['version']
            compatibility = [d for d in docs if d['section'] == 'python']
            base = sorted((d for d in docs if d['section'] == 'dependency' and d['key'].startswith('base/')),
                          key=lambda d: (d['key'], d['quote']))
            guide = [d['quote'] for d in docs if d['section'] == 'guide' and len(d['quote'].split()) >= 12
                     and 'http' not in d['quote'] and 'image::' not in d['quote']]
            blocks = [header + '\n' + '\n'.join(d['quote'] for d in compatibility + base[:10]),
                      header + '\n' + '\n\n'.join(guide)[:1500]]
            assert guide and compatibility
            result[family][stage] = dict(id=header.replace(' ', '-'), chunks=blocks)
    return result


async def stage_run(stage, root):
    from lightrag.utils_pipeline import make_custom_chunk_id
    data = material()
    session = MiniSession(FOLDER / 'inference', caps=dict(requests=640, input_tokens=4_000_000, output_tokens=150_000))
    folder = root / stage

    def connect():
        rag = make_rag(folder, NAMESPACE, session)
        for key, value in GRAPH_OPTIONS.items():
            setattr(rag, key, value)
        return rag

    rag = connect()
    await rag.initialize_storages()
    current = 'old' if stage == 'stale' else 'new'
    try:
        for family in FAMILIES:
            if stage == 'incremental':
                result = await rag.adelete_by_doc_id(data[family]['old']['id'])
                if result.status != 'success':
                    raise ValueError(result)
            doc = data[family][current]
            await rag.ainsert_custom_chunks('\n\n'.join(doc['chunks']), doc['chunks'], doc_id=doc['id'])
    finally:
        await rag.finalize_storages()

    persisted = folder / NAMESPACE
    old_ids = {make_custom_chunk_id(d['old']['id'], s) for d in data.values() for s in d['old']['chunks']}
    expected = {make_custom_chunk_id(d[current]['id'], s): s for d in data.values() for s in d[current]['chunks']}
    stored = read(persisted / 'kv_store_text_chunks.json')
    vectors = {r['__id__'] for r in read(persisted / 'vdb_chunks.json')['data']}
    graph = nx.read_graphml(persisted / 'graph_chunk_entity_relation.graphml')
    graph_ids = {i for rec in [*graph.nodes.values(), *(d for _, _, d in graph.edges(data=True))]
                 for i in rec.get('source_id', '').split('<SEP>') if i}
    assert {k: v['content'] for k, v in stored.items()} == expected and vectors == set(expected)
    qs = [q for q in read(WORK / 'bank.json') if q['family'] in FAMILIES]
    rag = connect()
    await rag.initialize_storages()
    rows = []
    try:
        for q in qs:
            raw = await retrieve(rag, q['question'], 'hybrid')
            refs = provenance(raw)
            rows.append(dict(id=q['id'], status=raw.get('status'), **refs,
                             old_refs=sorted(old_ids.intersection(refs['chunks'] + refs['graph']))))
    finally:
        await rag.finalize_storages()
    write_json(FOLDER / (stage + '.json'), dict(queries=rows, chunks=sorted(stored), graph_refs=sorted(graph_ids),
               unresolved_graph_refs=sorted(graph_ids - set(expected)), entities=len(graph), edges=graph.number_of_edges()))


def run():
    from research.evaluate_withdrawal import verify_receipts
    FOLDER.mkdir(parents=True, exist_ok=True)
    protocol = dict(families=FAMILIES, materials=content_hash(material()), bank=sha256(WORK / 'bank.json'),
                    native_version=version('lightrag-hku'), code=sha256(Path(__file__)),
                    design='One document and two excerpts per release; Python and first 10 base dependencies sorted by name, first 1500 characters of eligible guide prose. A shared three-project graph; old, native delete+insert, independent all-new rebuild. Reload each and run the same 15 frozen questions in hybrid mode. Endpoints are retrieval provenance, not answer accuracy.')
    spec_path = OUT / 'native_protocol.json'
    if spec_path.exists():
        assert read(spec_path)['spec'] == json.loads(json.dumps(protocol))
    else:
        write_json(spec_path, dict(spec=protocol, frozen_at=now()))
    with TemporaryDirectory(prefix='revision-', dir=FOLDER) as folder:
        root = Path(folder)
        for stage in ('stale', 'incremental', 'rebuild'):
            if stage == 'incremental':
                shutil.copytree(root / 'stale', root / stage)
            subprocess.run([sys.executable, '-X', 'utf8', '-m', 'research.revision_native', stage, folder], check=True)
    verify_receipts(FOLDER / 'inference')
    results = {a: read(FOLDER / (a + '.json')) for a in ('stale', 'incremental', 'rebuild')}
    partial, full = (results[a] for a in ('incremental', 'rebuild'))
    assert partial['chunks'] == full['chunks'] and not set(partial['chunks']).intersection(results['stale']['chunks'])
    summary = {a: dict(queries=len(v['queries']), successful=sum(r['status'] == 'success' for r in v['queries']),
                       with_old_references=sum(bool(r['old_refs']) for r in v['queries']),
                       nonempty=sum(bool(r['chunks'] or r['graph']) for r in v['queries']),
                       unresolved_graph_refs=len(v['unresolved_graph_refs']), chunks=len(v['chunks']),
                       entities=v['entities'], edges=v['edges']) for a, v in results.items()}
    pairs = list(zip(partial['queries'], full['queries'], strict=True))
    assert all(a['id'] == b['id'] for a, b in pairs)
    write_json(OUT / 'native.json', dict(arms=summary, families=FAMILIES, version=protocol['native_version'],
               same_chunk_order=sum(a['chunks'] == b['chunks'] for a, b in pairs),
               same_graph_sources=sum(a['graph'] == b['graph'] for a, b in pairs)))


if __name__ == '__main__':
    if len(sys.argv) == 1:
        run()
    else:
        asyncio.run(stage_run(sys.argv[1], Path(sys.argv[2])))
