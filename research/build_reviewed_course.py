"""Build an isolated serving graph from audited records, retaining frozen research indices."""
import asyncio
import json
import shutil

import networkx as nx

from backend.course_demo import folder, WORKSPACE
from backend.release_review import release, reviewed_graph
from research.local_graph_runtime import make_rag
from research.local_reproduction_client_v2 import LocalModelSession
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


async def main():
    state = release(ROOT)
    parent = folder(ROOT)
    target = ROOT / 'data/course_design/reviewed' / state['id']
    active = ROOT / 'data/course_design/reviewed-active.json'
    if (target / 'ready.json').exists():
        write_json(active, {'folder': target.relative_to(ROOT).as_posix(), 'release_id': state['id']})
        return
    inputs = json.loads((ROOT / 'research/release_review' / state['id'] / 'inputs.json').read_text('utf-8'))
    approved = reviewed_graph(ROOT, inputs['graphs']['main40'])
    nodes = {r['id']: r for r in approved['nodes']}
    edges = {tuple(sorted((r['source'], r['target']))): r for r in approved['edges']}
    target.mkdir(parents=True, exist_ok=True)
    for name in ('sources.json', 'lexical.sqlite'):
        shutil.copy2(parent / name, target / name)
    graphdir = target / 'graph' / WORKSPACE
    graphdir.mkdir(parents=True, exist_ok=True)
    for path in (parent / 'graph' / WORKSPACE).glob('*'):
        if path.is_file() and path.name not in ('vdb_entities.json', 'vdb_relationships.json', 'kv_store_llm_response_cache.json'):
            shutil.copy2(path, graphdir / path.name)
    path = graphdir / 'graph_chunk_entity_relation.graphml'
    graph = nx.read_graphml(path)
    graph.remove_nodes_from([key for key in graph if key not in nodes])
    graph.remove_edges_from([(a,b) for a,b in graph.edges if tuple(sorted((a,b))) not in edges])
    for key in graph:
        graph.nodes[key]['description'] = nodes[key]['properties']['description']
    for a,b in graph.edges:
        graph.edges[a,b]['description'] = edges[tuple(sorted((a,b)))]['properties']['description']
        graph.edges[a,b]['keywords'] = '课件原文关联'
    nx.write_graphml(graph, path)
    client = LocalModelSession(target / 'build_inference', caps={'requests':300,'input_tokens':2457600,'output_tokens':0})
    rag = make_rag(target / 'graph', WORKSPACE, client)
    await rag.initialize_storages()
    try:
        for kind in ('entities','relationships'):
            old = json.loads((parent / 'vector_inputs' / (kind+'.json')).read_text('utf-8'))
            kept = {}
            for key,row in old.items():
                if kind == 'entities' and row['entity_name'] in nodes:
                    desc = nodes[row['entity_name']]['properties']['description']
                    kept[key] = {**row, 'content': row['entity_name']+'\n'+desc}
                elif kind == 'relationships':
                    edge = edges.get(tuple(sorted((row['src_id'],row['tgt_id']))))
                    if edge:
                        kept[key] = {**row,'content': row['src_id']+'\n'+row['tgt_id']+'\n'+edge['properties']['description']}
            await getattr(rag,kind+'_vdb').upsert(kept)
            await getattr(rag,kind+'_vdb').index_done_callback()
            print(kind,len(kept),flush=True)
    finally:
        await rag.finalize_storages()
    assert len(graph)==192 and graph.number_of_edges()==54
    write_json(target / 'ready.json', {'id':target.name,'parent':parent.name,'pages':40,
        'entities':len(graph),'relationships':graph.number_of_edges(),'release_id':state['id'],
        'graph_sha256':sha256(path),'completed_at':now(),'usage':client.stats(),'paid_api_requests':0})
    write_json(active, {'folder':target.relative_to(ROOT).as_posix(),'release_id':state['id']})


if __name__ == '__main__':
    asyncio.run(main())
