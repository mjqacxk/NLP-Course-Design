"""Replay the real LightRAG deletion and reload on disposable copies in four domains."""
import asyncio
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil

import networkx as nx

from research.four_domain_mini import retrieve, require_model
from research.local_graph_runtime import make_rag
from research.withdrawn_evidence import OUT, WORK, PARENT, SEED, LocalModelSession, content_hash, read, sha256, write_json


def manifest(folder):
    return {p.relative_to(folder).as_posix():sha256(p) for p in folder.rglob('*') if p.is_file()}


def provenance(raw):
    data=raw.get('data',{})
    chunks=[r['chunk_id'] for r in data.get('chunks',[])]
    graph=[s for k in ('entities','relationships') for r in data.get(k,[]) for s in r['source_id'].split('<SEP>')]
    return dict(chunks=chunks,graph=sorted(set(graph)))


async def probe(session,domain,questions,removed,other):
    original=PARENT/domain/'graph'
    fingerprint=manifest(original)
    source=read(original/domain/'kv_store_text_chunks.json')
    retired={k for k,v in source.items() if v['full_doc_id']==removed}
    retained=set(source)-retired
    with TemporaryDirectory(prefix='native-replay-',dir=WORK) as temporary:
        copied=Path(temporary)/'graph'
        shutil.copytree(original,copied)
        assert manifest(copied)==fingerprint
        rag=make_rag(copied,domain,session)
        await rag.initialize_storages()
        try:
            result=await rag.adelete_by_doc_id(removed)
        finally:
            await rag.finalize_storages()
        if result.status!='success':
            raise RuntimeError(f'Deletion on temporary {domain} copy: {result.status} {result.message}')
        chunk_store=read(copied/domain/'kv_store_text_chunks.json')
        status=read(copied/domain/'kv_store_doc_status.json')
        full_docs=read(copied/domain/'kv_store_full_docs.json')
        vectors={r['__id__'] for r in read(copied/domain/'vdb_chunks.json')['data']}
        graph=nx.read_graphml(copied/domain/'graph_chunk_entity_relation.graphml')
        graph_refs={s for r in [*graph.nodes.values(),*(r for _,_,r in graph.edges(data=True))]
                    for s in r.get('source_id','').split('<SEP>') if s}
        checks=dict(retired_chunks=len(retired),removed_text=len(retired-set(chunk_store)),
                    retained_text=len(retained & set(chunk_store)),expected_retained=len(retained),
                    retired_in_vectors=sorted(retired & vectors),retired_graph_refs=sorted(retired & graph_refs),
                    retired_status=removed in status,retired_document=removed in full_docs,
                    unresolved_graph_refs=sorted(graph_refs-set(chunk_store)))
        reopened=make_rag(copied,domain,session)
        await reopened.initialize_storages()
        rows=[]
        try:
            for q in questions:
                before=read(PARENT/domain/'answers'/q['id']/'hybrid_retrieval.json')
                after=await retrieve(reopened,q['question'],'hybrid')
                a,b=provenance(before),provenance(after)
                gold=set(q['gold_chunks'])
                rows.append(dict(id=q['id'],target=q['document_id']==removed,status=after['status'],
                                 before=a,after=b,retired_links=sorted(retired & set(b['chunks']+b['graph'])),
                                 gold_before=bool(gold.intersection(a['chunks'])),gold_after=bool(gold.intersection(b['chunks']))))
        finally:
            await reopened.finalize_storages()
    assert fingerprint==manifest(original)
    return dict(removed=removed,other=other,source_index_hash=content_hash(fingerprint),status=result.status,
                checks=checks,queries=rows)


async def run():
    require_model(8777,'qwen3-4b-q4km')
    require_model(8779,'bge-m3-fp16-local')
    bank=read(PARENT/'cases.json')['items']
    design={}
    for domain in sorted({r['domain'] for r in bank}):
        docs=sorted({r['document_id'] for r in bank if r['domain']==domain},
                    key=lambda d:content_hash([SEED,'native deletion',d]))
        design[domain]=dict(removed=docs[0],other=docs[1],index_hash=content_hash(manifest(PARENT/domain/'graph')))
    spec=dict(design=design,version=version('lightrag-hku'),code_sha256=sha256(Path(__file__)),
              comparison='one hash-selected document removed per disposable domain copy; five target and five retained-document questions each; reload then official hybrid retrieval',
              question_bank=sha256(PARENT/'cases.json'),measures='remaining deleted chunk IDs, graph provenance, retained document original-chunk retrieval before and after')
    folder=OUT/'native'
    if (folder/'protocol.json').exists():
        assert spec==read(folder/'protocol.json')
    else:
        write_json(folder/'protocol.json',spec)
    session=LocalModelSession(WORK/'native_inference',caps=dict(requests=480,input_tokens=4_000_000,output_tokens=160_000))
    domains={}
    for domain,settings in design.items():
        removed,other=settings['removed'],settings['other']
        qs=[r for r in bank if r['document_id'] in (removed,other)]
        path=folder/(domain+'.json')
        if not path.exists():
            write_json(path,await probe(session,domain,qs,removed,other))
        domains[domain]=read(path)
    all_rows=[r for d in domains.values() for r in d['queries']]
    assert len(all_rows)==40 and len({r['id'] for r in all_rows})==40
    summary=dict(domains=len(domains),queries=len(all_rows),version=spec['version'],
                 successful_queries=sum(r['status']=='success' for r in all_rows),
                 queries_with_retired_links=sum(bool(r['retired_links']) for r in all_rows),
                 removed_text=sum(d['checks']['removed_text'] for d in domains.values()),
                 expected_removed=sum(d['checks']['retired_chunks'] for d in domains.values()),
                 retained_text=sum(d['checks']['retained_text'] for d in domains.values()),
                 expected_retained=sum(d['checks']['expected_retained'] for d in domains.values()),
                 indices_with_retired_refs=sum(bool(d['checks']['retired_in_vectors'] or d['checks']['retired_graph_refs']
                     or d['checks']['retired_status'] or d['checks']['retired_document']) for d in domains.values()),
                 retained_before=sum(r['gold_before'] for r in all_rows if not r['target']),
                 retained_after=sum(r['gold_after'] for r in all_rows if not r['target']),
                 retired_before=sum(r['gold_before'] for r in all_rows if r['target']),
                 retired_after=sum(r['gold_after'] for r in all_rows if r['target']))
    write_json(folder/'summary.json',summary)
    print(summary)


if __name__=='__main__':
    asyncio.run(run())
