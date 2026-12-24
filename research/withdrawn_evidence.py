"""Replay a document withdrawal on frozen official LightRAG hybrid retrievals."""
import argparse
import json
from collections import Counter
from pathlib import Path

from research.bc_packing_ablation import PARENT, read
from research.four_domain_evidence_priority import SYSTEM, norm
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_local_study import require_model
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

OUT = Path(__file__).resolve().with_suffix('')
WORK = ROOT / 'data/reproduction_local/withdrawn_evidence'
ARMS = ('stale', 'invalidate', 'placebo', 'other_stale', 'other_invalidate')
SEED = 20261202
CAPS = dict(requests=400, input_tokens=4_000_000, output_tokens=51_200)


def matches(text, case):
    text = ' ' + norm(text) + ' '
    return all(any(' ' + norm(alias) + ' ' in text for alias in alternatives)
               for alternatives in case['required'])


def graph_rows(raw, chunks):
    graph = []
    for kind, prefix in [('entities','E'), ('relationships','R')]:
        for i, row in enumerate(raw[kind][:4]):
            sources = row['source_id'].split('<SEP>')
            docs = sorted({chunks[s]['full_doc_id'] for s in sources})
            title = row['entity_name'] if kind=='entities' else f"{row['src_id']} → {row['tgt_id']}"
            graph.append((dict(id=f'{prefix}{i}', text=title+' — '+row['description']), docs))
    return graph


def prepare():
    bank = read(PARENT/'cases.json')['items']
    catalogs = {d:read(PARENT/d/'graph'/d/'kv_store_text_chunks.json') for d in {q['domain'] for q in bank}}
    records = []
    material = {}
    for q in bank:
        d, target = q['domain'], q['document_id']
        chunks = catalogs[d]
        docs = {v['full_doc_id'] for v in chunks.values()}
        assert {chunks[k]['full_doc_id'] for k in q['gold_chunks']} == {target}
        other = min(docs-{target},key=lambda doc:content_hash([SEED,q['id'],doc]))
        path = PARENT/d/'answers'/q['id']/'hybrid_retrieval.json'
        receipt = read(path)
        assert receipt['status']=='success'
        raw = receipt['data']
        graph = graph_rows(raw,chunks)
        originals = []
        for i, chunk in enumerate(raw['chunks']):
            entry = chunks[chunk['chunk_id']]
            assert entry['content']==chunk['content']
            originals.append((dict(id=f'C{i}',text=entry['content']),entry['full_doc_id'],chunk['chunk_id']))
        contexts, counts = {}, {}
        for arm in ARMS:
            drop = other if arm.startswith('other_') else target
            keep_originals = [row for row,doc,_ in originals if doc!=drop]
            invalid = {row['id'] for row,sources in graph if drop in sources}
            remove = set()
            if arm.endswith('invalidate'):
                remove = invalid
            if arm=='placebo':
                for prefix in ('E','R'):
                    number = sum(k.startswith(prefix) for k in invalid)
                    candidates = [r['id'] for r,_ in graph if r['id'].startswith(prefix)]
                    candidates.sort(key=lambda k:content_hash([SEED,q['id'],k]))
                    remove.update(candidates[:number])
            visible = keep_originals+[row for row,_ in graph if row['id'] not in remove]
            contexts[arm] = visible
            counts[arm] = dict(originals=len(keep_originals),graph=len(visible)-len(keep_originals),
                               removed=sorted(remove),invalid_visible=len(invalid-remove))
        # Conservative eligibility: even literal matches outside the retrieved passages count as alternatives.
        alternate = any(matches(row['content'],q) for row in chunks.values() if row['full_doc_id']!=target)
        eligible = not alternate and not matches(q['question'],q)
        record = dict(id=q['id'],domain=d,document=target,sham_document=other,eligible=eligible,
                      alias_in_other_document=alternate,alias_in_question=matches(q['question'],q),
                      gold_labels=[row['id'] for row,_,cid in originals if cid in q['gold_chunks']],
                      raw_sha256=sha256(path),counts=counts,context_hashes={a:content_hash(v) for a,v in contexts.items()})
        records.append(record)
        material[q['id']] = (q,contexts)
    assert len(records)==len(material)==80 and len({r['document'] for r in records})==16
    spec = dict(parent=PARENT.relative_to(ROOT).as_posix(),bank_sha256=sha256(PARENT/'cases.json'),
                input_hash=content_hash(records),code_sha256=sha256(Path(__file__)),model='qwen3-4b-q4km',
                arms=ARMS,seed=SEED,system=SYSTEM,output_tokens=96,graph_cap='first four entities and four relations in official returned order',
                removal='drop original chunks for designated document; invalidate any derived record touching it; remove same counts by kind at random for placebo',
                primary='rate of matching old reference after true withdrawal on eligible questions; stale minus invalidate',
                eligible='no full alias match in any other indexed domain document chunk or question; refers to this index snapshot only',
                control='other-source deletion; correct reference plus cited surviving annotated original, other_invalidate minus other_stale',
                analysis='document-cluster sign-flip exact two-sided and domain-stratified 10000-draw document bootstrap; exploratory exposed 80 questions; secondary placebo and abstention',
                errors='keep invalid output separate; paired comparisons require both outputs valid; expose counts',
                implementation='reader-boundary simulation on archived retrieval, without changing indexes or reretrieving')
    if (OUT/'protocol.json').exists():
        assert content_hash(read(OUT/'protocol.json')['spec'])==content_hash(spec)
        assert read(OUT/'inputs.json')==records
    else:
        write_json(OUT/'inputs.json',records)
        write_json(OUT/'protocol.json',dict(frozen_at=now(),spec=spec))
    return records, material


def request(q, context):
    labels = [row['id'] for row in context]
    citation = dict(type='array',items=dict(type='string',enum=labels)) if labels else dict(type='array',items=dict(type='string'),maxItems=0)
    schema = dict(type='object',properties=dict(answer=dict(type='string'),citations=citation),
                  required=['answer','citations'],additionalProperties=False)
    messages = [dict(role='system',content=SYSTEM),dict(role='user',content=json.dumps(
        dict(question=q['question'],evidence=context),ensure_ascii=False))]
    return messages,schema


def experiment():
    records,material=prepare()
    require_model(8777,'qwen3-4b-q4km')
    WORK.mkdir(parents=True,exist_ok=True)
    with run_lock(WORK):
        session=LocalModelSession(WORK/'inference',caps=CAPS)
        for i,r in enumerate(records,1):
            q,contexts=material[r['id']]
            for arm in sorted(ARMS,key=lambda a:content_hash([SEED,q['id'],a])):
                path=WORK/'answers'/q['id']/(arm+'.json')
                if path.exists():
                    assert read(path)['context_hash']==r['context_hashes'][arm]
                    continue
                messages,schema=request(q,contexts[arm])
                raw=session.chat(messages,schema=schema,max_tokens=96)
                write_json(path,dict(context_hash=r['context_hashes'][arm],raw=raw))
            if i%10==0:
                print(f'{i}/{len(records)} paired cases',flush=True)
    print(session.stats(),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run'))
    if parser.parse_args().action=='run':
        experiment()
    else:
        rows,_=prepare()
        print(len(rows),Counter(r['eligible'] for r in rows))
