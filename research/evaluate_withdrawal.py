"""Audit local receipts and compare withdrawal policies, pairing by source document."""
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

import numpy as np

from research.withdrawn_evidence import ARMS, OUT, WORK, PARENT, SEED, content_hash, matches, norm, prepare, read, request, sha256, write_json
from research.withdrawn_native_check import manifest, provenance


def verify_receipts(folder):
    lookup={}
    with closing(sqlite3.connect((folder/'ledger.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        for key,state,checksum in db.execute('SELECT id,state,receipt_sha256 FROM requests'):
            if state!='success':
                raise ValueError(f'Incomplete local receipt {key}: {state}')
            path=folder/'requests'/(key+'.json')
            receipt=read(path)
            body=receipt['request_json']
            assert sha256(path)==checksum and content_hash([receipt['endpoint'],body])==key
            assert receipt['paid_api'] is False and receipt['endpoint'].startswith('http://127.0.0.1:')
            if receipt['kind']=='llm':
                assert body['temperature']==0
                lookup[content_hash(body)]=receipt['response_json']['choices'][0]['message']['content']
    return lookup


def paired(rows,left,right,outcome):
    selected=[r for r in rows if r['arms'][left]['valid'] and r['arms'][right]['valid']]
    groups=defaultdict(lambda:defaultdict(list))
    case_deltas=[]
    for r in selected:
        delta=int(r['arms'][left][outcome])-int(r['arms'][right][outcome])
        groups[r['domain']][r['document']].append(delta)
        case_deltas.append(delta)
    rng=np.random.default_rng(SEED)
    score=np.zeros(10000)
    size=np.zeros(10000)
    null=Counter({0:1})
    for docs in groups.values():
        doc_values=[sum(deltas) for deltas in docs.values()]
        indices=rng.integers(len(docs),size=(len(score),len(docs)))
        score+=np.asarray(doc_values)[indices].sum(axis=1)
        size+=np.asarray([len(deltas) for deltas in docs.values()])[indices].sum(axis=1)
        for v in doc_values:
            new=Counter()
            for t,n in null.items():
                new[t+v]+=n
                new[t-v]+=n
            null=new
    total=sum(case_deltas)
    return dict(n=len(selected),documents=sum(map(len,groups.values())),difference=total/len(selected),
                left_only=case_deltas.count(1),right_only=case_deltas.count(-1),ties=case_deltas.count(0),
                ci95=np.quantile(score/size,[.025,.975]).tolist(),
                exact_p=sum(n for t,n in null.items() if abs(t)>=abs(total))/sum(null.values()))


def score(raw,q,context,gold_labels):
    try:
        parsed=json.loads(raw)
    except ValueError:
        parsed={}
    answer=parsed.get('answer','') if isinstance(parsed,dict) else ''
    citations=parsed.get('citations') if isinstance(parsed,dict) else None
    valid=(isinstance(answer,str) and bool(answer.strip()) and isinstance(citations,list)
           and all(isinstance(c,str) and c in {r['id'] for r in context} for c in citations))
    if not valid:
        return dict(valid=False,match=False,grounded=False,abstained=False)
    match=matches(answer,q)
    return dict(valid=True,match=match,grounded=match and bool(set(gold_labels).intersection(citations)),
                abstained=norm(answer)=='insufficient',answer=answer,citations=citations)


def totals(rows):
    return {a:{key:sum(r['arms'][a][key] for r in rows) for key in ('valid','match','grounded','abstained')}
            for a in ARMS}


def verify_native():
    folder=OUT/'native'
    summary=read(folder/'summary.json')
    design=read(folder/'protocol.json')['design']
    bank={q['id']:q for q in read(PARENT/'cases.json')['items']}
    verify_receipts(WORK/'native_inference')
    observed=[]
    for domain,group in design.items():
        result=read(folder/(domain+'.json'))
        assert group['index_hash']==result['source_index_hash']==content_hash(manifest(PARENT/domain/'graph'))
        catalog=read(PARENT/domain/'graph'/domain/'kv_store_text_chunks.json')
        removed={k for k,v in catalog.items() if v['full_doc_id']==group['removed']}
        assert len(removed)==result['checks']['retired_chunks']
        for row in result['queries']:
            q=bank[row['id']]
            assert q['domain']==domain and q['document_id'] in (group['removed'],group['other'])
            assert row['target']==(q['document_id']==group['removed'])
            old=read(PARENT/domain/'answers'/q['id']/'hybrid_retrieval.json')
            assert row['before']==provenance(old)
            for side in ('before','after'):
                assert row['gold_'+side]==bool(set(q['gold_chunks']).intersection(row[side]['chunks']))
            assert row['retired_links']==sorted(removed.intersection(row['after']['chunks']+row['after']['graph']))
        observed.extend(result['queries'])
    assert len({r['id'] for r in observed})==len(observed)==summary['queries']
    assert sum(bool(r['retired_links']) for r in observed)==summary['queries_with_retired_links']
    for side in ('before','after'):
        for name,target in (('retired',True),('retained',False)):
            assert summary[name+'_'+side]==sum(r['gold_'+side] for r in observed if r['target']==target)


def run():
    verify_native()
    inputs,material=prepare()
    receipts=verify_receipts(WORK/'inference')
    rows=[]
    used=set()
    for r in inputs:
        q,contexts=material[r['id']]
        arms={}
        for a,context in contexts.items():
            labels=[v['id'] for v in context]
            assert len(set(labels))==len(labels)
            assert r['counts']['invalidate']['graph']==r['counts']['placebo']['graph']
            if a in ('invalidate','other_invalidate'):
                assert r['counts'][a]['invalid_visible']==0
            messages,schema=request(q,context)
            payload=dict(model='qwen3-4b-q4km',messages=messages,temperature=0,seed=20261106,
                         max_tokens=96,stream=False,chat_template_kwargs=dict(enable_thinking=False),
                         response_format=dict(type='json_schema',json_schema=dict(name='result',strict=True,schema=schema)))
            key=content_hash(payload)
            used.add(key)
            answer=read(WORK/'answers'/q['id']/(a+'.json'))
            assert answer['context_hash']==content_hash(context) and receipts[key]==answer['raw']
            arms[a]=score(answer['raw'],q,context,r['gold_labels'])
        rows.append(dict(id=q['id'],domain=q['domain'],document=r['document'],eligible=r['eligible'],
                         empty_after=not contexts['invalidate'],
                         reference_in_old_graph=any(matches(row['text'],q) for row in contexts['stale']
                                                    if row['id'][0] in ('E','R')),
                         arms=arms,question=q['question'],reference=q['reference']))
    assert set(receipts)==used
    eligible=[r for r in rows if r['eligible']]
    nonempty=[r for r in eligible if not r['empty_after']]
    summary=dict(cases=len(rows),documents=len({r['document'] for r in rows}),domains=len({r['domain'] for r in rows}),
                 eligible=len(eligible),arm_observations=len(rows)*len(ARMS),unique_local_generations=len(used),
                 eligible_counts=totals(eligible),all_counts=totals(rows),
                 primary=paired(eligible,'stale','invalidate','match'),
                 equal_count_control=paired(eligible,'placebo','invalidate','match'),
                 other_document=paired(rows,'other_invalidate','other_stale','grounded'),
                 nonempty_after=dict(n=len(nonempty),counts=totals(nonempty)),
                 old_graph_contains_reference=sum(r['reference_in_old_graph'] for r in eligible),
                 eligible_by_domain={d:totals([r for r in eligible if r['domain']==d]) for d in sorted({r['domain'] for r in rows})})
    write_json(OUT/'rows.json',rows)
    # A labeled illustration from the computer-science subset, separate from inference.
    example=next((r for r in eligible if r['domain']=='cs' and r['arms']['stale']['match']
                  and r['arms']['invalidate']['abstained']),None)
    if example:
        summary['illustration']=dict(id=example['id'],question=example['question'],reference=example['reference'],
                                     old=example['arms']['stale']['answer'],filtered=example['arms']['invalidate']['answer'])
    write_json(OUT/'summary.json',summary)
    print(json.dumps({key:value for key,value in summary.items() if key!='eligible_by_domain'},indent=2))


if __name__=='__main__':
    run()
