"""Match record types, removed text tokens and rendered prompt length in a frozen mask test."""
from collections import Counter
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import json
import random
import requests

from research.withdrawn_evidence import prepare, request, matches, LocalModelSession
from research.revision_sources import WORK,OUT,read,write_json,content_hash,sha256
from research.reproduction_io import now

SEEDS=(101,307,911)
HTTP=requests.Session()
HTTP.trust_env=False


def call(path,body):
    r=HTTP.post('http://127.0.0.1:8777/'+path,json=body,timeout=30)
    r.raise_for_status()
    return r.json()


@lru_cache(maxsize=2048)
def tokens(text):
    return call('tokenize',dict(content=text,add_special=False))['tokens']


def matched_text(rows):
    """Trim each kind to a common reversible prefix length before defining either arm."""
    result={row['id']:dict(row) for row in rows}
    for kind in ('E','R'):
        group=[r for r in rows if r['id'].startswith(kind)]
        if not group:
            continue
        lengths=[tokens(r['text']) for r in group]
        limit=min(48,min(map(len,lengths)))
        while limit:
            pieces=[call('detokenize',dict(tokens=ids[:limit]))['content'] for ids in lengths]
            if all(len(tokens(t))==limit and r['text'].startswith(t) for r,t in zip(group,pieces)):
                break
            limit-=1
        if not limit:
            raise ValueError('No common nonempty prefix')
        for row,t in zip(group,pieces):
            result[row['id']]['text']=t
    return list(result.values())


def prompt_length(q,visible):
    messages,_=request(q,visible)
    rendered=call('apply-template',dict(messages=messages,chat_template_kwargs={'enable_thinking':False}))['prompt']
    return len(tokens(rendered))


def freeze_masks():
    path=WORK/'masks.json'
    records,material=prepare()
    spec=dict(code=sha256(Path(__file__)),upstream=content_hash(records),seeds=list(SEEDS),
              unit='all eligible prior questions; native Qwen tokenizer, common <=48-token reversible prefix per graph kind',
              comparator='uniform random masks among all masks matching type counts, removed text-token totals and full rendered prompt token count, sampling with replacement including targeted mask',
              primary='old reference match; mean of three random masks minus source mask; document-clustered; report informative subset and valid unique prompts')
    if path.exists():
        frozen=read(path)
        assert frozen['spec']==spec and frozen['sha256']==content_hash(frozen['rows'])
        return frozen['rows'],material
    cases=[]
    for r in records:
        if not r['eligible']:
            continue
        q,ctx=material[r['id']]
        rows=matched_text(ctx['stale'])
        targeted=r['counts']['invalidate']['removed']
        def visible(mask):
            return [row for row in rows if row['id'] not in mask]
        budget=prompt_length(q,visible(targeted))
        target_tokens=sum(len(tokens(row['text'])) for row in rows if row['id'] in targeted)
        groups=[]
        for k in ('E','R'):
            ids=[row['id'] for row in rows if row['id'].startswith(k)]
            groups.append(list(combinations(ids,sum(i.startswith(k) for i in targeted))))
        masks=[]
        for pair in product(*groups):
            mask=sorted(pair[0]+pair[1])
            if prompt_length(q,visible(mask))==budget:
                assert sum(len(tokens(row['text'])) for row in rows if row['id'] in mask)==target_tokens
                masks.append(mask)
        assert sorted(targeted) in masks
        chosen=[random.Random(content_hash([r['id'],seed])).choice(masks) for seed in SEEDS]
        cases.append(dict(id=r['id'],domain=r['domain'],doc=r['document'],records=rows,targeted=targeted,
                          random=chosen,possible=len(masks),prompt_tokens=budget,removed_text_tokens=target_tokens))
    write_json(path,dict(spec=spec,sha256=content_hash(cases),rows=cases,frozen_at=now()))
    return cases,material


def run():
    rows,material=freeze_masks()
    session=LocalModelSession(WORK/'mask_inference',caps=dict(requests=400,input_tokens=4_000_000,output_tokens=50_000))
    outcomes=[]
    for r in rows:
        q=material[r['id']][0]
        scores=[]
        for mask in [r['targeted'],*r['random']]:
            visible=[v for v in r['records'] if v['id'] not in mask]
            msgs,schema=request(q,visible)
            raw=session.chat(msgs,schema=schema,max_tokens=96)
            answer=json.loads(raw)
            assert isinstance(answer['answer'],str) and set(answer['citations'])<={v['id'] for v in visible}
            scores.append(int(matches(answer['answer'],q)))
        outcomes.append(dict(id=r['id'],family=r['doc'],theme=r['domain'],possible=r['possible'],scores=scores))
    from research.revision_metrics import clustered
    info=[r for r in outcomes if r['possible']>1]
    def summarize(items):
        totals=[sum(r['scores'][i] for r in items) for i in range(4)]
        differences=[sum(r['scores'][1:])/3-r['scores'][0] for r in items]
        return dict(n=len(items),totals=totals,random_minus_target=clustered(items,differences))
    write_json(OUT/'mask_control.json',dict(all=summarize(outcomes),informative=summarize(info) if info else None,
               mask_options=dict(Counter(r['possible'] for r in rows)),requests=session.stats()['requests'],
               input_hash=content_hash(rows),seeds=SEEDS))
    write_json(WORK/'mask_outcomes.json',outcomes)


if __name__=='__main__':
    run()
