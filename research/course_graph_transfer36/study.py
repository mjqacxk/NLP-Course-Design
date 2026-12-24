"""Local paired course retrieval experiment. All writes stay in this study directory."""
import argparse
import collections
import csv
import hashlib
import json
import random
import re
from pathlib import Path

import requests
from backend.course_graph import CourseGraphService
from backend.course_text_index import CourseTextIndex, index_folder
from research.course_graph_retrieval_pilot import graph_pages

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
GEN = 'http://127.0.0.1:8777'
EMB = 'http://127.0.0.1:8779'
METHODS = ('text','graph','oracle')
MODEL = 'qwen3-4b-q4km'
def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def save(p,v):
    tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=1),encoding='utf8')
    tmp.replace(p)
def digest(v):
    return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def post(url,payload):
    r=requests.post(url,json=payload,timeout=180)
    r.raise_for_status()
    return r.json()
def cases():
    result=[]
    for row in (OUT/'questions.txt').read_text(encoding='utf-8-sig').splitlines():
        if not row or row.startswith('#'):continue
        ident,question,rest=row.split('|',2)
        facts=[]
        for part in rest.split('||'):
            page,pattern=part.split(';',1)
            facts.append(dict(page=page,pattern=pattern))
        lects={v['page'].split(',')[0] for v in facts}
        group='single' if len(facts)==1 else 'within' if len(lects)==1 else 'cross'
        result.append(dict(id=ident,question=question,facts=facts,group=group))
    assert collections.Counter(r['group'] for r in result)==dict(single=12,within=12,cross=12)
    return result

def prepare():
    idx=load(ROOT/'data/course_text/active.json')['id']
    index=CourseTextIndex(index_folder(ROOT,idx))
    gid=load(ROOT/'data/course_graph/active.json')['id']
    folder=ROOT/'data/course_graph/releases'/gid
    assert load(folder/'ready.json')['text_index_id']==idx
    graph=load(folder/'graph.json')
    pages={r['chunk_id']:r for r in index.sources}
    def page(r):
        return f"{CourseGraphService.chapter_of(r['name'])},{r['page_start']}"
    catalog={page(r):r for r in pages.values()}
    cached={}
    def passage(k):
        if k not in cached:
            content=catalog[k]['text']
            ids=post(GEN+'/tokenize',dict(content=content,add_special=False))['tokens']
            cached[k]=content if len(ids)<=480 else post(GEN+'/detokenize',dict(tokens=ids[:480]))['content']
        return cached[k]
    qs=cases()
    protocol=dict(dataset_sha256=digest(qs),text_index=idx,graph_index=gid,pages=4,tokens_per_page=480,
                  model=MODEL,max_output_tokens=160,seed=224,temperature=0,
                  primary='all designated gold pages retrieved in four pages; oracle positive control',
                  secondary='all answer fields match preregistered regexes and cite designated page IDs; proxy only',
                  blind_sample_seed=225,blind_sample_per_stratum=4,
                  corpus='newly phrased questions built from existing course evidence; reused facts; multi-page items are composite')
    pp=OUT/'protocol.json'
    if pp.exists():assert load(pp)==protocol
    else:save(pp,protocol)
    rows=[]
    for q in qs:
        v=post(EMB+'/v1/embeddings',dict(input=q['question'],model='bge-m3-fp16-local'))['data'][0]['embedding']
        dense=[page(r) for r in index.search(v,limit=12)]
        add=[page(r) for r in graph_pages(q['question'],graph,pages)]
        refs=[f['page'] for f in q['facts']]
        arms={'text':dense,'graph':dense[:2]+add+dense[2:],'oracle':refs+dense}
        lists={m:list(dict.fromkeys(v))[:4] for m,v in arms.items()}
        for v in lists.values():v.sort(key=lambda k:tuple(map(int,k.split(','))));assert len(v)==4
        rows.append(dict(**q,arms=lists))
        for v in lists.values():
            for k in v:passage(k)
    save(OUT/'contexts.json',dict(rows=rows,text=cached,protocol=digest(protocol)))
def generate():
    data=load(OUT/'contexts.json')
    assert data['protocol']==digest(load(OUT/'protocol.json'))
    assert digest(cases())==load(OUT/'protocol.json')['dataset_sha256']
    assert requests.get(GEN+'/props',timeout=10).json()['model_alias']==MODEL
    items=[(q,m) for q in data['rows'] for m in METHODS]
    random.Random(224).shuffle(items)
    cache=OUT/'responses';cache.mkdir(exist_ok=True)
    for q,m in items:
        pages=q['arms'][m]
        evidence='\n'.join(f'[P{i}] '+data['text'][k] for i,k in enumerate(pages,1))
        fields={f'a{i}':{'type':'string'} for i in range(1,len(q['facts'])+1)}
        schema={'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}
        body=dict(model=MODEL,temperature=0,seed=224,max_tokens=160,stream=False,
                  chat_template_kwargs={'enable_thinking':False},
                  response_format={'type':'json_schema','json_schema':{'name':'answers','schema':schema}},
                  messages=[{'role':'system','content':'按题目顺序用中文简短回答。每项最多30字，末尾附直接支持它的一处或多处页码如[P2]。资料不足写证据不足。'},
                            {'role':'user','content':q['question']+'\n'+evidence}])
        path=cache/(digest(body)+'.json')
        if not path.exists():save(path,dict(request=body,response=post(GEN+'/v1/chat/completions',body)))
        choice=load(path)['response']['choices'][0]
        try:reply=json.loads(choice['message']['content'])
        except (TypeError,ValueError):reply={}
        result=dict(answers=reply,cache=path.name,finish=choice['finish_reason'])
        q.setdefault('results',{})[m]=result
    save(OUT/'predictions.json',data['rows'])
def summarize():
    rows=load(OUT/'predictions.json')
    summary={}
    for group in ('single','within','cross','all'):
        summary[group]={}
        for m in METHODS:
            counts=collections.Counter()
            for q in rows:
                if group not in (q['group'],'all'):continue
                counts['questions']+=1
                pp=q['arms'][m];passed=[];matched=[]
                for i,f in enumerate(q['facts'],1):
                    a=q['results'][m]['answers'].get('a'+str(i),'')
                    indices=[int(x)-1 for x in re.findall(r'\[P([1-4])\]',a)]
                    text=re.sub(r'\[P\d+\]|\s','',a).casefold()
                    ok=bool(re.search(f['pattern'],text,re.I))
                    passed.append(ok and f['page'] in [pp[j] for j in indices]);matched.append(ok)
                counts['all_pages']+=all(f['page'] in pp for f in q['facts'])
                counts['all_match']+=all(matched)
                counts['all_match_and_cite']+=all(passed)
            summary[group][m]=dict(counts)
    save(OUT/'summary.json',summary)
    rng=random.Random(225);forms=[];key={}
    texts=load(OUT/'contexts.json')['text']
    for group in ('single','within','cross'):
        for q in rng.sample([q for q in rows if q['group']==group],4):
            for m in METHODS:
                ident=f'R{rng.getrandbits(48):012x}'
                cached=load(OUT/'responses'/q['results'][m]['cache'])
                answer=cached['response']['choices'][0]['message']['content']
                forms.append(dict(id=ident,question=q['question'],answer=answer,
                                  pages='\n'.join(f'[P{i}] {texts[k]}' for i,k in enumerate(q['arms'][m],1)),
                                  completeness='',support='',note=''))
                key[ident]=[q['id'],m]
    rng.shuffle(forms)
    for name in ('rater1','rater2'):
        path=OUT/(name+'.csv')
        if path.exists():
            with path.open(encoding='utf-8-sig',newline='') as f:
                existing=list(csv.DictReader(f))
            if any(r[k].strip() for r in existing for k in ('completeness','support','note')):
                continue
        with path.open('w',encoding='utf-8-sig',newline='') as w:
            writer=csv.DictWriter(w,fieldnames=forms[0]);writer.writeheader();writer.writerows(forms)
    save(OUT/'blind_key.json',key)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':
    if not (OUT/'contexts.json').exists():prepare()
    generate()
    summarize()
