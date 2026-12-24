"""Local attribution experiment: reacquire citations without rewriting the answer."""
import collections
import hashlib
import json
import math
from pathlib import Path
import random
import re
import unicodedata

from backend.text_baseline import tokens
from research.course_split_confirmation import OUT as PARENT, ROOT, GEN, MODEL, page, load, save, digest, post, CourseTextIndex, index_folder

OUT = Path(__file__).with_suffix('')
SEED = 20261202
CITE = re.compile(r'\[P(\d+)\]')
METHODS = ('model','question_only','answer_anchor')
RULE = ('Primary: correct answer AND exactly the designated page, counted per subanswer. '
        'Report paired changes by question, wrong attributions, coverage, and question-only baseline. '
        'Correctness uses the frozen bank and the specified course page; one AI reviewer, blind to attribution. '
        'Accept equivalent wording, require all requested parts and no material contradiction; echoes/refusals score 0.')


def norm(text):
    return re.sub(r'\s+', '',unicodedata.normalize('NFKC',text).lower())


def features(text):
    return {w for w in tokens(text) if len(w)>1 or w.isdigit()}


def alignment(question, answer, pages):
    """Input only the subquestion, unchanged reader output and four visible passages."""
    original=sorted(set(int(n) for n in CITE.findall(answer)))
    body=CITE.sub('',answer).strip()
    if (not body or norm(body).rstrip('？?。')==norm(question).rstrip('？?。')
            or body.endswith(('？','?')) or re.search('证据不足|资料不足|无法确定|无法回答',body)):
        return dict(model=original,question_only=[],answer_anchor=[])
    page_terms=[features(p) for p in pages]
    q,a=features(question),features(body)
    extra=a-q
    def weighted_overlap(terms,target):
        weights={t: math.log(5/(1+sum(t in pt for pt in page_terms))) for t in terms}
        return sum(v for t,v in weights.items() if t in target)/max(.001,sum(weights.values()))
    qs=[weighted_overlap(q,t) for t in page_terms]
    unique=[weighted_overlap(extra,t) for t in page_terms]
    combined=[v+.8*u for v,u in zip(qs,unique)]
    best=max(range(4),key=combined.__getitem__)
    runner=sorted(combined,reverse=True)[1]
    # Propose a single replacement only when the answer adds discriminating evidence.
    candidate=([best+1] if unique[best]>=.08 and combined[best]-runner>=.1 else original)
    return dict(model=original,question_only=[qs.index(max(qs))+1] if max(qs)>0 else original,
                answer_anchor=candidate)


def freeze():
    cfg=load(PARENT/'protocol.json')
    ids=[q['id'] for q in cfg['cases'] if q['id'] not in cfg['answer_sample']]
    sample=sorted(random.Random(SEED).sample(ids,30))
    protocol=dict(seed=SEED,ids=sample,excluded=cfg['answer_sample'],index=cfg['index'],arm='split_dense',
                  reader=MODEL,output_tokens=240,page_token_cap=480,rule=RULE,methods=list(METHODS),
                  retrieval_sha256=digest(load(PARENT/'retrieval.json')),bank_sha256=digest(cfg),
                  method_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if (OUT/'protocol.json').exists():assert load(OUT/'protocol.json')==protocol
    else:save(OUT/'protocol.json',protocol)
    return protocol


def generate():
    cfg=freeze()
    bank=load(PARENT/'protocol.json')['cases']
    retrieved={r['id']:r['arms'][cfg['arm']] for r in load(PARENT/'retrieval.json')}
    index=CourseTextIndex(index_folder(ROOT,cfg['index']))
    catalog={page(r):r['text'] for r in index.sources}
    template=load(next(iter(sorted((PARENT/'reader').glob('*.json')))))['request']
    assert template['model']==MODEL and template['max_tokens']==cfg['output_tokens']
    cache=OUT/'responses';cache.mkdir(exist_ok=True)
    excerpts={}; rows=[]
    for q in bank:
        if q['id'] not in cfg['ids']:continue
        keys=sorted(retrieved[q['id']],key=lambda k:tuple(map(int,k.split(','))))
        for k in keys:
            if k in excerpts:continue
            ids=post(GEN+'/tokenize',dict(content=catalog[k],add_special=False))['tokens']
            excerpts[k]=catalog[k] if len(ids)<=480 else post(GEN+'/detokenize',dict(tokens=ids[:480]))['content']
        evidence='\n'.join(f'[P{i}] '+excerpts[k] for i,k in enumerate(keys,1))
        question='\n'.join(f'（{i}）'+p['question'] for i,p in enumerate(q['parts'],1))
        body={**template,'messages':[template['messages'][0],dict(role='user',content=question+'\n'+evidence)]}
        file=cache/(digest(body)+'.json')
        if not file.exists():save(file,dict(request=body,response=post(GEN+'/v1/chat/completions',body)))
        raw=load(file)['response']['choices'][0]['message']['content']
        try:reply=json.loads(raw)
        except ValueError:reply={}
        fields=[]
        for i,p in enumerate(q['parts'],1):
            answer=reply.get(f'a{i}','')
            fields.append(dict(question=p['question'],reference=p['answer'],designated=p['page'],
                               answer=answer,predicted=alignment(p['question'],answer,[excerpts[k] for k in keys])))
        rows.append(dict(id=q['id'],pages=keys,fields=fields,cache=file.name))
        save(OUT/'rows.json',rows)
    print('Generated',len(rows),'paired questions',flush=True)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    generate()
