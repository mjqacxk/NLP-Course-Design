"""Secondary reader check. Answer adequacy is assessed before revealing retrieval arm labels."""
import json
import random
import re

from research.course_split_confirmation import OUT,GEN,MODEL,ROOT,SEED,page,load,save,digest,post,CourseTextIndex,index_folder

ARMS=('joint_dense','split_dense')
RULE='每个子答案按题库与原页核对：核心答案完整且无矛盾记1，否则0。两项均正确且各自标注对应指定页，整题才计为严格通过。'

def generate():
    cfg=load(OUT/'protocol.json')
    retrieval={r['id']:r for r in load(OUT/'retrieval.json')}
    index=CourseTextIndex(index_folder(ROOT,cfg['index']))
    pages={page(r):r['text'] for r in index.sources}
    cache=OUT/'reader';cache.mkdir(exist_ok=True)
    excerpts={}
    def excerpt(k):
        if k not in excerpts:
            ids=post(GEN+'/tokenize',dict(content=pages[k],add_special=False))['tokens']
            excerpts[k]=pages[k] if len(ids)<=480 else post(GEN+'/detokenize',dict(tokens=ids[:480]))['content']
        return excerpts[k]
    rng=random.Random(SEED+1)
    forms=[];keys={}
    for q in cfg['cases']:
        if q['id'] not in cfg['answer_sample']:continue
        arms=list(ARMS);rng.shuffle(arms)
        for m in arms:
            ordered=sorted(retrieval[q['id']]['arms'][m],key=lambda k:tuple(map(int,k.split(','))))
            evidence='\n'.join(f'[P{i}] '+excerpt(k) for i,k in enumerate(ordered,1))
            question='\n'.join(f'（{i}）'+p['question'] for i,p in enumerate(q['parts'],1))
            fields={f'a{i}':{'type':'string'} for i in (1,2)}
            body=dict(model=MODEL,temperature=0,seed=224,max_tokens=240,stream=False,
                chat_template_kwargs={'enable_thinking':False},
                response_format={'type':'json_schema','json_schema':{'name':'answers','schema':{
                    'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}},
                messages=[{'role':'system','content':'按顺序分别简答两个问题；每项末尾用[P1]这样的编号注明直接支持该项的课件。证据不足请说明。'},
                          {'role':'user','content':question+'\n'+evidence}])
            path=cache/(digest(body)+'.json')
            if not path.exists():save(path,dict(request=body,response=post(GEN+'/v1/chat/completions',body)))
            raw=load(path)['response']['choices'][0]['message']['content']
            try:reply=json.loads(raw)
            except ValueError:reply={}
            ident=f'R{rng.getrandbits(48):012x}'
            keys[ident]=dict(arm=m,case=q['id'],cache=path.name)
            forms.append(dict(id=ident,case=q['id'],references=q['parts'],pages=ordered,answers=reply))
    rng.shuffle(forms)
    save(OUT/'answer_forms.json',forms);save(OUT/'answer_key.json',keys)
    save(OUT/'answer_protocol.json',dict(sample=cfg['answer_sample'],rubric=RULE,model=MODEL,output_limit=240,tokens_per_page=480))

def summarize():
    key=load(OUT/'answer_key.json');ratings=load(OUT/'answer_ratings.json')
    counts={m:dict(both_correct=0,both_correct_and_cited=0,correct_fields=0) for m in ARMS}
    forms=load(OUT/'answer_forms.json')
    assert set(key)==set(ratings)=={r['id'] for r in forms}
    for row in forms:
        ident=row['id'];a=counts[key[ident]['arm']];scores=ratings[ident]
        assert len(scores)==2 and all(x in (0,1) for x in scores)
        cited=[]
        for i,f in enumerate(row['references'],1):
            indices=re.findall(r'\[P([1-4])\]',row['answers'].get('a'+str(i),''))
            cited.append({row['pages'][int(n)-1] for n in indices}=={f['page']})
        a['correct_fields']+=sum(scores)
        a['both_correct']+=int(all(scores));a['both_correct_and_cited']+=int(all(scores) and all(cited))
    save(OUT/'answer_summary.json',counts);print(counts)

if __name__=='__main__':
    import sys
    if '--summarize' in sys.argv:summarize()
    else:generate()
