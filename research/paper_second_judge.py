"""Swap a second blinded judge over archived official-LightRAG/naive answer pairs."""
from collections import Counter
import json
from pathlib import Path
import random
import sys
import requests
from research.four_domain_mini import JUDGE_PROMPT, JUDGE_SCHEMA, ORDERS, DOMAINS, read
from research.paper_protocol import content_hash
from research.course_attribution_extension import JUDGE,JUDGE_MODEL
from research.course_split_confirmation import ROOT, save, digest, post

OUT=Path(__file__).with_suffix('')
PARENT=ROOT/read(ROOT/'research/four_domain_mini/results.json')['folder']

def run(parent=PARENT, out=OUT):
    folder=out/'responses';folder.mkdir(parents=True,exist_ok=True)
    items=[]; questions=read(parent/'questions.json')['domains']
    for domain in DOMAINS:
        for q in questions[domain]:
            base=parent/domain/'outcomes'/q['id']
            for order,arms in ORDERS.items():
                answers=[read(base/(m+'.json')) for m in arms]
                old=read(base/(order+'.json'))
                if old['state']=='completed':
                    assert old['answer_hashes']==[content_hash(a) for a in answers]
                if any(a['state']!='completed' for a in answers):
                    items.append((domain,q['id'],order,None,{}))
                    continue
                payload={'question':q['question'],**{f'Answer {i}':a['answer'] for i,a in enumerate(answers,1)}}
                body=dict(model=JUDGE_MODEL,temperature=0,seed=224,max_tokens=320,messages=[
                    dict(role='system',content=JUDGE_PROMPT),dict(role='user',content=json.dumps(payload,ensure_ascii=False))],
                    response_format={'type':'json_schema','json_schema':{'name':'judgment','schema':JUDGE_SCHEMA}})
                items.append((domain,q['id'],order,body,old.get('judgment',{})))
    random.Random(20261202).shuffle(items)
    spec=dict(parent=parent.name,requests=[digest(x[3]) for x in items],comparison='same answers, order, evaluation prompt and four dimensions; second model',primary='Overall agreement after swapping order; unstable and invalid explicitly retained')
    protocol=out/'protocol.json'
    if protocol.exists():assert read(protocol)==spec
    else:save(protocol,spec)
    results={}
    for domain,ident,order,body,old in items:
        new={}
        if body is not None:
            file=folder/(digest(body)+'.json')
            if not file.exists():
                assert requests.get(JUDGE+'/props',timeout=10).json()['model_alias']==JUDGE_MODEL
                save(file,dict(request=body,response=post(JUDGE+'/v1/chat/completions',body)))
            raw=read(file);assert raw['request']==body
            try:new=json.loads(raw['response']['choices'][0]['message']['content'])
            except ValueError:pass
        target=results.setdefault(domain+'/'+ident,{})
        def decode(j,d):
            winner=j.get(d,{}).get('winner')
            return dict(zip(('Answer 1','Answer 2'),ORDERS[order])).get(winner,'tie' if winner=='Tie' else 'invalid')
        target[order]={d:[decode(old,d),decode(new,d)] for d in JUDGE_SCHEMA['properties']}
    dimensions={}
    for d in JUDGE_SCHEMA['properties']:
        table=Counter();votes=[Counter(),Counter()]
        for r in results.values():
            pair=[]
            for j in (0,1):
                a,b=(r[o][d][j] for o in ('AB','BA'))
                v='invalid' if 'invalid' in (a,b) else a if a==b else 'order_sensitive'
                votes[j][v]+=1;pair.append(v)
            table[' / '.join(pair)]+=1
        dimensions[d]=dict(original=votes[0],second=votes[1],cross=table)
    save(out/'summary.json',dict(questions=len(results),calls=sum(x[3] is not None for x in items),dimensions=dimensions))
    save(out/'orders.json',results)
    print(dimensions['Overall'])

if __name__=='__main__':
    if '--extension' in sys.argv:
        from research.four_domain_extension import WORK,OUT as EXT
        run(WORK,EXT/'second_judge')
    else:
        run()
