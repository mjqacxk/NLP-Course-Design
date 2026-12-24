"""Recompute all three attribution conditions from the raw local reader requests."""
import json
import math
import re
from collections import Counter
from research.course_answer_attribution import OUT, PARENT, METHODS, CITE, alignment, freeze, load, save, digest


def evaluate():
    cfg=freeze()
    rows=load(OUT/'rows.json')
    ratings=load(OUT/'answer_quality.json')
    assert [r['id'] for r in rows]==cfg['ids']
    assert set(ratings)=={str(r['id']) for r in rows}
    counts={m:Counter() for m in METHODS}
    differences=[]
    examples=[]
    bank={q['id']:q['parts'] for q in load(PARENT/'protocol.json')['cases']}
    retrieval={q['id']:q['arms'][cfg['arm']] for q in load(PARENT/'retrieval.json')}

    for r in rows:
        assert len(r['fields'])==2 and list(r['pages'])==sorted(retrieval[r['id']],key=lambda k:tuple(map(int,k.split(','))))
        stored=load(OUT/'responses'/r['cache'])
        assert digest(stored['request'])+'.json'==r['cache']
        text=stored['request']['messages'][1]['content']
        context=re.split(r'\n\[P[1-4]\] ',text)
        assert len(context)==5
        try:reply=json.loads(stored['response']['choices'][0]['message']['content'])
        except ValueError:reply={}
        correct=ratings[str(r['id'])]
        assert len(correct)==2 and set(correct)<=set((0,1))
        pairs={m:[] for m in METHODS}
        for i,f in enumerate(r['fields']):
            part=bank[r['id']][i]
            assert (part['question'],part['answer'],part['page'])==(f['question'],f['reference'],f['designated'])
            assert f['answer']==reply.get('a'+str(i+1),'')
            assert f['predicted']==alignment(f['question'],f['answer'],context[1:])
            if f['predicted']['model']!=f['predicted']['answer_anchor']:
                examples.append(dict(case=r['id'],question=f['question'],answer=f['answer'],correct=correct[i],
                    designated=f['designated'],pages=r['pages'],before=f['predicted']['model'],
                    after=f['predicted']['answer_anchor'],passages=context[1:]))
            for m in METHODS:
                labels=f['predicted'][m]
                exact=f['designated'] in r['pages'] and labels==[r['pages'].index(f['designated'])+1]
                supported=bool(exact and correct[i])
                pairs[m].append(int(supported))
                c=counts[m]
                c['fields']+=1;c['answered_correctly']+=correct[i]
                c['with_citation']+=int(bool(labels));c['right_page']+=int(exact)
                c['strict']+=int(supported)
                c['cited_wrong_page']+=int(bool(labels) and not exact)
                c['incorrect_answer_cited']+=int(bool(labels) and not correct[i])
                c['reference_available']+=int(f['designated'] in r['pages'])
        for m in METHODS:counts[m]['whole_strict']+=int(all(pairs[m]))
        differences.append(sum(pairs['answer_anchor'])-sum(pairs['model']))
    wins=sum(d>0 for d in differences);losses=sum(d<0 for d in differences)
    n=wins+losses
    # Cluster paired randomization (two subanswers share the same model context).
    distribution=Counter({0:1})
    for delta in (abs(d) for d in differences if d):
        nxt=Counter()
        for t,c in distribution.items():nxt[t+delta]+=c;nxt[t-delta]+=c
        distribution=nxt
    p=sum(c for t,c in distribution.items() if abs(t)>=abs(sum(differences)))/2**n
    summary=dict(n=len(rows),counts=counts,wins=wins,losses=losses,ties=len(rows)-n,paired_p=p)
    save(OUT/'examples.json',examples)
    save(OUT/'summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':evaluate()
