"""Check the frozen run and quantify where page retrieval and cited answers diverge."""
from collections import Counter
import csv
import json
import re
from research.course_graph_transfer36.study import OUT, METHODS, cases, digest, load, save

def run():
    context=load(OUT/'contexts.json')
    protocol=load(OUT/'protocol.json')
    rows=load(OUT/'predictions.json')
    assert digest(cases())==protocol['dataset_sha256'] and digest(protocol)==context['protocol']
    assert len(rows)==36 and len(set(r['question'] for r in rows))==36
    observed=load(OUT/'summary.json'); audit={}; used=set()
    for m in METHODS:
        count=Counter(); secondary=Counter()
        for r,ctx in zip(rows,context['rows'],strict=True):
            assert all(r[k]==v for k,v in ctx.items())
            rr=r['results'][m]; pages=r['arms'][m]; used.add(rr['cache'])
            assert len(set(pages))==4
            raw=load(OUT/'responses'/rr['cache'])
            assert rr['cache']==digest(raw['request'])+'.json'
            expected='\n'.join(f'[P{i}] '+context['text'][k] for i,k in enumerate(pages,1))
            assert raw['request']['messages'][1]['content']==r['question']+'\n'+expected
            choice=raw['response']['choices'][0]
            assert rr['finish']==choice['finish_reason']
            try: body=json.loads(choice['message']['content'])
            except ValueError:body={}
            assert body==rr['answers']
            match=[]; cited=[]; missing=[]; count['questions']+=1
            count['all_pages']+=all(f['page'] in pages for f in r['facts'])
            for i,f in enumerate(r['facts'],1):
                a=body.get(f'a{i}','')
                refs=re.findall(r'\[P([1-4])\]',a)
                ok=bool(re.search(f['pattern'],re.sub(r'\[P\d+\]|\s','',a).casefold(),re.I))
                match.append(ok); cited.append(f['page'] in [pages[int(v)-1] for v in refs]);missing.append(not refs)
            count['all_match']+=all(match); count['all_match_and_cite']+=all(match) and all(cited)
            if not body:secondary['unparseable']+=1
            elif all(match) and not all(cited):
                secondary['match_but_citation_missing' if any(missing) else 'match_but_different_page']+=1
        assert dict(count)==observed['all'][m]
        audit[m]=dict(secondary)
    key=load(OUT/'blind_key.json')
    for f in ['rater1.csv','rater2.csv']:
        with (OUT/f).open(encoding='utf-8-sig',newline='') as fh:
            form=list(csv.DictReader(fh))
        assert len(key)==len(form)==36 and set(key)=={r['id'] for r in form}
        for r in form:
            qid,m=key[r['id']]; q=next(q for q in rows if q['id']==qid)
            content=load(OUT/'responses'/q['results'][m]['cache'])['response']['choices'][0]['message']['content']
            assert r['answer']==content and r['question']==q['question']
    summary=dict(rows=36,conditions=108,unique_generations=len(used),diagnostics=audit)
    save(OUT/'verification.json',summary); print(summary)
if __name__=='__main__':run()
