"""Apply the unchanged rule to earlier, disjoint split-reader responses and their saved ratings."""
import json
import re
from collections import Counter
from research.course_answer_attribution import METHODS, OUT, PARENT, alignment, load, save, digest
from research.evaluate_course_attribution import evaluate


def replay():
    evaluate()
    keys=load(PARENT/'answer_key.json')
    quality=load(PARENT/'answer_ratings.json')
    fresh=load(OUT/'rows.json')
    excluded={r['id'] for r in fresh}
    excluded_pages={f['designated'] for r in fresh for f in r['fields']}
    counts={m:Counter() for m in METHODS}
    records=[]
    for form in load(PARENT/'answer_forms.json'):
        assignment=keys[form['id']]
        if assignment['arm']!='split_dense':
            continue
        assert form['case'] not in excluded
        raw=load(PARENT/'reader'/assignment['cache'])
        assert digest(raw['request'])+'.json'==assignment['cache']
        passages=re.split(r'\n\[P[1-4]\] ',raw['request']['messages'][1]['content'])[1:]
        assert len(passages)==4
        for i,ref in enumerate(form['references']):
            assert ref['page'] not in excluded_pages
            correct=quality[form['id']][i]
            text=form['answers'].get('a'+str(i+1),'')
            choices=alignment(ref['question'],text,passages)
            for m in METHODS:
                cited=choices[m]
                hit=ref['page'] in form['pages'] and cited==[form['pages'].index(ref['page'])+1]
                stat=counts[m]
                stat['fields']+=1;stat['strict']+=int(correct and hit)
                stat['with_citation']+=int(bool(cited))
                stat['cited_wrong_page']+=int(bool(cited) and not hit)
                stat['incorrect_answer_cited']+=int(bool(cited) and not correct)
            records.append(dict(case=form['case'],field=i+1,correct=correct,pages=form['pages'],designated=ref['page'],choices=choices))
    assert len(records)==24
    save(OUT/'replay.json',dict(n=12,counts=counts,fields=records))
    print(json.dumps(counts,ensure_ascii=False))
if __name__=='__main__':replay()
