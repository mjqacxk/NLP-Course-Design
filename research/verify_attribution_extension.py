"""Audit the remaining course pairs against raw reader outputs and both blind quality rubrics."""
from collections import Counter
import json
import re

from research.course_attribution_extension import OUT, PRIOR, PARENT, CITE, METHODS, alignment, digest, freeze, load, save
from research.course_retrieval_robustness import paired


def evaluate():
    cfg = freeze()
    rows = load(OUT / 'rows.json')
    bank = {r['id']:r['parts'] for r in load(PARENT/'protocol.json')['cases']}
    retrieval = {r['id']:r['arms'][cfg['arm']] for r in load(PARENT/'retrieval.json')}
    reviews = {name:load(OUT/(name+'_quality.json')) for name in ('primary','second')}
    assert [r['id'] for r in rows] == cfg['ids']
    pool = cfg['historical'] + cfg['discovery'] + cfg['ids']
    assert len(pool) == len(set(pool)) == len(bank) == 70
    assert len({p['page'] for q in pool for p in bank[q]}) == 140
    assert all(set(review)=={str(i) for i in cfg['ids']} for review in reviews.values())
    blind = load(OUT/'blind.json')
    receipt_scores = {}
    for path in (OUT/'score_only_judge').glob('*.json'):
        r = load(path)
        assert path.stem == digest(r['request'])
        payload = json.loads(r['request']['messages'][1]['content'])
        assert set(payload)=={'question','reference','answer'}
        receipt_scores[digest(payload)] = json.loads(r['response']['choices'][0]['message']['content'])['score']
    assert len(blind)==len(receipt_scores)==2*len(rows)
    counts = {judge:{m:Counter() for m in METHODS} for judge in reviews}
    ratings = Counter()
    differences = {judge:[] for judge in reviews}
    for pos,row in enumerate(rows):
        ident = row['id']
        assert row['pages'] == sorted(retrieval[ident],key=lambda p:tuple(map(int,p.split(','))))
        raw = load(OUT/'responses'/row['cache'])
        assert digest(raw['request'])+'.json' == row['cache']
        context = re.split(r'\n\[P[1-4]\] ',raw['request']['messages'][1]['content'])
        assert len(context)==5
        try:
            answer = json.loads(raw['response']['choices'][0]['message']['content'])
        except ValueError:
            answer = {}
        success = {judge:{m:[] for m in METHODS} for judge in reviews}
        for i,(field,part) in enumerate(zip(row['fields'],bank[ident],strict=True)):
            assert (field['question'],field['reference'],field['designated']) == (part['question'],part['answer'],part['page'])
            assert field['answer'] == answer.get(f'a{i+1}','')
            assert field['predicted'] == alignment(field['question'],field['answer'],context[1:])
            payload = dict(question=field['question'],reference=field['reference'],answer=CITE.sub('',field['answer']))
            assert blind[2*pos+i] == dict(id=ident,part=i+1,**payload)
            scores = {j:r[str(ident)][i] for j,r in reviews.items()}
            assert scores['second'] == receipt_scores[digest(payload)] and set(scores.values())<={0,1}
            ratings[scores['primary'],scores['second']] += 1
            for method,labels in field['predicted'].items():
                available = part['page'] in row['pages']
                exact = available and labels == [row['pages'].index(part['page'])+1]
                for judge,correct in scores.items():
                    strict = int(exact and correct)
                    success[judge][method].append(strict)
                    counts[judge][method].update(dict(fields=1,correct=correct,available=int(available),cited=int(bool(labels)),
                         exact=int(exact),strict=strict,wrong_page=int(bool(labels) and not exact),
                         incorrect_answer_cited=int(bool(labels) and not correct)))
        for judge in reviews:
            for method,field_scores in success[judge].items():
                assert len(field_scores)==2
                counts[judge][method]['whole_strict'] += int(all(field_scores))
            differences[judge].append(sum(success[judge]['answer_anchor'])-sum(success[judge]['model']))
    primary_yes = sum(n for (a,b),n in ratings.items() if a)
    second_yes = sum(n for (a,b),n in ratings.items() if b)
    n = sum(ratings.values())
    agree = ratings[1,1]+ratings[0,0]
    expected = (primary_yes*second_yes+(n-primary_yes)*(n-second_yes))/n**2
    summary = dict(questions=len(rows),fields=n,agreement=agree,kappa=(agree/n-expected)/(1-expected),
                   quality_cross={f'{a}/{b}':ratings[a,b] for a in (0,1) for b in (0,1)}, counts=counts, paired={})
    for judge in reviews:
        effect = paired(differences[judge])
        effect.update(mean=effect['mean']/2, ci=[x/2 for x in effect['ci']])
        summary['paired'][judge] = effect
    old,replay = (load(PRIOR/f) for f in ('summary.json','replay.json'))
    summary['pooled_descriptive'] = {m:sum(r[m]['strict'] for r in
                                         (old['counts'],replay['counts'],counts['primary'])) for m in METHODS}
    save(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    evaluate()
