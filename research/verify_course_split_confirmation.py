"""Recheck the frozen sample, page budgets, paired outcomes and local reader outputs."""
import hashlib
from research.course_split_confirmation import OUT, load, cases, digest
from research.course_split_reader import summarize

def verify():
    cfg=load(OUT/'protocol.json')
    rows=load(OUT/'retrieval.json')
    parts={q['id']:q['parts'] for q in cfg['cases']}
    pages=[p['page'] for pair in parts.values() for p in pair]
    excludes={f['page'] for q in cases() for f in q['facts']}
    assert len(set(pages))==len(pages)==140 and set(pages).isdisjoint(excludes)
    assert len(rows)==len(parts)==70 and set(parts)=={r['id'] for r in rows}
    assert cfg['implementation']==hashlib.sha256(OUT.with_suffix('.py').read_bytes()).hexdigest()
    for r in rows:
        gold={p['page'] for p in parts[r['id']]}
        assert len({p.split(',')[0] for p in gold})==2
        for m,v in r['arms'].items():
            assert len(v)==len(set(v))==4 and len(gold.intersection(v))==r['hits'][m]
    summary=load(OUT/'summary.json')
    for m in cfg['arms']:
        assert sum(r['hits'][m]==2 for r in rows)==summary['both'][m]
        assert sum(r['hits'][m] for r in rows)==summary['individual'][m]
    key=load(OUT/'answer_key.json');forms=load(OUT/'answer_forms.json')
    assert len(forms)==len(key)==24
    expected={(i,m) for i in cfg['answer_sample'] for m in ('joint_dense','split_dense')}
    assert expected=={(v['case'],v['arm']) for v in key.values()}
    for form in forms:
        assignment=key[form['id']]
        item=next(r for r in rows if r['id']==form['case'])
        assert set(form['pages'])==set(item['arms'][assignment['arm']])
        record=load(OUT/'reader'/assignment['cache'])
        assert assignment['cache']==digest(record['request'])+'.json'
        assert record['request']['max_tokens']==240
        import json
        assert json.loads(record['response']['choices'][0]['message']['content'])==form['answers']
    before=load(OUT/'answer_summary.json');summarize()
    assert before==load(OUT/'answer_summary.json')
    print('Verified 70 pairs, 350 ranked page lists and 24 reader conditions.')

if __name__=='__main__':
    verify()
