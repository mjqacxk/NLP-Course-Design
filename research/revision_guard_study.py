"""Hold out entire publishers to test a release-field citation check motivated by revision errors."""
from contextlib import closing
from pathlib import Path

from packaging.version import Version

from research.evaluate_revision import decode, judge, receipt_key, verify_receipts
from research.local_reproduction_client_v2 import LocalModelSession
from research.reproduction_io import now
from research.revision_bank import GUIDES, edition
from research.revision_citation_check import check
from research.revision_experiment import build, format_messages
from research.revision_metrics import clustered
from research.revision_sources import OUT, WORK, candidates, content_hash, read, sha256, write_json


def gold(docs, key, fact):
    label = 'Requires-Dist: ' + fact[1]
    hits = [d['id'] for d in docs if d['section']=='dependency' and d['key']=='/'.join(key) and d['quote']==label]
    assert hits
    return [dict(value=fact[0], citations=hits)]


def freeze():
    main = {q['family'] for q in read(WORK / 'bank.json')}
    assert main == set(GUIDES)
    state, bank = {}, []
    inventory = read(WORK / 'acquisition.json')
    for theme, family, old, new in candidates():
        if family in main or inventory[family] != 'ok':
            continue
        _, _, past = edition(family, old)
        current, _, facts = edition(family, new)
        docs = current['documents']
        state[family] = docs
        def choose(pool):
            return min(pool, key=lambda k: content_hash(['study-holdout-v1', family, k])) if pool else None
        def no_bound(key):
            return not any(d['section']=='dependency' and d['key']=='/'.join(key) and '>=' in d['quote'].split(';')[0] for d in docs)
        changed = [k for k in facts if k in past and Version(facts[k][0]) != Version(past[k][0])]
        positive = choose(changed) or choose(list(facts))
        retired = [k for k in past if k not in facts and no_bound(k)]
        # Use a real subject occurring in another group as a hard negative if no declaration was retired.
        misplaced = [('base', k[1]) for k in facts if k[0]!='base' and no_bound(('base', k[1]))]
        unbounded = [tuple(d['key'].split('/',1)) for d in docs
                     if d['section']=='dependency' and d['key'].startswith('base/') and no_bound(('base', d['key'].split('/')[1]))]
        negative = choose(retired) or choose(misplaced) or choose(unbounded)
        for kind, key in [('positive',positive), ('absent',negative)]:
            if key is None:
                continue
            group, name = key
            scope = 'unconditional base requirements' if group=='base' else f'requirements conditional only on the "{group}" extra'
            bank.append(dict(id=f'{family}/{kind}',family=family,theme=theme,kind=kind,
                    reason=('updated' if key in changed else 'present') if kind=='positive' else
                           ('retired' if key in retired else 'other_group' if key in misplaced else 'unbounded'),
                    question=f'For {family}, what explicit inclusive minimum (>=) is specified for {name} in the {scope}?',
                    old=[], new=gold(docs,key,facts[key]) if kind=='positive' else [],
                    release=current['origin']['version'], source=current['origin']['page'], sha256=current['origin']['metadata_sha256']))
    spec = dict(bank=content_hash(bank), corpus=content_hash(state), version=1,
            study_sha256=sha256(Path(__file__)), checker_sha256=sha256(Path(__file__).with_name('revision_citation_check.py')),
            protocol='Use all remaining successful source pairs from the original acquisition inventory, no shared projects with the main 120 questions. Per project select one bound and one absent scoped bound when available. Prefer changed and retired fields, otherwise an existing fact, wrong scope or unbounded field. Hash selects among eligible candidates. Same local reader, top-four retrieval, deterministic checker sees only question, model output and cited original text. Retain fixed main scores. Separate rejection/strict positive, conditional on source availability, cluster by project.')
    path = OUT/'guard_protocol.json'
    if path.exists():
        assert spec == read(path)['spec'] and bank == read(WORK/'guard_bank.json')
    else:
        write_json(WORK/'guard_bank.json', bank)
        write_json(path,dict(spec=spec,frozen_at=now()))
    return state, bank


def evaluate(questions, observations):
    rows = []
    for q in questions:
        response, quotes = observations[q['id']]
        checked = check(q['question'], response, quotes)
        row = {k:q[k] for k in ('id','kind','family','theme')}
        row.update(baseline=judge(dict(new=q['new'],old=q['old'],response=response))['strict'],
                   checked=judge(dict(new=q['new'],old=q['old'],response=checked))['strict'],
                   original=response, after=checked)
        rows.append(row)
    def group(items):
        diffs = [int(r['checked'])-int(r['baseline']) for r in items]
        return dict(n=len(items), baseline=sum(r['baseline'] for r in items), checked=sum(r['checked'] for r in items),
                    paired=clustered(items,diffs), helped=diffs.count(1), hurt=diffs.count(-1))
    return rows, {kind:group([r for r in rows if r['kind']==kind]) for kind in sorted({r['kind'] for r in rows})}


def run():
    state, qs = freeze()
    session = LocalModelSession(WORK/'guard_inference',caps=dict(requests=48,input_tokens=400_000,output_tokens=6000))
    texts = {d['id']:d for docs in state.values() for d in docs}
    outputs, used = {}, {}
    with closing(build(state)) as index:
        for q in qs:
            ids=index.retrieve(q['question'],q['family'])
            msgs,schema=format_messages(q,[texts[k] for k in ids])
            raw=session.chat(msgs,schema=schema,max_tokens=112)
            used[receipt_key(msgs,schema,112)]=raw
            outputs[q['id']]=(decode(raw,ids),{k:texts[k]['quote'] for k in ids})
    assert used==verify_receipts(WORK/'guard_inference')
    rows, groups = evaluate(qs,outputs)
    write_json(WORK/'guard_heldout_cases.json',rows)
    bank = {q['id']:q for q in read(WORK/'bank.json')}
    forms = read(WORK/'blind_scores.json')
    original_docs={d['id']:d['quote'] for stages in read(WORK/'editions.json').values() for v in stages.values() for d in v['documents']}
    original_q, original_outputs = [], {}
    for r in read(WORK/'graded.json'):
        q=bank[r['id']]
        a=r['arms']['incremental']
        original_q.append(dict(q,kind='changed' if q['kind'].startswith('change') else q['kind']))
        original_outputs[q['id']]=(forms[a['form']]['response'],{k:original_docs[k] for k in a['retrieved']})
    exploratory, replay_groups=evaluate(original_q,original_outputs)
    write_json(WORK/'guard_main_cases.json',exploratory)
    write_json(OUT/'guard_summary.json',dict(heldout_questions=len(qs),families=len({q['family'] for q in qs}),
              requests=len(used),heldout=groups,discovery_replay=replay_groups,
              negative_types={kind:sum(q['reason']==kind for q in qs) for kind in ('retired','other_group','unbounded')},
              score_sha256=sha256(WORK/'guard_heldout_cases.json')))
    print(groups, flush=True)


if __name__=='__main__':
    run()
