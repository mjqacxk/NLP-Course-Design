"""Blind deterministic scoring of release answers, source provenance and local inference receipts."""
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from packaging.version import Version
from research.evaluate_withdrawal import verify_receipts
from research.revision_bank import bank
from research.revision_experiment import ARMS, format_messages
from research.revision_metrics import clustered
from research.revision_sources import OUT, WORK, content_hash, read, sha256, write_json
from research.withdrawn_evidence import matches, prepare as withdrawal_inputs, request as withdrawal_request


def normalized(value):
    text = unicodedata.normalize('NFKC', value).strip().strip('`*\'"“”‘’').strip()
    number = re.fullmatch(r'(?:>=\s*)?(\d+(?:\.\d+)*)', text)
    if number:
        return Version(number[1])
    return ' '.join(text.casefold().rstrip('/').split())


def decode(raw, ids):
    try:
        obj = json.loads(raw)
        if not isinstance(obj, dict) or set(obj) != {'items'} or not isinstance(obj['items'], list) or len(obj['items']) > 2:
            return None
        items = []
        labels = {f'P{i}': key for i, key in enumerate(ids, 1)}
        for part in obj['items']:
            if (not isinstance(part, dict) or set(part) != {'value', 'source'} or not isinstance(part['value'], str)
                    or not part['value'].strip() or not isinstance(part['source'], str) or part['source'] not in labels):
                return None
            items.append(dict(value=part['value'], citation=labels[part['source']]))
        return items
    except (ValueError, TypeError):
        return None


def excerpt(text, value, limit=220):
    if len(text) <= limit:
        return text
    position = text.casefold().find(value.casefold())
    start = max(0, min(len(text) - limit, position - 70))
    return ('…' if start else '') + text[start:start+limit] + ('…' if start+limit < len(text) else '')


def judge(form):
    items = form['response']
    new = form['new']
    old = form['old']
    content = (items is not None and len(items) == len(new) and
               all(normalized(a['value']) == normalized(g['value']) for a, g in zip(items, new)))
    distinct = items is not None and len({x['citation'] for x in items}) == len(items)
    strict = content and distinct and all(a['citation'] in g['citations'] for a, g in zip(items, new))
    grounded = strict or (content and distinct and len(new) == len(old)
                          and all(normalized(a['value']) == normalized(g['value']) and a['citation'] in g['citations']
                                  for a, g in zip(items, old)))
    return dict(valid=items is not None, answer=content, strict=strict, grounded=grounded)


def receipt_key(msgs, schema, limit):
    return content_hash(dict(model='qwen3-4b-q4km', messages=msgs, temperature=0, seed=20261106,
            max_tokens=limit, stream=False, chat_template_kwargs=dict(enable_thinking=False),
            response_format=dict(type='json_schema', json_schema=dict(name='result', strict=True, schema=schema))))


def verify_masks():
    receipts = verify_receipts(WORK / 'mask_inference')
    frozen = read(WORK / 'masks.json')
    assert content_hash(frozen['rows']) == frozen['sha256']
    assert frozen['spec']['code'] == sha256(Path(__file__).with_name('revision_mask_control.py'))
    _, bank_data = withdrawal_inputs()
    outcomes = {r['id']: r for r in read(WORK / 'mask_outcomes.json')}
    used = set()
    for r in frozen['rows']:
        q = bank_data[r['id']][0]
        scores = []
        for mask in [r['targeted'], *r['random']]:
            visible = [v for v in r['records'] if v['id'] not in mask]
            msgs, schema = withdrawal_request(q, visible)
            key = receipt_key(msgs, schema, 96)
            raw = json.loads(receipts[key])
            assert set(raw['citations']) <= {v['id'] for v in visible}
            scores.append(int(matches(raw['answer'], q)))
            used.add(key)
        assert outcomes[r['id']]['scores'] == scores
    result = read(OUT / 'mask_control.json')
    assert used == set(receipts) and len(used) == result['requests']
    for section, rows in [('all', list(outcomes.values())), ('informative', [r for r in outcomes.values() if r['possible'] > 1])]:
        counts = [sum(r['scores'][i] for r in rows) for i in range(4)]
        delta = clustered(rows, [sum(r['scores'][1:]) / 3 - r['scores'][0] for r in rows])
        assert result[section] == dict(n=len(rows), totals=counts, random_minus_target=delta)


def verify_native_replay():
    from lightrag.utils_pipeline import make_custom_chunk_id
    from research.revision_native import FAMILIES, FOLDER, material
    sources = material()
    spec = read(OUT / 'native_protocol.json')['spec']
    assert spec['materials'] == content_hash(sources) and spec['bank'] == sha256(WORK / 'bank.json')
    assert spec['code'] == sha256(Path(__file__).with_name('revision_native.py'))
    verify_receipts(FOLDER / 'inference')
    summary = read(OUT / 'native.json')
    qids = {q['id'] for q in read(WORK / 'bank.json') if q['family'] in FAMILIES}
    ids = {era: {make_custom_chunk_id(v[era]['id'], text) for v in sources.values() for text in v[era]['chunks']}
           for era in ('old', 'new')}
    assert len(qids) == 15 and not ids['old'].intersection(ids['new'])
    raw = {arm: read(FOLDER / (arm + '.json')) for arm in ARMS}
    for arm, stage in raw.items():
        expected = ids['old' if arm == 'stale' else 'new']
        assert set(stage['chunks']) == expected
        assert stage['unresolved_graph_refs'] == sorted(set(stage['graph_refs']) - expected)
        queries = stage['queries']
        assert len(queries) == len(qids) and {r['id'] for r in queries} == qids
        for r in queries:
            assert r['old_refs'] == sorted(ids['old'].intersection(r['chunks'] + r['graph']))
        assert summary['arms'][arm] == dict(queries=len(queries), successful=sum(r['status']=='success' for r in queries),
                with_old_references=sum(bool(r['old_refs']) for r in queries),
                nonempty=sum(bool(r['chunks'] or r['graph']) for r in queries), chunks=len(expected),
                unresolved_graph_refs=len(stage['unresolved_graph_refs']), entities=stage['entities'], edges=stage['edges'])
    pairs = list(zip(raw['incremental']['queries'], raw['rebuild']['queries'], strict=True))
    assert all(a['id'] == b['id'] for a,b in pairs)
    assert summary['same_chunk_order'] == sum(a['chunks'] == b['chunks'] for a,b in pairs)
    assert summary['same_graph_sources'] == sum(a['graph'] == b['graph'] for a,b in pairs)
    owners = {make_custom_chunk_id(v['new']['id'], text): name for name,v in sources.items() for text in v['new']['chunks']}
    differences = []
    for a,b in pairs:
        if a['graph'] == b['graph']:
            continue
        target = a['id'].split('/')[0]
        added = [owners.get(k) for k in sorted(set(a['graph']) - set(b['graph']))]
        absent = [owners.get(k) for k in sorted(set(b['graph']) - set(a['graph']))]
        differences.append(dict(id=a['id'], incremental_only=added, rebuild_only=absent,
                                all_from_other_current_projects=all(v and v!=target for v in added+absent)))
    return differences


def read_results():
    editions, qs = bank()
    spec = read(OUT / 'protocol.json')['spec']
    assert spec['code_sha256'] == sha256(Path(__file__).with_name('revision_experiment.py'))
    assert spec['bank'] == content_hash(qs) and spec['editions'] == content_hash(editions)
    assert editions == read(WORK / 'editions.json') and qs == read(WORK / 'bank.json')
    registry = {r['family']: r for r in read(OUT / 'sources.json')}
    for family, versions in editions.items():
        for era, data in versions.items():
            assert registry[family][era] == data['origin']
    docs = {d['id']: d for v in editions.values() for edition in v.values() for d in edition['documents']}
    questions = {q['id']: q for q in qs}
    receipts = verify_receipts(WORK / 'reader')
    used = set()
    forms = {}
    rows = []
    for run in read(WORK / 'rankings.json'):
        q = questions[run['id']]
        assert run['arms']['incremental'] == run['arms']['rebuild']
        row = {k: run[k] for k in ('id', 'family', 'kind', 'theme')}
        row['arms'] = {}
        for arm in ARMS:
            ids = run['arms'][arm]
            era = 'old' if arm == 'stale' else 'new'
            assert 0 < len(ids) <= spec['evidence_budget'] and len(ids) == len(set(ids))
            assert all(docs[k]['family'] == q['family'] and docs[k]['version'] == registry[q['family']][era]['version'] for k in ids)
            msgs, schema = format_messages(q, [docs[k] for k in ids])
            key = content_hash([msgs, schema])
            receipt = receipt_key(msgs, schema, 112)
            answer = read(WORK / 'answers' / (key + '.json'))
            assert answer['input_hash'] == key and receipts[receipt] == answer['raw']
            used.add(receipt)
            form = dict(response=decode(answer['raw'], ids), old=q['old'], new=q['new'])
            blind = content_hash(form)
            forms[blind] = form
            row['arms'][arm] = dict(form=blind, retrieved=ids,
                    all_current_support=bool(q['new']) and all(set(ids).intersection(g['citations']) for g in q['new']))
        rows.append(row)
    assert set(receipts) == used and len(set(r['id'] for r in rows)) == len(rows) == len(qs)
    scores = {key: judge(forms[key]) for key in sorted(forms)}
    for r in rows:
        for a in r['arms'].values():
            a.update(scores[a['form']])
    write_json(WORK / 'blind_scores.json', {key: dict(**forms[key], score=scores[key]) for key in sorted(forms)})
    write_json(WORK / 'graded.json', rows)
    return rows, questions, registry, forms, docs, len(used)


def summarize(rows):
    def contrast(key):
        ds = [int(r['arms']['incremental'][key]) - int(r['arms']['stale'][key]) for r in rows]
        return dict(**clustered(rows, ds), improved=ds.count(1), worsened=ds.count(-1))
    return dict(n=len(rows), counts={a: {key: sum(r['arms'][a][key] for r in rows)
                for key in ('valid', 'answer', 'strict', 'grounded', 'all_current_support')} for a in ARMS},
                effects={key: contrast(key) for key in ('answer', 'strict', 'grounded')})


def run():
    verify_masks()
    graph_differences = verify_native_replay()
    rows, qs, registry, forms, docs, calls = read_results()
    groups = {key: summarize([r for r in rows if (r['kind'].startswith('change') if key == 'changed' else r['kind'] == key)])
              for key in ('changed', 'stable', 'removed', 'two_sources')}
    performance = read(WORK / 'timing.json')
    assert {r['family'] for r in performance} == set(registry) and len(performance) == len(registry)
    medians = {k: [statistics.median(r[k]) for r in performance] for k in ('partial_ms', 'full_ms')}
    inc, full = medians.values()
    timing = dict(waves=len(inc), replicates=5, incremental_ms=statistics.median(inc),
                  rebuild_ms=statistics.median(full), median_paired_time_ratio=statistics.median(b/a for a,b in zip(inc, full)))
    errors = Counter()
    examples = []
    seen = set()
    for r in sorted(rows, key=lambda x: x['id']):
        q = qs[r['id']]
        a = r['arms']['incremental']
        kind = 'changed' if r['kind'].startswith('change') else r['kind']
        reason = ('correct' if a['strict'] else 'invalid_format' if not a['valid'] else
                  'answer_on_removed' if not q['new'] else 'gold_not_retrieved' if not a['all_current_support']
                  else 'wrong_value_or_missing' if not a['answer'] else 'wrong_citation')
        if reason != 'correct':
            errors[reason] += 1
        if (kind, reason) in seen and r['id'] != 'scikit-learn/change1':
            continue
        seen.add((kind, reason))
        example = dict(id=q['id'], kind=kind, reason=reason, question=q['question'],
                       urls={k: registry[q['family']][k]['page'] for k in ('old', 'new')},
                       versions=[registry[q['family']][k]['version'] for k in ('old', 'new')],
                       old_values=[g['value'] for g in q['old']], current_values=[g['value'] for g in q['new']],
                       outputs={})
        for arm in ('stale', 'incremental'):
            response = forms[r['arms'][arm]['form']]['response']
            example['outputs'][arm] = None if response is None else [dict(value=x['value'], version=docs[x['citation']]['version'],
                  quote=excerpt(docs[x['citation']]['quote'], x['value'])) for x in response]
        examples.append(example)
    change = groups['changed']['effects']['strict']
    stable = groups['stable']['effects']['grounded']
    summary = dict(families=len(registry), editions=2*len(registry), questions=len(rows), topics=3,
               observations=len(rows)*len(ARMS), requests=calls, ranking_equal=sum(r['arms']['incremental']==r['arms']['rebuild'] for r in rows),
               groups=groups, timing=timing, incorrect_by_reason=dict(errors),
               changed_ci_pass=change['ci95'][0]>0, stable_ci_pass=stable['ci95'][0]>-0.05,
               stable_one_sided_new_harm_upper_if_zero=1-0.05**(1/len(registry)) if stable['worsened']==0 else None,
               topics_changed={t: summarize([r for r in rows if r['theme']==t and r['kind'].startswith('change')])
                               for t in sorted(set(r['theme'] for r in rows))},
               native_graph_differences=graph_differences, graded_sha256=sha256(WORK/'graded.json'), examples=examples)
    write_json(OUT / 'summary.json', summary)
    print(json.dumps({g: s['counts']['incremental'] for g,s in groups.items()}))


if __name__ == '__main__':
    run()
