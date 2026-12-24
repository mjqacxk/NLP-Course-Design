"""Offline audit of the expanded evidence tables; never starts models or downloads data."""
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from research import four_domain_mini as mini
from research import four_domain_extension as extension
from research import public_evidence_transfer as public
from research.course_graph_transfer36.study import digest, load
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256


def audit_paper(parent, judge_folder):
    bank=load(parent/'questions.json')
    assert content_hash(bank['domains'])==bank['sha256']
    first=mini.summarize(parent,bank['domains'])
    second=load(judge_folder/'summary.json')
    all_orders=load(judge_folder/'orders.json')
    assert second['questions']==sum(v['questions'] for v in first.values())==len(all_orders)
    votes=Counter()
    inputs={}
    for file in (judge_folder/'responses').glob('*.json'):
        receipt=load(file)
        assert file.stem==digest(receipt['request'])
        payload=json.loads(receipt['request']['messages'][1]['content'])
        assert receipt['request']['messages'][0]['content']==mini.JUDGE_PROMPT
        try:
            verdict=json.loads(receipt['response']['choices'][0]['message']['content'])
        except ValueError:
            verdict={}
        inputs[content_hash(payload)]=verdict
    for domain,questions in bank['domains'].items():
        for q in questions:
            outcomes=parent/domain/'outcomes'/q['id']
            row=all_orders[domain+'/'+q['id']]
            overall=[]
            for order,methods in mini.ORDERS.items():
                answers=[load(outcomes/(m+'.json')) for m in methods]
                original=load(outcomes/(order+'.json'))
                newer={}
                if all(a['state']=='completed' for a in answers):
                    key=content_hash({'question':q['question'],**{f'Answer {i}':a['answer'] for i,a in enumerate(answers,1)}})
                    newer=inputs[key]
                for dim in mini.JUDGE_SCHEMA['properties']:
                    expected=[dict(zip(('Answer 1','Answer 2','Tie'),(*methods,'tie'))).get(
                        v.get(dim,{}).get('winner'),'invalid') for v in (original.get('judgment',{}),newer)]
                    assert row[order][dim]==expected
                overall.append(row[order]['Overall'])
            def stable(values):
                if 'invalid' in values:
                    return 'invalid'
                return values[0] if values[0]==values[1] else 'order_sensitive'
            votes[' / '.join(map(stable,zip(*overall)))]+=1
    assert dict(votes)==second['dimensions']['Overall']['cross']
    assert len(inputs)==second['calls']
    return first


def audit_source_rows():
    public.verify_download(public.SOURCE,public.FILE)
    refs={}
    pid=-1
    for article in load(public.SOURCE)['data']:
        for para in article['paragraphs']:
            pid+=1
            refs.update({q['id']:(pid,article['title']) for q in para['qas']})
    summary=load(public.OUT/'summary.json')
    for arm in ('split','source'):
        with (public.OUT/(arm+'.jsonl')).open(encoding='utf8') as stream:
            rows=[json.loads(line) for line in stream]
        counts=Counter()
        for r in rows:
            ids=r['ids'] if arm=='split' else [r['id']]
            gold=[refs[i][0] for i in ids]
            assert all(refs[i][1]==r['article'] for i in ids)
            assert gold==(r['gold'] if arm=='split' else [r['gold']])
            for m,order in r['rankings'].items():
                assert len(set(order))==len(order)==4 and all(0<=n<=pid for n in order)
                observed=set(gold)<=set(order) if arm=='split' else gold[0]==order[0]
                assert observed==r['hit'][m]
                counts[m]+=observed
        assert counts==summary[arm]['hits'] and len(rows)==summary[arm]['n']


def run():
    audit_source_rows()
    extension.freeze()
    retrieved=audit_paper(extension.PARENT,ROOT/'research/paper_second_judge')
    assert retrieved==load(ROOT/'research/four_domain_mini/results.json')['domains']
    extended=audit_paper(extension.WORK,extension.OUT/'second_judge')
    assert extended==load(extension.OUT/'summary.json')['domains']
    ledger=extension.WORK/'inference/ledger.sqlite'
    with closing(sqlite3.connect(ledger.as_uri()+'?mode=ro',uri=True)) as db:
        for key,h in db.execute("SELECT id,receipt_sha256 FROM requests WHERE state='success'"):
            assert sha256(ledger.parent/'requests'/(key+'.json'))==h
    print('Verified public paragraph labels, official paired answers, both judge orders and new local inference receipts.')


if __name__=='__main__':
    run()
