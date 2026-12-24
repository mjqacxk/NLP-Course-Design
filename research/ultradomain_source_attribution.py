"""Known-answer document localization on the four pinned LightRAG corpus domains."""
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
import json
import sqlite3

import numpy as np

from research.lexical_study import normalized_question
from research.public_benchmark import ROOT, resource_dir, sha256, write_json
from research.public_evidence_transfer import BM25, SEED, rerank, top

OUT = Path(__file__).resolve().with_suffix('')
INPUT = resource_dir()/'prepared/d4c93ac3bb186217cb20d3ad'
DOMAINS = ('agriculture','cs','legal','mix')


def compare(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r['gold']].append(int(r['hit']['known_answer'])-int(r['hit']['question']))
    values = list(groups.values())
    sums = np.array([sum(v) for v in values])
    sizes = np.array([len(v) for v in values])
    draws = np.random.default_rng(SEED).integers(len(values),size=(10000,len(values)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    return dict(n=len(rows),source_documents=len(values),hits={m:sum(r['hit'][m] for r in rows) for m in rows[0]['hit']},
                delta=float(sums.sum()/sizes.sum()),ci95=np.quantile(boot,[.025,.975]).tolist())


def run():
    files = ['lexical.sqlite', *(d+'-source-qa.jsonl' for d in DOMAINS)]
    spec = dict(files={f:sha256(INPUT/f) for f in files},code_sha256=sha256(Path(__file__)),
                transfer_sha256=sha256(Path(__file__).with_name('public_evidence_transfer.py')),
                task='same known-answer BM25 rerank rule as SQuAD; four question candidates within supplied domain; primary first-place document',
                dedup='group by normalized question per domain; exclude multiple-source groups; first row of each remaining group',
                control='use the next cyclic item from a distinct source with a different answer in the same domain',
                uncertainty='per-domain percentile bootstrap of source documents, 10000 draws; pooled counts descriptive',
                corpus='previously examined UltraDomain source-QA, separate from paper-generated questions')
    path = OUT/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text('utf8'))==spec
    else:
        write_json(path,spec)
    results,domains,exclusions = [],{},{}
    with closing(sqlite3.connect((INPUT/'lexical.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        for domain in DOMAINS:
            documents = list(db.execute('SELECT document_id,content FROM documents WHERE domain=? ORDER BY document_id',(domain,)))
            names = [doc[0] for doc in documents]
            index = BM25([doc[1] for doc in documents])
            groups = defaultdict(list)
            with (INPUT/(domain+'-source-qa.jsonl')).open(encoding='utf8') as stream:
                for line in stream:
                    r = json.loads(line)
                    assert r['document_id'] in names and r['answers_from_source'][0].strip()
                    groups[normalized_question(r['question'])].append(r)
            items,excluded = [],Counter()
            for group in groups.values():
                if len({r['document_id'] for r in group})>1:
                    excluded['ambiguous_records'] += len(group)
                else:
                    items.append(group[0])
                    excluded['duplicate_records'] += len(group)-1
            rows = []
            for i,r in enumerate(items):
                ans = r['answers_from_source'][0]
                wrong = next(other for offset in range(1,len(items))
                             if (other:=items[(i+offset)%len(items)])['document_id']!=r['document_id']
                             and normalized_question(other['answers_from_source'][0])!=normalized_question(ans))
                scores = index.scores(r['question'])
                candidates = top(scores)
                orders = dict(question=candidates,known_answer=rerank(candidates,scores,index.scores(ans)),
                              wrong_answer=rerank(candidates,scores,index.scores(wrong['answers_from_source'][0])))
                rankings = {m:[names[i] for i in seq] for m,seq in orders.items()}
                rows.append(dict(id=r['id'],domain=domain,gold=r['document_id'],control_id=wrong['id'],rankings=rankings,
                                 hit={m:seq[0]==r['document_id'] for m,seq in rankings.items()}))
            exclusions[domain] = dict(excluded)
            domains[domain] = compare(rows)
            results.extend(rows)
    raw=sum(sum(v.values()) for v in exclusions.values())+len(results)
    summary = dict(raw=raw,n=len(results),per_domain=domains,exclusions=exclusions,
                   hits={m:sum(r['hit'][m] for r in results) for m in results[0]['hit']})
    write_json(OUT/'rows.json',results)
    write_json(OUT/'summary.json',summary)
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    run()
