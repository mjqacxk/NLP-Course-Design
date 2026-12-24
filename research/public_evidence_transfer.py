"""Transfer explicit two-part retrieval and known-answer source checking to SQuAD 1.1."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import re

import numpy as np

from research.lexical_study import normalized_question
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, STOPWORDS, download, sha256, verify_download, write_json

OUT = Path(__file__).resolve().with_suffix('')
SOURCE = ROOT / 'data/public_benchmarks/squad/dev-v1.1.json'
FILE = dict(name=SOURCE.name, bytes=4854279, git_blob_sha1='e9a3f913ad1468ebe105b891334ca7b0bc0e2510')
URL = 'https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/240e165ab706d95bd4323653bb92421f446208cf/dataset/dev-v1.1.json'
SEED = 20261202
K = 4


def terms(text):
    return [word for word in re.findall(r"[a-z0-9]+", text.casefold()) if word not in STOPWORDS]


class BM25:
    def __init__(self, passages):
        self.size = len(passages)
        frequencies = [Counter(terms(text)) for text in passages]
        lengths = np.array([sum(f.values()) for f in frequencies])
        norm = 1.2 * (0.25 + 0.75 * lengths / lengths.mean())
        postings = defaultdict(list)
        for i, counts in enumerate(frequencies):
            for term, count in counts.items():
                postings[term].append((i, count))
        self.index = {}
        for term, entries in postings.items():
            ids, counts = np.asarray(entries).T
            idf = np.log1p((self.size - len(ids) + 0.5) / (len(ids) + 0.5))
            self.index[term] = ids, idf * counts * 2.2 / (counts + norm[ids])

    def scores(self, text):
        values = np.zeros(self.size)
        for term in sorted(set(terms(text))):
            if term in self.index:
                ids, weights = self.index[term]
                values[ids] += weights
        return values


def top(scores):
    return np.argsort(-scores, kind='stable')[:K].tolist()


def alternate(left, right):
    return list(dict.fromkeys(item for pair in zip(top(left), top(right)) for item in pair))[:K]


def rerank(candidates, question_scores, answer_scores):
    q, a = question_scores[candidates], answer_scores[candidates]
    score = q / max(q.max(), 1e-9) + a / max(a.max(), 1e-9)
    return [candidates[i] for i in np.argsort(-score, kind='stable')]


def interval(rows, candidate, baseline):
    by_article = defaultdict(list)
    for row in rows:
        by_article[row['article']].append(int(row['hit'][candidate]) - int(row['hit'][baseline]))
    groups = list(by_article.values())
    sums = np.array([sum(group) for group in groups])
    sizes = np.array([len(group) for group in groups])
    draws = np.random.default_rng(SEED).integers(len(groups), size=(10000, len(groups)))
    boot = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    diffs = [v for group in groups for v in group]
    return dict(delta=sum(diffs)/len(diffs), ci95=np.quantile(boot, [.025, .975]).tolist(),
                wins=diffs.count(1), losses=diffs.count(-1), ties=diffs.count(0), clusters=len(groups))


def summary(rows, baseline, candidate):
    return dict(n=len(rows), hits={key:sum(r['hit'][key] for r in rows) for key in rows[0]['hit']},
                versus_baseline=interval(rows,candidate,baseline))


def run(fetch=False):
    OUT.mkdir(exist_ok=True)
    protocol = dict(source=URL, file=FILE, seed=SEED, dataset='SQuAD v1.1 dev, CC BY-SA 4.0',
                    code_sha256=sha256(Path(__file__)), k=K,
                    split='one hash-selected question per paragraph; hash-sort and pair distinct paragraphs within article; skip odd leftover; search all paragraphs without article filter; both sources in four',
                    comparisons='sum of both BM25 score vectors; two joint queries with reciprocal 2:1 term-side weights interleaved; two separate queries interleaved',
                    attribution='all unique normalized questions with verified first official answer span; rerank same question-only top four by equal-weight max-normalized question and answer BM25. Gold answers available only in this diagnostic.',
                    control='different answer from a different paragraph of the same article, in deterministic cyclic question order; verify answer contents differ',
                    uncertainty='paired difference in success; resample complete articles 10000 times; per-task 95% percentile intervals')
    protocol_path = OUT/'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text('utf8')) == protocol
    else:
        write_json(protocol_path, protocol)
    if fetch:
        download(URL, SOURCE, FILE)
    verify_download(SOURCE, FILE)
    corpus = json.loads(SOURCE.read_text('utf-8'))
    passages, articles = [], defaultdict(list)
    seen = set()
    duplicate = raw = invalid_span = 0
    for article in corpus['data']:
        title = article['title']
        for paragraph in article['paragraphs']:
            pid = len(passages)
            text = paragraph['context']
            passages.append(text)
            for q in paragraph['qas']:
                raw += 1
                key = normalized_question(q['question'])
                if key in seen:
                    duplicate += 1
                    continue
                answer = q['answers'][0]
                start = answer['answer_start']
                if text[start:start+len(answer['text'])] != answer['text']:
                    invalid_span += 1
                    continue
                seen.add(key)
                articles[title].append(dict(pid=pid, id=q['id'], question=q['question'], answer=answer['text']))
    index = BM25(passages)
    split_rows, source_rows = [], []
    for title, items in articles.items():
        by_page = defaultdict(list)
        for i, q in enumerate(items):
            pid = q['pid']
            by_page[pid].append(q)
            negative = next(other for offset in range(1,len(items)) if
                            (other := items[(i+offset)%len(items)])['pid'] != pid and
                            normalized_question(other['answer']) != normalized_question(q['answer']))
            scores = index.scores(q['question'])
            before = top(scores)
            rankings = dict(question=before, known_answer=rerank(before,scores,index.scores(q['answer'])),
                            wrong_answer=rerank(before,scores,index.scores(negative['answer'])))
            source_rows.append(dict(article=title,id=q['id'],gold=pid,control_id=negative['id'],rankings=rankings,
                                    hit={m:order[0]==pid for m,order in rankings.items()}))
        ids = sorted(by_page,key=lambda pid:content_hash([SEED,title,pid]))
        for left,right in zip(ids[::2],ids[1::2]):
            qa,qb = (min(by_page[p],key=lambda q:content_hash([SEED,q['id']])) for p in (left,right))
            a,b = (index.scores(q['question']) for q in (qa,qb))
            rankings = dict(joint=top(a+b), two_joint=alternate(2*a+b,a+2*b), split=alternate(a,b))
            split_rows.append(dict(article=title, ids=[qa['id'],qb['id']],gold=[left,right],rankings=rankings,
                                   hit={m:{left,right}.issubset(order) for m,order in rankings.items()}))
    assert len({p for row in split_rows for p in row['gold']})==2*len(split_rows)
    assert all(set(row['rankings']['question']) == set(row['rankings'][arm]) for row in source_rows for arm in ('known_answer','wrong_answer'))
    result=dict(source_sha256=sha256(SOURCE), articles=len(articles), paragraphs=len(passages), raw_questions=raw,
                duplicate=duplicate, invalid_first_span=invalid_span, split=summary(split_rows,'two_joint','split'),
                source=summary(source_rows,'question','known_answer'),
                source_in_four=sum(r['gold'] in r['rankings']['question'] for r in source_rows))
    for name,rows in [('split',split_rows),('source',source_rows)]:
        path=OUT/(name+'.jsonl')
        with path.with_suffix('.tmp').open('w',encoding='utf8') as stream:
            for row in rows:
                stream.write(json.dumps(row,ensure_ascii=False)+'\n')
        path.with_suffix('.tmp').replace(path)
    write_json(OUT/'summary.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch',action='store_true',help='download the pinned public dataset')
    run(parser.parse_args().fetch)
