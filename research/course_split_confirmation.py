"""Paired, held-out-page confirmation of four-page cross-lecture retrieval."""
import hashlib
import itertools
import math
import random
import re
import sys
from pathlib import Path

import networkx as nx
import requests

from backend.course_graph import CourseGraphService
from backend.course_text_index import CourseTextIndex, index_folder
from research.course_graph_transfer36.study import ROOT, EMB, GEN, MODEL, cases, digest, load, post, save
from research.course_graph_retrieval_pilot import graph_pages
from research.course_round_study import Sparse

OUT = Path(__file__).with_suffix('')
ARMS = ('joint_dense','split_dense','joint_fusion','split_fusion','split_graph_fusion')
SEED = 20261201


def page(row):
    return f"{CourseGraphService.chapter_of(row['name'])},{row['page_start']}"


def freeze():
    response = requests.get('http://127.0.0.1:8768/api/course-rounds/dataset/latest',timeout=30)
    response.raise_for_status()
    bank = response.json()['questions']
    excluded = {f['page'] for q in cases() for f in q['facts']}
    pool = {}
    for q in sorted(bank,key=lambda q:digest(q['id'])):
        if len(q['sources']) != 1 or not q['answer'].strip():
            continue
        ref = page(next(iter(q['sources'].values())))
        if ref not in excluded:
            pool.setdefault(ref, dict(id=q['id'],question=q['question'],answer=q['answer'],page=ref))
    rng = random.Random(SEED)
    g = nx.Graph()
    for a,b in itertools.combinations(sorted(pool),2):
        if a.split(',')[0] != b.split(',')[0]:
            g.add_edge(a,b,weight=rng.randrange(1<<40))
    pairs = sorted(sorted(pair) for pair in nx.max_weight_matching(g,maxcardinality=True))
    rows = [dict(id=i+1,parts=[pool[a],pool[b]]) for i,(a,b) in enumerate(pairs)]
    sample = sorted(rng.sample([q['id'] for q in rows],12))
    protocol = dict(seed=SEED, index=load(ROOT/'data/course_text/active.json')['id'],
        graph=load(ROOT/'data/course_graph/active.json')['id'],bank_hash=digest(bank), cases=rows,
        arms=ARMS, excluded_pages=sorted(excluded), answer_sample=sample, candidates=len(pool),
        primary='all two designated pages in top four; split_dense vs joint_dense; exact two-sided paired sign test',
        secondary='same-budget sparse+dense fusion and graph-augmented fusion; answer subset preselected before retrieval',
        scope='composite, explicitly enumerated questions from existing single-page bank; distinct designated pages, disjoint from transfer36',
        implementation=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=OUT/'protocol.json'
    if path.exists():
        assert load(path)==dict(protocol,arms=list(ARMS))
    else:
        save(path,protocol)


def interleave(rankings):
    return list(dict.fromkeys(itertools.chain.from_iterable(zip(*rankings))))[:4]


def fusion(*rankings):
    scores={}
    for ranking in rankings:
        for i,k in enumerate(ranking):
            scores[k]=scores.get(k,0)+1/(60+i+1)
    return sorted(scores,key=lambda k:-scores[k])


def retrieve():
    cfg=load(OUT/'protocol.json')
    index=CourseTextIndex(index_folder(ROOT,cfg['index']))
    sparse=Sparse(index.sources)
    pages={r['chunk_id']:r for r in index.sources}
    gf=ROOT/'data/course_graph/releases'/cfg['graph']
    assert load(gf/'ready.json')['text_index_id']==cfg['index']
    graph=load(gf/'graph.json')
    cache=OUT/'vectors';cache.mkdir(exist_ok=True)
    def ranks(text):
        path=cache/(digest([cfg['index'],text])+'.json')
        if not path.exists():
            v=post(EMB+'/v1/embeddings',dict(input=text,model='bge-m3-fp16-local'))['data'][0]['embedding']
            save(path,v)
        dense=[page(r) for r in index.search(load(path),limit=40)]
        lex=[page(r) for r in sparse.search(text)]
        gr=[page(r) for r in graph_pages(text,graph,pages)]
        return dense,fusion(dense,lex),fusion(dense,lex,gr)
    rows=[]
    for q in cfg['cases']:
        texts=[p['question'] for p in q['parts']]
        joint='（1）'+texts[0]+'\n（2）'+texts[1]
        whole=ranks(joint);parts=[ranks(t) for t in texts]
        arms=dict(zip(ARMS,[whole[0][:4],interleave([p[0] for p in parts]),whole[1][:4],
                            interleave([p[1] for p in parts]),interleave([p[2] for p in parts])]))
        assert all(len(set(keys))==4 for keys in arms.values())
        gold={p['page'] for p in q['parts']}
        rows.append(dict(id=q['id'],arms=arms,hits={m:len(gold.intersection(v)) for m,v in arms.items()}))
    save(OUT/'retrieval.json',rows)
    wins=sum(r['hits']['split_dense']==2 and r['hits']['joint_dense']<2 for r in rows)
    losses=sum(r['hits']['joint_dense']==2 and r['hits']['split_dense']<2 for r in rows)
    n=wins+losses
    result=dict(n=len(rows),both={m:sum(r['hits'][m]==2 for r in rows) for m in ARMS},
        individual={m:sum(r['hits'][m] for r in rows) for m in ARMS},
        wins=wins,ties=len(rows)-n,losses=losses,
        sign_p=min(1,2*sum(math.comb(n,i) for i in range(min(wins,losses)+1))/2**n))
    save(OUT/'summary.json',result)
    print(result,flush=True)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if not (OUT/'protocol.json').exists():freeze()
    retrieve()
