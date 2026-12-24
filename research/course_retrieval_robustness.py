"""Page-budget robustness and two-query compute control on the same frozen 70 pairs."""
import itertools
from collections import Counter
from pathlib import Path
import numpy as np
from research.course_split_confirmation import OUT as PARENT, ROOT, EMB, load, save, digest, post, page, CourseTextIndex,index_folder


def paired(diffs,seed=20261202):
    distribution=Counter({0:1})
    for d in map(abs,filter(None,diffs)):
        new=Counter()
        for v,n in distribution.items():
            new[v+d]+=n;new[v-d]+=n
        distribution=new
    p=sum(n for v,n in distribution.items() if abs(v)>=abs(sum(diffs)))/sum(distribution.values())
    x=np.asarray(diffs,dtype=float)
    rng=np.random.default_rng(seed)
    lo,hi=np.quantile(rng.choice(x,(20000,len(x)),replace=True).mean(axis=1),[.025,.975])
    return dict(benefit=sum(d>0 for d in diffs),harm=sum(d<0 for d in diffs),tie=diffs.count(0),
                mean=float(x.mean()),ci=[float(lo),float(hi)],p=p)


def run():
    out=Path(__file__).with_suffix('')
    cache=out/'reverse_vectors';cache.mkdir(parents=True,exist_ok=True)
    cfg=load(PARENT/'protocol.json')
    spec=dict(bank=digest(cfg),budgets=[2,4,6,8],primary='four pages: interleaved subqueries vs interleaved whole query in two orders; 2 vectors each',secondary='2/6/8 pages descriptive; semantic coverage proxy, same 70 questions')
    if (out/'protocol.json').exists():assert load(out/'protocol.json')==spec
    else:save(out/'protocol.json',spec)
    idx=CourseTextIndex(index_folder(ROOT,cfg['index']))
    results=[]; ranks=load(PARENT/'retrieval.json')
    def rank(text,reverse=False):
        path=(cache if reverse else PARENT/'vectors')/(digest([cfg['index'],text])+'.json')
        if reverse and not path.exists():
            save(path,post(EMB+'/v1/embeddings',dict(input=text,model='bge-m3-fp16-local'))['data'][0]['embedding'])
        return [page(r) for r in idx.search(load(path),limit=16)]
    def joint(a,b):return '（1）'+a+'\n（2）'+b
    def blend(a,b):return list(dict.fromkeys(itertools.chain.from_iterable(zip(a,b))))
    for q,prev in zip(cfg['cases'],ranks,strict=True):
        a,b=(part['question'] for part in q['parts'])
        gold={p['page'] for p in q['parts']}
        first=rank(joint(a,b))
        both=blend(first,rank(joint(b,a),True)); split=blend(rank(a),rank(b))
        assert first[:4]==prev['arms']['joint_dense'] and split[:4]==prev['arms']['split_dense']
        results.append(dict(id=q['id'],gold=sorted(gold),joint=first[:8],two_orders=both[:8],split=split[:8]))
    save(out/'rankings.json',results)
    summary={}
    for k in spec['budgets']:
        met={m:[int(set(r['gold'])<=set(r[m][:k])) for r in results] for m in ('joint','two_orders','split')}
        ds=[a-b for a,b in zip(met['split'],met['two_orders'])]
        summary[k]=dict(counts={m:sum(v) for m,v in met.items()},paired=paired(ds))
    save(out/'summary.json',summary);print(summary)

if __name__=='__main__':run()
