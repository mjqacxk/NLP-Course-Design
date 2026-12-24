"""Use stored course answers to suggest evidence pages for a question-bank editor."""
from pathlib import Path

from research.course_answer_attribution import alignment
from research.course_split_confirmation import OUT as PARENT, ROOT, CourseTextIndex, digest, index_folder, load, page
from research.public_benchmark import sha256, write_json
from research.public_evidence_transfer import interval

OUT = Path(__file__).resolve().with_suffix('')


def run():
    cfg=load(PARENT/'protocol.json')
    cases=[p for r in cfg['cases'] for p in r['parts']]
    assert len({p['page'] for p in cases})==len(cases)==140
    spec=dict(bank=digest(cfg),index=cfg['index'],n=len(cases),code_sha256=sha256(Path(__file__)),
              alignment_sha256=sha256(Path(__file__).with_name('course_answer_attribution.py')),
              selection='all 140 individual course questions in the split retrieval bank; previously studied pages',
              candidates='individual BGE-M3 top four from original cached query vectors',
              rule='apply frozen answer_anchor to stored reference answer and full text of four pages; fallback to dense rank 1 on abstention',
              baselines='dense first, question-only lexical alignment, same-lecture different reference answer with dense fallback',
              primary='annotated source at rank one; 95% lecture cluster bootstrap; suggestions for review only')
    if (OUT/'protocol.json').exists():
        assert load(OUT/'protocol.json')==spec
    else:
        write_json(OUT/'protocol.json',spec)
    index=CourseTextIndex(index_folder(ROOT,cfg['index']))
    catalog={page(r):r for r in index.sources}
    rows=[]
    for i,q in enumerate(cases):
        chapter=q['page'].split(',')[0]
        negative=next(other for offset in range(1,len(cases)) if
                      (other:=cases[(i+offset)%len(cases)])['page'].split(',')[0]==chapter and
                      other['answer'].strip()!=q['answer'].strip())
        vector=load(PARENT/'vectors'/(digest([cfg['index'],q['question']])+'.json'))
        hits=index.search(vector,limit=4)
        pages=[page(r) for r in hits]
        texts=[r['text'] for r in hits]
        found=alignment(q['question'],q['answer'],texts)
        wrong=alignment(q['question'],negative['answer'],texts)['answer_anchor']
        methods={'dense':pages[0],'question_only':pages[(found['question_only'] or [1])[0]-1],
                 'known_answer':pages[(found['answer_anchor'] or [1])[0]-1],'wrong_answer':pages[(wrong or [1])[0]-1]}
        rows.append(dict(id=q['id'],question=q['question'],reference=q['answer'],gold=q['page'],article=chapter,
                         negative_id=negative['id'],candidates=pages,suggested=bool(found['answer_anchor']),
                         choices=methods,hit={m:p==q['page'] for m,p in methods.items()}))
    result=dict(n=len(rows),chapters=len({r['article'] for r in rows}),suggested=sum(r['suggested'] for r in rows),
                available=sum(r['gold'] in r['candidates'] for r in rows),
                hits={m:sum(r['hit'][m] for r in rows) for m in rows[0]['hit']},versus_dense=interval(rows,'known_answer','dense'))
    used={p for r in rows for p in [r['gold'],*r['candidates']]}
    write_json(OUT/'review.json',dict(rows=rows,pages={p:catalog[p]['url'] for p in sorted(used)}))
    write_json(OUT/'summary.json',result)
    print(result)


if __name__=='__main__':
    run()
