"""Replay query-coverage ranking against saved real graph retrieval; zero API calls."""

import json

from backend.course_demo import CourseDemo
from backend.evidence_ranking import VERSION, rerank
from backend.text_baseline import pack_chunks, rrf
from research.answer_quality_study import read
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def run():
    target=ROOT/read(ROOT/'research/answer_quality/pointer.json')['folder']
    questions=read(target/'questions.json')
    spec={'scope':'offline evidence ordering only, same saved candidate pool', 'parent':target.name,
        'questions_sha256':content_hash(questions),'sources_sha256':sha256(target/'sources.json'),
        'policy':VERSION,'candidate_limit':12,'packed_limit':4,'context_tokens':2800,
        'code_sha256':{n:sha256(ROOT/n) for n in ('backend/evidence_ranking.py','research/answer_quality_ranking.py')},
        'paid_api_requests':0,'local_model_requests':0}
    ident=content_hash(spec)[:24]
    study=ROOT/'research/answer_quality/ranking'/ident
    write_json(study/'protocol.json',{'id':ident,'spec':spec,'frozen_at':now()})
    sources={r['chunk_id']:r for r in read(target/'sources.json')}
    service=CourseDemo(ROOT)
    rows=[]
    for q in questions:
        if q['refusal']: continue
        saved=read(target/'retrieval'/(q['id']+'.json'))
        graph=[r['chunk_id'] for r in saved['raw_retrieval'].get('data',{}).get('chunks',[])]
        ranked=rrf(graph,service.lexical(target,q['question']))
        original=[sources[key] for key in ranked if key in sources]
        replay,_=pack_chunks(original,2800,limit=4)
        if [s['chunk_id'] for s in replay]!=[s['chunk_id'] for s in saved['evidence']]:
            raise ValueError('Saved real retrieval and unmodified baseline replay differ')
        pool=original[:12]
        reordered=rerank(q['question'],pool)
        candidate,_=pack_chunks(reordered,2800,limit=4)
        required={r['chunk_id'] for r in q['sources']}
        rows.append({'id':q['id'],'split':q['split'],'original_hit':required<={s['chunk_id'] for s in replay},
            'reranked_hit':required<={s['chunk_id'] for s in candidate},
            'original_order':[r['chunk_id'] for r in replay],
            'reranked_order':[r['chunk_id'] for r in candidate],
            'scores':[{k:r[k] for k in ('chunk_id','rerank')} for r in reordered]})
    result={'id':ident,'rows':rows,'splits':{split:{'n':len([r for r in rows if r['split']==split]),
        'original_hits':sum(r['original_hit'] for r in rows if r['split']==split),
        'reranked_hits':sum(r['reranked_hit'] for r in rows if r['split']==split),
        'gains':[r['id'] for r in rows if r['split']==split and not r['original_hit'] and r['reranked_hit']],
        'losses':[r['id'] for r in rows if r['split']==split and r['original_hit'] and not r['reranked_hit']]}
        for split in ('development','validation')},'local_model_requests':0,'paid_api_requests':0,
        'interpretation':'Exploratory page-hit replay; no generated-answer improvement is implied.'}
    write_json(study/'results.json',result)
    write_json(ROOT/'research/answer_quality/ranking_results.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(run(),ensure_ascii=False))
