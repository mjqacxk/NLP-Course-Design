"""Engineering confirmation of source-ID reader: exposed development + four new LLM-course questions."""

import argparse
import asyncio
import copy
import json
import shutil
import time

from backend.course_demo import CourseDemo, SYSTEM, folder
from backend.evidence_answer_v2 import VERSION, SYSTEM as CANDIDATE_SYSTEM, read_answer
from research.answer_quality_study import CAPS, read
from research.local_graph_runtime import make_rag
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def prepare():
    prior=ROOT/read(ROOT/'research/answer_quality/pointer.json')['folder']
    source=folder()
    sources=read(source/'sources.json')
    items=[q for q in read(prior/'questions.json') if q['split']=='development']
    new=[('n1',20,'按大语言模型训练课件，BERT与GPT-1各采用什么架构和预训练目标？',
          [('Encoder-only',),('MLM','掩码'),('Decoder-only',),('下一词',)]),
         ('n2',22,'按GPT-1课件表格，它的参数量和预训练语料分别是什么？',
          [('1.17亿','117M'),('BooksCorpus',)]),
         ('n3',31,'课件为何引入InstructGPT？GPT-3直接用于对话存在什么问题？',
          [('对话体验很差','对话体验差','对话体验不佳','听话','用户意图')]),
         ('n4',20,'课件是否给出了BERT在通用生成任务上优于GPT-1的准确率差值？',[])]
    for ident,page,question,points in new:
        row=next(s for s in sources if s['name'].startswith('lec11 ') and s['page_start']==page)
        items.append({'id':ident,'split':'fresh_chapter_check','question':question,'category':'refusal' if not points else 'comparison',
            'refusal':not points,'necessary_terms':[list(p) for p in points], 'sources':[row],
            'label':'autonomous_silver','human_approved':False})
    names=('backend/evidence_answer_v2.py','backend/evidence_answer.py','backend/course_demo.py',
           'research/answer_quality_v2_study.py','research/local_graph_runtime.py','research/local_reproduction_client.py',
           'research/local_reproduction_client_v2.py','research/answer_quality_study.py')
    spec={'scope':'development regression + four fresh questions from one new chapter; engineering check, not stable algorithm evidence',
        'prior_study_id':prior.name,'index_id':source.name,'sources_sha256':sha256(source/'sources.json'),
        'questions_sha256':content_hash(items),'model':'qwen3-4b-q4km','embedding':'bge-m3-fp16-local',
        'baseline_system':SYSTEM,'candidate_system':CANDIDATE_SYSTEM,'version':VERSION,
        'retrieval':{'method':'fusion','mode':'mix','context_tokens':2800,'limit':4},
        'max_tokens':1024,'caps':CAPS,'paid_api_request_cap':0,
        'paired_context':True,'metrics':['literal_term_coverage_proxy','correct_refusal_cue','removed_claims','latency'],
        'code_sha256':{n:sha256(ROOT/n) for n in names}}
    ident=content_hash(spec)[:24]
    target=ROOT/'data/course_design/answer_quality_v2_studies'/ident
    if not (target/'protocol.json').exists():
        write_json(target/'protocol.json',{'id':ident,'spec':spec,'frozen_at':now()})
        write_json(target/'questions.json',items)
        for name in ('sources.json','lexical.sqlite'):
            shutil.copyfile(source/name,target/name)
        for name in (source/'graph/course_demo').iterdir():
            if name.is_file() and name.name!='kv_store_llm_response_cache.json':
                output=target/'graph/course_demo'/name.name
                output.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(name,output)
        for q in items[:4]:
            for subfolder,suffix in (('retrieval',''),('answers','-standard')):
                output=target/subfolder/(q['id']+suffix+'.json')
                output.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(prior/subfolder/output.name,output)
        for name in names:
            output=target/'code_snapshot'/name
            output.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,output)
    elif read(target/'protocol.json')['spec']!=json.loads(json.dumps(spec)):
        raise ValueError('Frozen v2 protocol differs')
    write_json(ROOT/'research/answer_quality/v2_pointer.json',{'id':ident,'folder':target.relative_to(ROOT).as_posix()})
    return target


async def run(target):
    spec=read(target/'protocol.json')['spec']
    for name,digest in spec['code_sha256'].items():
        if sha256(ROOT/name)!=digest:
            raise ValueError('Frozen code differs: '+name)
    items=read(target/'questions.json')
    if content_hash(items)!=spec['questions_sha256']:
        raise ValueError('Frozen question set differs')
    client=LocalModelSession(target/'inference',caps=CAPS)
    course=CourseDemo(ROOT,enabled=True)
    course.client=client
    rag=make_rag(target/'graph','course_demo',client)
    await rag.initialize_storages()
    async def get(): return rag,target
    course.get=get
    try:
        for q in items:
            retrieval=target/'retrieval'/(q['id']+'.json')
            if not retrieval.exists():
                write_json(retrieval,await course.query(q['question'],mode='mix',method='fusion',search_only=True))
            evidence=read(retrieval)['evidence']
            output=target/'answers'/(q['id']+'-standard.json')
            if not output.exists():
                schema=copy.deepcopy(ANSWER_SCHEMA)
                schema['properties']['citations']['items']={'type':'string','enum':['C'+str(i+1) for i in range(len(evidence))]}
                payload={'question':q['question'],'conversation_context':[],'evidence':[
                    {'id':'C'+str(i+1),'text':r['text']} for i,r in enumerate(evidence)]}
                began=time.perf_counter()
                try:
                    raw=await asyncio.to_thread(client.chat,[{'role':'system','content':SYSTEM},
                        {'role':'user','content':json.dumps(payload,ensure_ascii=False)}],schema=schema,max_tokens=1024)
                    parsed=json.loads(raw)
                    value={'answer':parsed['answer'],'raw':raw,'citation_ids':parsed['citations']}
                except Exception as exc:
                    value={'answer':'','error':str(exc)}
                write_json(output,{**value,'evidence':evidence,'elapsed_s':time.perf_counter()-began})
            output=target/'answers'/(q['id']+'-checked.json')
            if not output.exists():
                began=time.perf_counter()
                try:
                    value=await read_answer(client,q['question'],evidence)
                except Exception as exc:
                    value={'answer':'','error':str(exc)}
                write_json(output,{**value,'evidence':evidence,'elapsed_s':time.perf_counter()-began})
            print(json.dumps({'completed':len(list((target/'answers').glob('*.json'))),'planned':16}),flush=True)
    finally:
        await rag.finalize_storages()
    return report(target)


def report(target):
    from backend.evidence_answer import normalized
    import statistics
    rows=[]
    for q in read(target/'questions.json'):
        for method in ('standard','checked'):
            path=target/'answers'/(q['id']+'-'+method+'.json')
            if not path.exists(): continue
            a=read(path)
            text=normalized(a['answer']).casefold()
            points=q['necessary_terms']
            rows.append({'id':q['id'],'split':q['split'],'method':method,'refusal':q['refusal'],
                'point_coverage_proxy':sum(any(normalized(t).casefold() in text for t in p) for p in points)/len(points) if points else None,
                'refusal_cue':any(word in text for word in ('证据不足','未给出','没有提供','没有给出')) if q['refusal'] else None,
                'removed_claims':len(a.get('rejected',[])),'error':a.get('error'),'elapsed_s':a['elapsed_s']})
    summary={}
    for split in ('development','fresh_chapter_check'):
        summary[split]={}
        for method in ('standard','checked'):
            selected=[r for r in rows if r['split']==split and r['method']==method]
            regular=[r for r in selected if not r['refusal']]
            negative=[r for r in selected if r['refusal']]
            summary[split][method]={'completed':len(selected),'answerable_n':len(regular),'refusal_n':len(negative),
                'term_coverage_proxy':statistics.mean(r['point_coverage_proxy'] for r in regular) if regular else None,
                'refusal_cue_n':sum(r['refusal_cue'] for r in negative),'removed_claims':sum(r['removed_claims'] for r in selected),
                'mean_answer_stage_s':statistics.mean(r['elapsed_s'] for r in selected) if selected else None,
                'errors':sum(bool(r['error']) for r in selected)}
    result={'id':target.name,'summary':summary,'cases':rows,'usage':LocalModelSession(target/'inference',caps=CAPS).stats(),
        'limitations':['Four fresh questions share one lecture; no stable/general algorithm claim.',
            'Literal term coverage is a proxy, not accuracy. Refusal cases have a separate denominator.',
            'Development baseline reused verbatim; cached requests do not measure fresh end-to-end latency.'], 'at':now()}
    write_json(target/'report.json',result)
    write_json(ROOT/'research/answer_quality/v2_results.json',result)
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('prepare','run','report'))
    args=parser.parse_args()
    if args.command=='prepare': print(prepare())
    else:
        target=ROOT/read(ROOT/'research/answer_quality/v2_pointer.json')['folder']
        print(json.dumps(asyncio.run(run(target)) if args.command=='run' else report(target),ensure_ascii=False))
