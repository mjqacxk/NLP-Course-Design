"""Complete all remaining course pairs and blind the quality review to citation policy."""
import json
import re
import sys
from pathlib import Path
from research import course_answer_attribution as original
from research.course_answer_attribution import OUT as PRIOR, PARENT, load, save, digest, page, post, GEN, MODEL, METHODS, RULE, CITE, alignment, ROOT, CourseTextIndex, index_folder

OUT = Path(__file__).with_suffix('')
JUDGE = 'http://127.0.0.1:8780'
JUDGE_MODEL = 'qwen25-3b-instruct-q4km'


def freeze():
    old=original.freeze()
    bank=load(PARENT/'protocol.json')
    ids=sorted({r['id'] for r in bank['cases']}-set(old['ids'])-set(bank['answer_sample']))
    assert len(ids)==28 and len(set(ids+old['ids']+bank['answer_sample']))==70
    cfg=dict(ids=ids,discovery=old['ids'],historical=bank['answer_sample'],reader=MODEL,
             index=old['index'],arm=old['arm'],rule=RULE,parent_hash=digest(old),
             primary='strict subanswers, answer_anchor minus original; exact paired randomization by question',
             secondary='question_only, error counts, entire pair; 95% question-cluster bootstrap CI',
             quality='AI reviewer blind to policy allocation; second fixed local model blinded to first ratings and page choices, report agreement and sensitivity separately')
    path=OUT/'protocol.json'
    if path.exists():assert load(path)==cfg
    else:save(path,cfg)
    return cfg


def generate():
    cfg=freeze()
    bank=load(PARENT/'protocol.json')['cases']
    refs={r['id']:r['arms'][cfg['arm']] for r in load(PARENT/'retrieval.json')}
    idx=CourseTextIndex(index_folder(ROOT,cfg['index']))
    content={page(r):r['text'] for r in idx.sources}
    template=load(next(iter(sorted((PRIOR/'responses').glob('*.json')))))['request']
    cache=OUT/'responses';cache.mkdir(exist_ok=True)
    snippets={};rows=[];forms=[]
    for q in bank:
        if q['id'] not in cfg['ids']:continue
        keys=sorted(refs[q['id']],key=lambda k:tuple(map(int,k.split(','))))
        for k in keys:
            if k in snippets:continue
            ids=post(GEN+'/tokenize',dict(content=content[k],add_special=False))['tokens']
            snippets[k]=content[k] if len(ids)<=480 else post(GEN+'/detokenize',dict(tokens=ids[:480]))['content']
        question='\n'.join(f'（{i}）'+p['question'] for i,p in enumerate(q['parts'],1))
        evidence='\n'.join(f'[P{i}] '+snippets[k] for i,k in enumerate(keys,1))
        body={**template,'messages':[template['messages'][0],dict(role='user',content=question+'\n'+evidence)]}
        file=cache/(digest(body)+'.json')
        if not file.exists():save(file,dict(request=body,response=post(GEN+'/v1/chat/completions',body)))
        try:reply=json.loads(load(file)['response']['choices'][0]['message']['content'])
        except ValueError:reply={}
        fields=[]
        for i,p in enumerate(q['parts'],1):
            answer=reply.get(f'a{i}','')
            field=dict(question=p['question'],reference=p['answer'],designated=p['page'],answer=answer,
                       predicted=alignment(p['question'],answer,[snippets[k] for k in keys]))
            fields.append(field)
            forms.append(dict(id=q['id'],part=i,question=p['question'],reference=p['answer'],answer=CITE.sub('',answer)))
        rows.append(dict(id=q['id'],pages=keys,fields=fields,cache=file.name))
        save(OUT/'rows.json',rows);save(OUT/'blind.json',forms)
    assert len(rows)==28


def grade_second():
    import requests
    assert requests.get(JUDGE+'/props',timeout=10).json()['model_alias']==JUDGE_MODEL
    forms=load(OUT/'blind.json')
    assert len(forms)==56
    folder=OUT/'score_only_judge';folder.mkdir(exist_ok=True)
    result={}
    for f in forms:
        payload={k:f[k] for k in ('question','reference','answer')}
        system='依据题目和课程参考答案判断给定学生回答。等价表述可接受；必须答全题目要求且没有实质矛盾。复述问题、空答、答非所问、仅答一部分都计0。忽略引用格式，只判断答案内容。'
        body=dict(model=JUDGE_MODEL,temperature=0,seed=224,max_tokens=32,messages=[
            dict(role='system',content=system),dict(role='user',content=json.dumps(payload,ensure_ascii=False))],
            response_format={'type':'json_schema','json_schema':{'name':'grade','schema':{'type':'object','properties':{
                'score':{'type':'integer','enum':[0,1]}},'required':['score'],'additionalProperties':False}}})
        path=folder/(digest(body)+'.json')
        if not path.exists():save(path,dict(request=body,response=post(JUDGE+'/v1/chat/completions',body)))
        raw=load(path)['response']['choices'][0]['message']['content']
        result.setdefault(str(f['id']),[]).append(json.loads(raw)['score'])
    save(OUT/'second_quality.json',result)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if '--second' in sys.argv:grade_second()
    else:generate()
