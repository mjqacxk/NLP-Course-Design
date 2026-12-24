"""Offline integrity and role-accounting audit for the two frozen quality studies."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

from research.answer_quality_study import read, GRADE_SYSTEM
from backend.course_demo import SYSTEM
from backend.evidence_answer import READER_SYSTEM, CHECK_SYSTEM
from backend.evidence_answer_v2 import SYSTEM as V2_SYSTEM
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json


def verify():
    studies=[]
    for pointer in ('pointer.json','v2_pointer.json'):
        folder=ROOT/read(ROOT/'research/answer_quality'/pointer)['folder']
        protocol=read(folder/'protocol.json')
        spec=protocol['spec']
        assert content_hash(spec)[:24]==folder.name
        assert content_hash(read(folder/'questions.json'))==spec['questions_sha256']
        assert all(sha256(ROOT/name)==digest for name,digest in spec['code_sha256'].items())
        roles=Counter()
        inputs=outputs=0
        with closing(sqlite3.connect(folder/'inference/ledger.sqlite')) as db:
            requests=db.execute('SELECT id,kind,state,input_reserve,output_reserve,receipt_sha256 FROM requests').fetchall()
        for key,kind,state,charged_in,charged_out,digest in requests:
            path=folder/'inference/requests'/(key+'.json')
            assert sha256(path)==digest
            receipt=read(path)
            assert content_hash([receipt['endpoint'],receipt['request_json']])==key
            assert receipt['endpoint']=={'llm':'http://127.0.0.1:8777/v1/chat/completions',
                                         'embedding':'http://127.0.0.1:8779/v1/embeddings'}[kind]
            assert state=='success', 'Failed/unknown request must remain visible: '+key
            usage=receipt['response_json']['usage']
            assert charged_in==usage['prompt_tokens'] and charged_out==usage.get('completion_tokens',0)
            inputs+=charged_in;outputs+=charged_out
            role=kind
            if kind=='llm':
                system=next((m['content'] for m in receipt['request_json']['messages'] if m['role']=='system'),'')
                role={SYSTEM:'standard',READER_SYSTEM:'quoted_reader',CHECK_SYSTEM:'claim_verifier',
                      V2_SYSTEM:'source_id_reader',GRADE_SYSTEM:'anonymous_auditor'}.get(system,'graph_retrieval')
                assert receipt['response_json']['choices'][0]['finish_reason']=='stop'
            roles[role]+=1
        manifest={p.relative_to(folder).as_posix():sha256(p) for sub in ('answers','grades','retrieval','inference/requests')
                  for p in (folder/sub).glob('*.json')}
        write_json(folder/'release_manifest.json',{'files':manifest,'version':content_hash(manifest),'at':now()})
        studies.append({'id':folder.name,'request_count':len(requests),'roles':dict(roles),
            'input_tokens':inputs,'output_tokens':outputs,'raw_receipts_verified':len(requests),
            'manifest_version':content_hash(manifest),'files':len(manifest)})
    baseline=read(ROOT/'research/rectification/baseline.json')
    before=read(ROOT/'research/answer_quality/integrity-before.json')
    mismatches=[name for name,digest in baseline['protected_files'].items() if sha256(ROOT/name)!=digest]
    assert not mismatches
    assert sha256(ROOT/'.env')==before['env_sha256']
    assert (ROOT/'research/completion/STOP_LOCAL_WORK').exists()
    # Reproduce an obvious false positive of the anonymous auditor without another call.
    v1=ROOT/read(ROOT/'research/answer_quality/pointer.json')['folder']
    answer=read(v1/'answers/v8-checked.json')
    grade=read(v1/'grades/v8-checked.json')
    literal='困惑度越低越好'
    assert literal in answer['answer'] and any(literal in s['text'] for s in answer['evidence'])
    audit_counterexample={'case':'v8-checked','literal_claim':literal,'present_in_original':True,
        'auditor_called_unsupported':grade['unsupported'],'auditor_reason':grade['reason'],
        'interpretation':'False-positive counterexample; this anonymous auditor is not accepted as a fidelity metric.'}
    write_json(ROOT/'research/answer_quality/auditor-counterexample.json',audit_counterexample)
    result={'at':now(),'studies':studies,'new_local_requests':sum(s['request_count'] for s in studies),
        'input_tokens':sum(s['input_tokens'] for s in studies),'output_tokens':sum(s['output_tokens'] for s in studies),
        'paid_api_requests':0,'protected_files_checked':len(baseline['protected_files']),
        'protected_mismatches':mismatches,'env_unchanged':True,'four_domain_full_still_paused':True,
        'anonymous_fidelity_audit_usable':False,'resume':read(ROOT/'research/answer_quality/resume-check.json')}
    write_json(ROOT/'research/answer_quality/verification.json',result)
    return result


if __name__=='__main__':
    print(json.dumps(verify(),ensure_ascii=False))
