import json

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.checked_release import ReleasedCheckedAnswerService
from backend.reviewed_course import ReviewedCourseDemo
from backend.main import create_app


def test_checked_chat_emits_real_phases_and_persists_diagnostics(tmp_path,monkeypatch):
    monkeypatch.setenv('COURSE_DEMO_ENABLED','true')
    monkeypatch.setenv('MODEL_CALLS_ENABLED','false')
    async def query(self,question,**kwargs):
        await kwargs['on_stage']('retrieval','[FIXTURE] 检索')
        await kwargs['on_stage']('verification','[FIXTURE] 核对')
        return {'answer':'[FIXTURE] 证据不足','citations':[],'scope':{'pages':40},'mode':'mix',
            'method':'fusion','index_id':'fixture','elapsed_s':0.2,'model':'fixture',
            'usage_after':{'requests':0},'timings':{'total_s':0.2},
            'verification':{'retained_claims':0,'removed_claims':1,'automatic':True},
            'answer_policy':'source-bound-claims-v2'}
    monkeypatch.setattr(ReleasedCheckedAnswerService,'query',query)
    monkeypatch.setattr(ReviewedCourseDemo,'status',lambda self:{'enabled':True,'ready':True})
    settings=Settings(root=tmp_path,data_dir=tmp_path/'data')
    with TestClient(create_app(settings)) as client:
        response=client.post('/api/chat',json={'question':'测试问题','answer_policy':'evidence_checked'})
        blocks=[b for b in response.text.split('\n\n') if b]
        kinds=[b.splitlines()[0] for b in blocks]
        assert kinds.index('event: status')<kinds.index('event: token')<kinds.index('event: done')
        start=json.loads(blocks[0].split('data: ')[1])
        saved=client.get('/api/conversations/'+start['conversation_id']).json()[-1]
        assert saved['metadata']['verification']['removed_claims']==1
        assert saved['metadata']['timings']['total_s']==0.2
        assert client.post('/api/chat',json={'question':'测试问题','answer_policy':'invented'}).status_code==422
        assert client.post('/api/chat',json={'question':'测试问题','retrieval':'source','answer_policy':'evidence_checked'}).status_code==400
