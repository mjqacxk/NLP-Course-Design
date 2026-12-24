import asyncio
import json

from backend.evidence_answer_v2 import read_answer
from backend.evidence_ranking import rerank


def test_source_ids_preserve_punctuation_without_model_quote_copy():
    evidence=[{'document_id':'doc','page_start':68,'page_end':68,'text':'A value of one means "let everything through!"'}]
    class Client:
        def __init__(self): self.calls=0
        def chat(self,messages,**kwargs):
            self.calls+=1
            if self.calls==1:
                assert kwargs['schema']['properties']['claims']['items']['properties']['source_ids']['minItems']==1
                return json.dumps({'claims':[{'statement':'值为1表示让所有信息通过。','source_ids':['C1']}],'insufficient':False})
            return json.dumps({'verdicts':[{'claim_id':'A1','verdict':'supported','reason':'英文原文直接说明'}]})
    result=asyncio.run(read_answer(Client(),'1是什么意思？',evidence))
    assert result['claims'][0]['evidence'][0]['quote']==evidence[0]['text']
    assert result['citations']==evidence and '[SOURCE document=doc pages=68-68]' in result['answer']


def test_coverage_rerank_keeps_pool_and_does_not_mutate_sources():
    rows=[{'chunk_id':'a','text':'Transformer uses attention.'}, {'chunk_id':'b','text':'HMM uses Viterbi for decoding.'}]
    result=rerank('HMM Viterbi 解码算法',rows)
    assert [r['chunk_id'] for r in result]==['b','a']
    assert all('rerank' not in r for r in rows)
    assert result[0]['rerank']['subject_coverage']==1


def test_empty_and_punctuation_queries_have_stable_order():
    assert rerank('？？',[])==[]
    rows=[{'text':'one'},{'text':'two'}]
    assert [r['text'] for r in rerank('？？',rows)]==['one','two']
