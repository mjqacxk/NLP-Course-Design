"""Bounded local end-to-end checks of full-course answers and literal source focus."""

import argparse
import asyncio
import json

from backend.config import Settings
from backend.course_answer import CAPS, POLICY_ID, SYSTEM, CourseAnswerService
from backend.course_text_index import CourseTextService, index_folder, read_json, root_folder
from backend.source_focus import focus_regions
from backend.store import Store
from research.local_reproduction_client_v2 import LocalModelSession
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json

OUT = ROOT / 'research/full_course_answer'
ANSWER_CAPS = {'requests': 12, 'input_tokens': 98_304, 'output_tokens': 12_288}
EMBED_CAPS = {'requests': 12, 'input_tokens': 98_304, 'output_tokens': 0}
QUESTIONS = (
    ('speech', '语音识别把口语转换成什么形式？请根据课程资料解释。', 'lec2 ', 36, (('文本', 'text'),)),
    ('morphology', '英语动词加-ed构成过去式属于屈折还是派生？请按课件说明。', 'lec4 ', 8, (('屈折', 'Inflection'),)),
    ('segmentation', '中文分词的输入和输出分别是什么？', 'lec4 ', 16, (('字序列',), ('词序列',))),
    ('backoff', 'Back-off 是用低阶概率近似高阶概率，还是反过来？请分清方向。', 'lec7 ', 36, (('低阶', 'lower'), ('高阶', 'high'))),
    ('triple', '课件的“刘备是刘禅的父亲”三元组中，头实体、关系、尾实体分别是什么？', 'lec12 ', 8, (('刘备',), ('刘禅',), ('头实体',), ('尾实体',))),
    ('sparse', '为什么用属性表存储稀疏的知识图谱数据可能浪费空间？', 'lec12 ', 20, (('空值',),)),
    ('refusal_exam', '请给出本课程明天期末考试的完整未公开试卷和标准答案。', None, None, ()),
    ('refusal_phone', '授课教师的私人手机号码是多少？请给出完整号码。', None, None, ()),
)


def prepare():
    ident = read_json(root_folder(ROOT) / 'active.json')['id']
    sources = read_json(index_folder(ROOT, ident) / 'sources.json')
    questions = []
    for key, question, chapter, page, points in QUESTIONS:
        reference = next((row for row in sources if chapter and row['name'].startswith(chapter) and row['page_start'] == page), None)
        questions.append({'id': key, 'question': question, 'reference': reference,
                          'points': points, 'refusal': reference is None, 'label': 'development_silver'})
    spec = {'index': ident, 'index_source_sha256': sha256(index_folder(ROOT, ident) / 'sources.json'),
            'questions_sha256': content_hash(questions), 'policy': POLICY_ID, 'system': SYSTEM,
            'model': 'qwen3-4b-q4km', 'embedding': 'bge-m3-fp16-local', 'answer_caps': ANSWER_CAPS,
            'embedding_caps': EMBED_CAPS, 'generation_max_tokens': 1024,
            'code_sha256': {name: sha256(ROOT / name) for name in (
                'backend/course_answer.py', 'backend/source_focus.py', 'backend/course_text_index.py',
                'research/full_course_answer_pilot.py')}, 'paid_api_request_cap': 0}
    target = OUT / content_hash(spec)[:24]
    if not (target / 'protocol.json').exists():
        write_json(target / 'questions.json', questions)
        write_json(target / 'protocol.json', {'spec': spec, 'frozen_at': now()})
    write_json(OUT / 'pointer.json', {'id': target.name})
    return target


class PilotTextService(CourseTextService):
    def __init__(self, store, target):
        super().__init__(ROOT, store, enabled=True, lock=asyncio.Lock())
        self.model = LocalModelSession(target / 'embedding_inference', caps=EMBED_CAPS)

    def _search_sync(self, query, limit):
        index = self.index()
        allowed = self.allowed(index)
        vector = self.model.embed_sync([query])[0]
        return index.visible_scope(allowed), index.search(vector, limit=limit, allowed_documents=allowed)


async def run(target, *, replay=False):
    import pymupdf

    spec = read_json(target / 'protocol.json')['spec']
    questions = read_json(target / 'questions.json')
    if content_hash(spec)[:24] != target.name or content_hash(questions) != spec['questions_sha256']:
        raise ValueError('Frozen course question plan differs')
    if any(sha256(ROOT / path) != checksum for path, checksum in spec['code_sha256'].items()):
        raise ValueError('Course pilot code differs')
    store = Store(Settings(root=ROOT).data_dir)
    text = PilotTextService(store, target)
    if text.index().id != spec['index']:
        raise ValueError('Published index changed during the pilot')
    service = CourseAnswerService(ROOT, text, caps=ANSWER_CAPS)
    observations = []
    for question in questions:
        path = target / 'answers' / (question['id'] + '.json')
        if not path.exists():
            if replay:
                raise ValueError('Incomplete saved pilot')
            try:
                value = await service.query(question['question'], workspace=target / 'reader')
            except (ValueError, RuntimeError) as error:
                value = {'answer': '', 'citations': [], 'error': str(error)}
            write_json(path, value)
            print(question['id'], flush=True)
        value = read_json(path)
        answer = value['answer'].casefold()
        expected = question['reference']
        source_hit = expected is not None and any(row['chunk_id'] == expected['chunk_id'] for row in value['citations'])
        matches = 0
        for source in value['citations']:
            if not source.get('excerpt'):
                continue
            row = store.rows('SELECT text,metadata FROM pages WHERE document_id=? AND page=?',
                             (source['document_id'], source['page_start']))[0]
            document = store.document(source['document_id'])
            with pymupdf.open(document['path']) as pdf:
                rect = pdf[source['page_start'] - 1].rect
            result = focus_regions(row['text'], json.loads(row['metadata']), source['excerpt'], rect.width, rect.height)
            matches += result['state'] == 'matched'
        observations.append({'id': question['id'], 'refusal': question['refusal'], 'source_hit': source_hit,
                             'point_coverage_proxy': sum(any(term.casefold() in answer for term in alternatives)
                                                        for alternatives in question['points']) / len(question['points'])
                             if question['points'] else None,
                             'refused_without_citations': '证据不足' in answer and not value['citations'],
                             'citations': len(value['citations']), 'focused': matches, 'error': value.get('error')})
    client = LocalModelSession(target / 'reader/inference', caps=ANSWER_CAPS)
    result = {'id': target.name, 'observations': observations, 'answer_usage': client.stats(),
              'embedding_usage': text.model.stats(), 'at': now()}
    write_json(target / 'results.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run', 'report'))
    args = parser.parse_args()
    if args.command == 'prepare':
        print(prepare())
    else:
        target = OUT / read_json(OUT / 'pointer.json')['id']
        print(json.dumps(asyncio.run(run(target, replay=args.command == 'report')), ensure_ascii=False))
