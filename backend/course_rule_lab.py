"""Source-bound computation for three explicit course exercise forms."""

from pathlib import Path
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ConfigDict

from backend.course_text_index import CourseTextIndex, index_folder
from backend.parsing import digest
from research.course_bridge_rules import solve

RULES = {
    'bpe': ('lec4 ', 27, '统计最高频连续字符对', '为 es。'),
    'huffman': ('lec8 ', 34, '合并两个节点权值最小的树', '左右子树根节点权值之和；'),
    'char': ('lec9 ', 43, 'A segment is used as input text.', 'Training data: (segment, next char) pairs'),
    'onehot': ('lec8 ', 24, '最简单的词向量方式是独热码', '中的位置'),
    'bigram': ('lec7 ', 28, 'bigram 模型(一阶马尔科夫假设', '序列称一阶马尔可夫链'),
}
CHAINS = {'bpe_huffman': ('bpe', 'huffman'), 'char_onehot': ('char', 'onehot'), 'bpe_bigram': ('bpe', 'bigram')}
LABELS = {'bpe': 'BPE 最高频合并', 'huffman': '哈夫曼最小权重合并', 'char': '字符级预测标签',
          'onehot': '独热向量位置', 'bigram': '二元语言模型历史'}
INPUT_ERRORS = {
    'Each adjacent character pair must have a positive integer frequency': '字符对必须由两个字符组成，频次为正整数。',
    'The exercise must specify how to break a frequency tie': '最高频次出现并列，请调整频次或明确取舍规则。',
    'The training segment must locate a unique next character': '输入片段必须在训练串中唯一出现，且后面还有一个字符。',
    'Vocabulary must be unique and contain the target': '词表不能有重复字符，并且必须包含监督标签字符。',
    'Huffman exercise weights must be positive integers': '哈夫曼树的权重必须为正整数。',
    'The selected BPE pair must occur in the input prefix': '频次最高的字符对必须出现在前缀中。',
}


class Exercise(BaseModel):
    model_config = ConfigDict(extra='forbid')
    kind: Literal['bpe_huffman', 'char_onehot', 'bpe_bigram']
    pairs: dict[str, int] = Field(default_factory=dict, max_length=64)
    weights: list[int] = Field(default_factory=list, max_length=64)
    sequence: str = Field(default='', max_length=256)
    segment: str = Field(default='', max_length=256)
    vocabulary: str = Field(default='', max_length=256)
    prefix: str = Field(default='', max_length=256)


def source_rules(root, store, names=None):
    from backend.course_text_index import read_json
    version = read_json(Path(root) / 'data/course_text/active.json')['id']
    index = CourseTextIndex(index_folder(root, version))
    result = {}
    for ident, (lecture, page, begin, end) in RULES.items():
        if names is not None and ident not in names:
            continue
        row = next(r for r in index.sources if r['name'].startswith(lecture) and r['page_start'] == page)
        doc = store.document(row['document_id'])
        if (not doc or doc['removed'] or doc['sha256'] != row['document_sha256']
                or digest(Path(doc['path'])) != row['document_sha256']):
            raise ValueError('课件来源已变化，请重新发布索引。')
        start = row['text'].index(begin)
        stop = row['text'].index(end, start) + len(end)
        result[ident] = {'text': row['text'][start:stop], 'source': row,
                         'label': LABELS[ident], 'index_id': version}
    return result


def compute(exercise, rules):
    chain = CHAINS[exercise.kind]
    data = exercise.model_dump(exclude={'kind'})
    if exercise.kind == 'bpe_huffman' and len(exercise.weights) < 1:
        raise ValueError('还需至少一棵树的正整数权重。')
    result = solve(chain, data, rules, {key: rules[key] for key in chain})
    result['chain'] = list(chain)
    result['kind'] = exercise.kind
    result['paid_api_requests'] = 0
    result['model_requests'] = 0
    return result


def rules_router(root, store):
    router = APIRouter(prefix='/api/course-rules')

    @router.get('')
    def sources():
        rules, availability = {}, {}
        for kind, chain in CHAINS.items():
            try:
                rules.update(source_rules(root, store, chain))
                availability[kind] = {'available': True}
            except (ValueError, OSError, KeyError, StopIteration):
                availability[kind] = {'available': False, 'reason': '该练习的课件来源暂不可核对。'}
        return {'available': any(r['available'] for r in availability.values()), 'rules': rules,
                'kinds': list(CHAINS), 'availability': availability,
                'reason': '课程规则来源暂不可核对。' if not rules else ''}

    @router.post('/compute')
    def calculate(exercise: Exercise):
        try:
            return compute(exercise, source_rules(root, store, CHAINS[exercise.kind]))
        except ValueError as error:
            raise HTTPException(409, INPUT_ERRORS.get(str(error), str(error))) from error
        except (OSError, KeyError, StopIteration) as error:
            raise HTTPException(409, '无法核对练习规则与课件来源。') from error

    return router
