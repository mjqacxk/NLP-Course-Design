"""Read the frozen composition evidence through two explicit fact slots."""

import json

from research.course_composition_screen import CONDITIONS, OUTPUT_CAP, freeze
from research.course_two_hop import MODEL, REPORT, ROOT, norm, read
from research.four_domain_mini import require_model
from research.local_reproduction_client import STRING, LocalReproductionClient, object_schema
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

CAPS = {'requests': 32, 'input_tokens': 262_144, 'output_tokens': 6_144}
SYSTEM = (
    '根据提供的课程原文回答题目，不得用模型记忆补全缺失的课件信息。'
    '先把解决题目必需的两项具体信息分别填入 first 和 second，每项用短语写入 fact，'
    'source 填支持它的原文ID。信息缺失时 source 和 fact 都写空字符串。'
    '然后按题设把这两项信息组合，进行必要的计算或规则应用，在 answer 填简短最终结果。'
    '注意区分课件原例和题设修改后的计数，区分窗口长度与步长，区分总向量数与保留数。'
    '必要信息缺失则 answer 写空字符串。有证据的一项仍应填写。'
)


def prepare():
    baseline, _, cases = freeze()
    spec = {'baseline': baseline.relative_to(ROOT).as_posix(),
            'baseline_protocol_sha256': sha256(baseline / 'protocol.json'),
            'cases_sha256': content_hash(cases), 'system': SYSTEM,
            'code_sha256': sha256(ROOT / 'research/course_composition_reader.py'),
            'model': MODEL, 'output_cap': OUTPUT_CAP, 'caps': CAPS,
            'interpretation': 'development follow-up after inspecting all baseline answers; independent validation pending'}
    target = ROOT / 'data/course_design/composition_readers' / content_hash(spec)[:24]
    target.mkdir(parents=True, exist_ok=True)
    return target, spec, cases


def request_inputs(case, condition):
    evidence = [case['evidence'][index] for index in CONDITIONS[condition]]
    source = {'type': 'string', 'enum': ['', *[row['id'] for row in evidence]]}
    fact = object_schema({'source': source, 'fact': {'type': 'string', 'maxLength': 60}})
    schema = object_schema({'first': fact, 'second': fact, 'answer': STRING})
    messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps(
        {'question': case['question'], 'evidence': evidence}, ensure_ascii=False)}]
    return messages, schema


def run():
    target, spec, cases = prepare()
    with run_lock(target):
        if not (target / 'protocol.json').exists():
            write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
        client = LocalReproductionClient(target / 'inference', caps=CAPS)
        require_model(8777, MODEL)
        for case in cases:
            for condition in CONDITIONS:
                messages, schema = request_inputs(case, condition)
                raw = client.chat(messages, schema=schema, max_tokens=OUTPUT_CAP)
                parsed = json.loads(raw)
                citations = sorted({parsed[key]['source'] for key in ('first', 'second')
                                    if parsed[key]['source'] and parsed[key]['fact']})
                row = {'id': case['id'], 'condition': condition, 'raw': raw, 'parsed': parsed,
                       'answer': parsed['answer'], 'citations': citations,
                       'input_sha256': content_hash(messages),
                       'cites_both': set(citations) == {'E1', 'E2'},
                       'refused': norm(parsed['answer']) in {'', '证据不足', '信息不足', '无法判断', '无法确定'}}
                path = target / 'answers' / case['id'] / (condition + '.json')
                if path.exists() and read(path) != row:
                    raise ValueError('Fact reader output differs from cached receipt')
                if not path.exists():
                    write_json(path, row)
                print(case['id'], condition, repr(row['answer']), flush=True)
        status = {'id': target.name, 'folder': target.relative_to(ROOT).as_posix(),
                  'completed': len(cases) * len(CONDITIONS), 'usage': client.stats(), 'updated_at': now()}
        write_json(target / 'status.json', status)
        write_json(REPORT / 'composition_reader_status.json', status)
    return status


if __name__ == '__main__':
    print(run())
