"""Screen course composition drafts under full, single-page, and empty evidence."""

import json

from research.course_two_hop import MODEL, REPORT, ROOT, norm, read
from research.four_domain_mini import require_model
from research.local_reproduction_client import STRING, LocalReproductionClient, object_schema
from research.paper_protocol import content_hash
from research.public_benchmark import sha256
from research.reproduction_io import now, write_json
from research.stage5_experiments import run_lock

CAPS = {'requests': 32, 'input_tokens': 262_144, 'output_tokens': 6_144}
OUTPUT_CAP = 192
CONDITIONS = {'both': (0, 1), 'first_only': (0,), 'second_only': (1,), 'empty': ()}
SYSTEM = ('根据提供的课程原文回答题目。对计算题使用课件给定的量，可根据题设计算。'
          'answer填写简短结果，citations填写实际使用的证据ID。缺少必要信息时，'
          'answer填写空字符串，citations填写空数组。不得用模型记忆补全缺失的课件信息。')


def freeze():
    path = REPORT / 'composition_drafts.json'
    preflight = read(REPORT / 'composition_preflight.json')
    if sha256(path) != preflight['draft_sha256']:
        raise ValueError('Composition draft changed after source preflight')
    cases = read(path)
    for case in cases:
        records = [row for row in preflight['anchors'] if row['case_id'] == case['id']]
        evidence = []
        for index, (row, step) in enumerate(zip(records, case['steps'], strict=True), 1):
            source = ROOT / row['ocr_file']
            if sha256(source) != row['ocr_file_sha256']:
                raise ValueError('OCR source changed after preflight')
            text = next(page['text'] for page in read(source) if page['page'] == row['physical_page'])
            if text[row['start']:row['end']] != step['quote']:
                raise ValueError('Anchor no longer matches original text')
            evidence.append({'id': f'E{index}', 'text': text})
        case['evidence'] = evidence
    spec = {'cases_sha256': content_hash(cases), 'model': MODEL, 'conditions': CONDITIONS,
            'system': SYSTEM, 'caps': CAPS, 'output_cap': OUTPUT_CAP,
            'code_sha256': sha256(ROOT / 'research/course_composition_screen.py'),
            'purpose': 'development screening; full answer and citations plus no correct answer under deletion'}
    target = ROOT / 'data/course_design/composition_screens' / content_hash(spec)[:24]
    target.mkdir(parents=True, exist_ok=True)
    return target, spec, cases


def run():
    target, spec, cases = freeze()
    with run_lock(target):
        if not (target / 'protocol.json').exists():
            write_json(target / 'protocol.json', {'id': target.name, 'spec': spec, 'frozen_at': now()})
            write_json(target / 'cases.json', cases)
        elif content_hash(read(target / 'cases.json')) != spec['cases_sha256']:
            raise ValueError('Frozen composition cases changed')
        client = LocalReproductionClient(target / 'inference', caps=CAPS)
        require_model(8777, MODEL)
        rows = []
        for case in cases:
            for condition, indexes in CONDITIONS.items():
                path = target / 'answers' / case['id'] / (condition + '.json')
                evidence = [case['evidence'][index] for index in indexes]
                ids = [frag['id'] for frag in evidence]
                schema = object_schema({'answer': STRING, 'citations': {
                    'type': 'array', 'maxItems': len(ids), 'items': {'type': 'string', 'enum': ids} if ids else STRING,
                }})
                messages = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': json.dumps({
                    'question': case['question'], 'evidence': evidence,
                }, ensure_ascii=False)}]
                # Replaying the same request checks the receipt hash and uses the persistent cache.
                raw = client.chat(messages, schema=schema, max_tokens=OUTPUT_CAP)
                parsed = json.loads(raw)
                if not set(parsed['citations']) <= set(ids):
                    raise ValueError('Returned citation is absent from the input')
                row = {'id': case['id'], 'condition': condition, 'raw': raw, **parsed,
                       'input_sha256': content_hash(messages),
                       'cites_both': set(parsed['citations']) == {'E1', 'E2'},
                       'refused': norm(parsed['answer']) in {'', '证据不足', '信息不足', '无法判断', '无法确定'}}
                if path.exists() and read(path) != row:
                    raise ValueError('Saved outcome differs from original response')
                if not path.exists():
                    write_json(path, row)
                rows.append(row)
                print(case['id'], condition, repr(row['answer']), row['citations'], flush=True)
        status = {'id': target.name, 'folder': target.relative_to(ROOT).as_posix(),
                  'completed': len(rows), 'usage': client.stats(), 'updated_at': now()}
        write_json(target / 'status.json', status)
        write_json(REPORT / 'composition_status.json', status)
    return status


if __name__ == '__main__':
    print(run())
