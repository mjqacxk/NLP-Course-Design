"""Real second-family reader preflight on exposed evidence, never final tests."""

import argparse
import copy
import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import httpx

from research.chronology_study import STRONG_SYSTEM
from research.local_qa_study import parse
from research.local_reproduction_client import ANSWER_SCHEMA
from research.local_secondary_client import ENDPOINT, MODEL, SecondaryReaderClient
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import now, write_json
from research.reproduction_preflight_audit import pack_sentences

CAPS = {'requests': 12, 'input_tokens': 98_304, 'output_tokens': 3072}
CODE = ('research/secondary_reader_preflight.py', 'research/local_secondary_client.py',
        'research/local_reproduction_client.py', 'research/reproduction_preflight_audit.py', 'research/chronology_study.py',
        'research/local_qa_study.py', 'research/reproduction_io.py')


def read(path):
    return json.loads(Path(path).read_text('utf-8'))


def prepare():
    base = ROOT / 'data/reproduction_local/development/993574d791e4cd636ed03a31'
    questions, sources = read(base / 'questions.json'), read(base / 'sources.json')
    files = {name: sha256(ROOT / name) for name in CODE}
    files.update({(base / name).relative_to(ROOT).as_posix(): sha256(base / name) for name in ('questions.json', 'sources.json')})
    inputs = []
    for question in sorted(questions, key=lambda row: row['id'])[:5]:
        result_path = base / 'results' / (question['id'] + '-official.json')
        retrieval = base / 'retrieval' / (question['id'] + '.json')
        result = read(result_path)
        payload = pack_sentences(question['question'], sources, result['selected_chunks'], read(retrieval)['data'])
        if not payload['evidence']:
            raise ValueError('Preflight requires actual original retrieved evidence')
        files.update({path.relative_to(ROOT).as_posix(): sha256(path) for path in (result_path, retrieval)})
        inputs.append({'id': question['id'], 'language': 'en', 'payload': payload, 'origin': 'already-exposed shared-graph development input'})
    document_id, page = 'c2a94755bf8706ff1bc4568b', 33
    with closing(sqlite3.connect((ROOT / 'data/catalog.sqlite').as_uri() + '?mode=ro', uri=True)) as db:
        value = db.execute('SELECT title,text FROM pages WHERE document_id=? AND page=?', (document_id, page)).fetchone()
    if not value or len(value[1].strip()) < 80:
        raise ValueError('Original course OCR is missing; do not substitute synthetic text')
    title, text = value
    inputs.append({'id': 'course-transformer-p33', 'language': 'zh',
                   'origin': {'document_id': document_id, 'pdf_physical_page': page, 'ocr_text_sha256': content_hash(text)},
                   'payload': {'question': '这页课件介绍的主要概念是什么？请依据提供的文字概括，不补写图中的未提供信息。',
                               'graph': {}, 'evidence': [{'id': 'COURSE_P33', 'title': title, 'document_id': document_id,
                                                          'page': page, 'sentence_index': 0, 'text': text}]}})
    model = read(ROOT / 'research/completion/secondary_model_preselection.json')
    identity = {key: model[key] for key in ('upstream', 'repository', 'revision', 'file', 'sha256', 'quantization')}
    spec = {'schema': 'different-family-reader-format-preflight-v1', 'model': identity, 'system': STRONG_SYSTEM,
            'base_schema': ANSWER_SCHEMA, 'answer_output_tokens': 256, 'local_caps': CAPS, 'endpoint': ENDPOINT,
            'runtime_context': 8192, 'source_files': files, 'inputs_sha256': content_hash(inputs),
            'english_inputs': 5, 'chinese_course_inputs': 1, 'independent_effect_result': False,
            'quality_scope': 'complete non-thinking responses, JSON parsing and supplied-citation identity; no entailment or accuracy claim',
            'final_test_accessed': False, 'paid_api_request_cap': 0}
    ident = content_hash(spec)[:24]
    folder = ROOT / 'data/reproduction_local/secondary_preflight' / ident
    if (folder / 'protocol.json').exists():
        if read(folder / 'protocol.json')['spec'] != spec or read(folder / 'inputs.json') != inputs:
            raise ValueError('Frozen secondary reader preflight changed')
    else:
        write_json(folder / 'protocol.json', {'id': ident, 'spec': spec, 'frozen_at': now()})
        write_json(folder / 'inputs.json', inputs)
        for name in CODE:
            target = folder / 'source_original' / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((ROOT / name).read_bytes())
    write_json(ROOT / 'research/completion/secondary_reader_preflight_pointer.json',
               {'id': ident, 'folder': folder.relative_to(ROOT).as_posix()})
    if not (folder / 'summary.json').exists():
        write_json(folder / 'summary.json', {'id': ident, 'state': 'prepared', 'planned': 6, 'outcomes': 0, 'passed': 0, 'paid_api_requests': 0})
    write_json(ROOT / 'research/completion/secondary_reader_preflight.json', read(folder / 'summary.json'))
    return folder, spec


def run():
    folder, spec = prepare()
    if sha256(ROOT / spec['model']['file']) != spec['model']['sha256']:
        raise ValueError('Pinned second-family model bytes changed')
    with httpx.Client(timeout=15, trust_env=False) as health:
        response = health.get('http://127.0.0.1:8780/props')
        response.raise_for_status()
        props = response.json()
    if props.get('model_alias') != MODEL or Path(props['model_path']).resolve() != (ROOT / spec['model']['file']).resolve():
        raise ValueError('The second-family checkpoint is not serving on its dedicated endpoint')
    write_json(folder / 'runtime_props.json', props)
    client = SecondaryReaderClient(folder / 'inference', caps=CAPS)

    def publish(state):
        values = [read(path) for path in (folder / 'results').glob('*.json')]
        summary = {'id': folder.name, 'state': state, 'planned': 6, 'outcomes': len(values),
                   'passed': sum(row['state'] == 'passed' for row in values), 'usage': client.stats(),
                   'with_citations': sum(bool(row.get('parsed', {}).get('citations')) for row in values),
                   'quality_scope': spec['quality_scope'], 'independent_effect_confirmed': False,
                   'paid_api_requests': 0, 'checked_at': now()}
        write_json(folder / 'summary.json', summary)
        write_json(ROOT / 'research/completion/secondary_reader_preflight.json', summary)
        return summary

    publish('running')
    for item in read(folder / 'inputs.json'):
        path = folder / 'results' / (item['id'] + '.json')
        if path.exists():
            if read(path)['state'] != 'passed':
                raise RuntimeError('Failed secondary preflight component retained; inspect before any recovery')
            continue
        schema = copy.deepcopy(ANSWER_SCHEMA)
        schema['properties']['citations']['items'] = {'type': 'string', 'enum': [row['id'] for row in item['payload']['evidence']]}
        began = time.perf_counter()
        result = {'id': item['id'], 'language': item['language'], 'state': 'passed', 'input_sha256': content_hash(item)}
        try:
            output = client.chat([{'role': 'system', 'content': STRONG_SYSTEM},
                                  {'role': 'user', 'content': json.dumps(item['payload'], ensure_ascii=False)}], schema=schema, max_tokens=256)
            result['raw_answer'] = output
            result['parsed'] = parse(output, item['payload']['evidence'])
        except (ValueError, RuntimeError, httpx.HTTPError) as error:
            result.update(state='failed', error=type(error).__name__ + ': ' + str(error))
            result.update(elapsed_s=time.perf_counter() - began, completed_at=now())
            write_json(path, result)
            publish('failed')
            raise
        result.update(elapsed_s=time.perf_counter() - began, completed_at=now())
        write_json(path, result)
        publish('running')
    value = publish('passed')
    if value['outcomes'] != 6 or value['passed'] != 6:
        raise ValueError('The complete six-input secondary preflight is required')
    selected_path = ROOT / 'research/completion/secondary_model_preselection.json'
    selected = read(selected_path)
    selected.update(runtime_verified=True, runtime_verified_at=now(), runtime_preflight_id=folder.name,
                    runtime_quality_scope=spec['quality_scope'])
    write_json(selected_path, selected)
    return value


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'run'))
    args = parser.parse_args()
    if args.command == 'prepare':
        directory, _ = prepare()
        result = read(directory / 'summary.json')
    else:
        result = run()
    print(json.dumps(result, ensure_ascii=False))
