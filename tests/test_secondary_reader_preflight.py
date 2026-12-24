import json
import sqlite3

from research import secondary_reader_preflight as preflight


def test_secondary_preparation_freezes_exposed_real_source_slots_without_models_or_gold(tmp_path, monkeypatch):
    original_root = preflight.ROOT
    for name in preflight.CODE:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((original_root / name).read_bytes())
    base = tmp_path / 'data/reproduction_local/development/993574d791e4cd636ed03a31'
    base.mkdir(parents=True)
    questions = [{'id': f'fixture-{i}', 'question': f'[FIXTURE] exposed question{i}?'} for i in range(5)]
    (base / 'questions.json').write_text(json.dumps(questions), encoding='utf-8')
    (base / 'sources.json').write_text(json.dumps({'chunk-fixture': {'title': '[FIXTURE]', 'origin_id': 'fixture-doc',
            'source_index': 1, 'sentences': ['[FIXTURE] actual source sentence.']}}), encoding='utf-8')
    for sub in ('results', 'retrieval'):
        (base / sub).mkdir()
    for row in questions:
        (base / 'results' / (row['id'] + '-official.json')).write_text(json.dumps({'selected_chunks': ['chunk-fixture'],
                'reference_answer': '[FIXTURE] must never enter the reader input'}), encoding='utf-8')
        (base / 'retrieval' / (row['id'] + '.json')).write_text('{"data":{}}', encoding='utf-8')
    with sqlite3.connect(tmp_path / 'data/catalog.sqlite') as db:
        db.execute('CREATE TABLE pages(document_id TEXT,page INT,title TEXT,text TEXT)')
        db.execute('INSERT INTO pages VALUES (?,?,?,?)', ('c2a94755bf8706ff1bc4568b', 33, '[FIXTURE] course', '[FIXTURE] 原文证据。' * 20))
    target = tmp_path / 'research/completion/secondary_model_preselection.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({key: '[FIXTURE]' for key in ('upstream', 'repository', 'revision', 'file', 'sha256', 'quantization')}), encoding='utf-8')
    monkeypatch.setattr(preflight, 'ROOT', tmp_path)
    folder, spec = preflight.prepare()
    inputs = json.loads((folder / 'inputs.json').read_text('utf-8'))
    assert len(inputs) == 6 and [r['language'] for r in inputs] == ['en'] * 5 + ['zh']
    assert 'reference_answer' not in json.dumps(inputs)
    assert spec['final_test_accessed'] is False and not (folder / 'inference').exists()
    assert preflight.prepare()[0] == folder
