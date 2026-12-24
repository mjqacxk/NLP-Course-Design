import sqlite3

import pytest

from research.local_interruption_recovery import retire_interrupted_embedding, retire_interrupted_request


@pytest.mark.parametrize('kind,output_reserve', [('embedding', 0), ('llm', 3072)])
def test_interrupted_local_request_keeps_all_unknown_usage_and_allows_only_one_explicit_recovery(tmp_path, kind, output_reserve):
    folder = tmp_path / 'index'
    (folder / 'inference/requests').mkdir(parents=True)
    (folder / 'inference/caps.json').write_text('{"requests":10,"input_tokens":100000,"output_tokens":10000}', encoding='utf-8')
    (folder / 'graph').mkdir()
    (folder / 'graph/journal.json').write_text('{"state":"applying"}', encoding='utf-8')
    with sqlite3.connect(folder / 'inference/ledger.sqlite') as db:
        db.execute('CREATE TABLE requests(id TEXT PRIMARY KEY,kind TEXT,state TEXT,input_reserve INT,output_reserve INT,receipt_sha256 TEXT)')
        db.execute('INSERT INTO requests VALUES (?,?,?,?,?,NULL)', ('fixture-request', kind, 'reserved', 8192, output_reserve))
    retire = retire_interrupted_embedding if kind == 'embedding' else lambda *args, **kwargs: retire_interrupted_request(*args, kind=kind, **kwargs)
    value = retire(folder, 'fixture-request', reason='[FIXTURE] verified worker exited', archive_root=tmp_path / 'archives')
    assert value['persistent_totals_before'] == value['persistent_totals_after'] == [1, 8192, output_reserve]
    assert not value['synthetic_response_created'] and value['new_model_requests'] == 0
    with sqlite3.connect(folder / 'inference/ledger.sqlite') as db:
        assert db.execute('SELECT state,input_reserve FROM requests').fetchone() == ('interrupted_unknown', 8192)
        assert db.execute('SELECT count(*) FROM requests WHERE id=?', ('fixture-request',)).fetchone()[0] == 0
    with pytest.raises(ValueError, match='already recorded'):
        retire(folder, 'fixture-request', reason='[FIXTURE] do not repeat', archive_root=tmp_path / 'archives')


def test_an_existing_local_response_requires_receipt_validation_before_retry(tmp_path):
    folder = tmp_path / 'index'
    path = folder / 'inference/requests/already-returned.json'
    path.parent.mkdir(parents=True)
    path.write_text('{"response_json":{}}', encoding='utf-8')
    with pytest.raises(ValueError, match='A receipt exists'):
        retire_interrupted_request(folder, 'already-returned', kind='llm', reason='[FIXTURE] worker stopped', archive_root=tmp_path / 'archives')
    assert not (tmp_path / 'archives').exists()
