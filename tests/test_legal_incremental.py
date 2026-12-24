import asyncio
import json

import pytest

from research import legal_incremental as update


def legal_rows():
    return [{'document_id': f'fixture-{i:02}', 'content': '[FIXTURE] original content'} for i in range(94)]


def test_legal_split_is_the_same_ordered94_documents_and_preserves_both_halves():
    rows = legal_rows()
    documents, prefix, suffix = update.split_documents(rows)
    assert len(prefix) == len(suffix) == 47 and prefix + suffix == list(documents)
    assert not set(prefix) & set(suffix)
    with pytest.raises(ValueError, match='all94 documents'):
        update.split_documents(rows[:-1])
    with pytest.raises(ValueError, match='canonical frozen order'):
        update.split_documents(list(reversed(rows)))


def test_append_cost_subtracts_prefix_without_resetting_historical_requests():
    def cost(n):
        return {'requests': n, 'unknown_requests': 0, 'by_kind': {'llm': {'requests': n,
                'input_tokens_charged': n * 100, 'output_tokens_charged': n * 20, 'request_wall_s': n * 3.}}}
    result = update.cost_difference(cost(17), cost(10))
    assert result['requests'] == 7 and result['by_kind']['llm']['input_tokens_charged'] == 700
    with pytest.raises(ValueError, match='counts decreased'):
        update.cost_difference(cost(9), cost(10))


def test_legal_update_refuses_a_partial_reference_before_creating_a_model_client(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('Model clients must not be created for unfinished references')
    monkeypatch.setattr(update, 'ROOT', tmp_path)
    monkeypatch.setattr(update, 'prepare', lambda: (tmp_path, {}, legal_rows()))
    monkeypatch.setattr(update, 'LocalModelSession', forbidden)
    with pytest.raises(ValueError, match='full Legal reference'):
        asyncio.run(update.advance(4))


def test_legal_progress_keeps_failed_retrieval_probes_visible(tmp_path):
    (tmp_path / 'completed.json').write_text(json.dumps({'all_probes_passed': False}), encoding='utf-8')
    (tmp_path / 'reload_verified.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'batches').mkdir()
    for row in legal_rows():
        (tmp_path / 'batches' / (row['document_id'] + '.json')).write_text(json.dumps({
            'document_id': row['document_id'], 'chunk_ids': [row['document_id']]}), encoding='utf-8')
    state = update.progress(tmp_path, legal_rows())
    assert state['complete'] and state['all_retrieval_probes_passed'] is False
    assert state['indexed_chunks'] == 94
