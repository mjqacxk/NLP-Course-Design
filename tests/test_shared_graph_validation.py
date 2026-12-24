import asyncio

import pytest

from research import shared_graph_validation


def test_answers_are_blocked_until_the_whole_shared_corpus_is_indexed(tmp_path, monkeypatch):
    folder = tmp_path / 'validation'
    folder.mkdir()
    monkeypatch.setattr(shared_graph_validation, 'ROOT', tmp_path)
    monkeypatch.setattr(shared_graph_validation, 'prepare', lambda: (folder, {
        'caps': {'requests': 10, 'input_tokens': 100_000, 'output_tokens': 10_000}},
        [{'document_id': 'first'}, {'document_id': 'second'}], {}))
    with pytest.raises(ValueError, match='All shared validation passages'):
        asyncio.run(shared_graph_validation.run('answers'))
    assert not list((folder / 'inference/requests').glob('*.json'))
