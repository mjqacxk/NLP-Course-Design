from research.large_diagnostics import probes
from research.hotpot_model_pilot import write_json


def test_synthetic_date_swap_and_empty_probes_are_kept_separate_from_public_gold(tmp_path):
    q = {'id': 'q', 'question': 'Who was born first, Alice or Bob?', 'type': 'comparison'}
    evidence = [{'id': 'S0:0', 'title': 'Alice', 'sentence_index': 0, 'text': 'Alice (born 1980) is a writer.'},
                {'id': 'S1:0', 'title': 'Bob', 'sentence_index': 0, 'text': 'Bob (born 1960) is a writer.'}]
    write_json(tmp_path / 'questions.json', [q])
    write_json(tmp_path / 'diagnostic_ids.json', ['q'])
    write_json(tmp_path / 'primary/results/q-strong_reader.json', {'evidence': evidence})
    result = probes(tmp_path, {'diagnostics': {'max_date_counterfactuals': 10}})
    assert len(result) == 2 and all(row['synthetic'] for row in result)
    assert result[0]['expected'] == 'insufficient evidence' and not result[0]['evidence']
    assert result[1]['expected'] == 'Alice'
    assert result[1]['original_proof']['answer'] == 'Bob'
    assert result[1]['evidence'][0]['text'] == 'Alice (born 1960) is a writer.'
    assert evidence[0]['text'] == 'Alice (born 1980) is a writer.'
