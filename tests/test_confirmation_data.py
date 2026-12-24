import json
import zipfile
from urllib.parse import parse_qs

import httpx
import pytest

from research import confirmation_data as confirmation
from research import confirmation_acquisition as acquisition
from research.public_benchmark import ROOT, sha256


def row(ident='fixture-new', title='Fixture new source', question='[FIXTURE] What new fact does the independent source establish?', kind='bridge'):
    return {'id': ident, 'question': question, 'type': kind, 'level': 'fixture', 'answer': '[FIXTURE] fact',
            'context': {'title': [title], 'sentences': [['[FIXTURE] Original evidence in ' + title + '.']]},
            'supporting_facts': {'title': [title], 'sent_id': [0]}}


def test_incomplete_validation_prevents_any_new_test_directory_or_network(tmp_path):
    folder = tmp_path / 'research/completion'
    folder.mkdir(parents=True)
    (folder / 'validation_study_pointer.json').write_text('{"id":"fixture","folder":"data/validation"}', encoding='utf-8')
    (folder / 'validation_study_status.json').write_text('{"id":"fixture","complete":false,"outcomes":0}', encoding='utf-8')
    with pytest.raises(ValueError, match='Complete all200 validation questions'):
        acquisition.run('hotpotqa', root=tmp_path)
    assert not (tmp_path / 'data').exists()


def test_selection_blocks_every_previous_candidate_source_even_if_not_previously_selected():
    prior = [row('fixture-old', title='Historical distractor', question='[FIXTURE] When did an unrelated historical event occur?')]
    values = [row('fixture-blocked', title='Historical distractor', question='[FIXTURE] Whose unrelated birthplace was queried?'), row()]
    selected, rejected, audit = confirmation.select_rows(values, prior, quotas={'bridge': 1}, seed='fixture')
    assert [item['id'] for item in selected] == ['fixture-new']
    assert rejected == [{'id': 'fixture-blocked', 'reason': 'previous_candidate_title'}]
    assert audit['all_rejected_candidate_rows_remain_exposed'] and audit['accessed_candidate_rows'] == 2


def test_selected_questions_keep_publisher_answers_separate_and_quotas_never_shrink():
    selected, _, _ = confirmation.select_rows([row()], [], quotas={'bridge': 1}, seed='fixture')
    assert selected[0]['reference']['reference_answer'] == '[FIXTURE] fact'
    with pytest.raises(ValueError, match='Insufficient untouched source-disjoint rows'):
        confirmation.select_rows([row()], [], quotas={'bridge': 2}, seed='fixture')


def test_source_disjointness_also_matches_html_equivalent_paragraphs():
    prior = row('fixture-old', title='Old HTML title', question='[FIXTURE] Previous distinct query?')
    prior['context']['sentences'] = [['[FIXTURE] A &amp; B factual paragraph.']]
    new = row()
    new['context']['sentences'] = [['[FIXTURE] A & B factual paragraph.']]
    with pytest.raises(ValueError, match='Insufficient untouched'):
        confirmation.select_rows([new], [prior], quotas={'bridge': 1}, seed='fixture')


def test_external_reference_retains_publisher_alias_identity_and_reasoning_triples():
    original = row(kind='bridge-comparison')
    original['_id'] = original.pop('id')
    original.update(answer_id='Qfixture', evidences=[['Fixture entity', 'relation', 'Fixture fact']], evidences_id=[])
    selected, _, _ = confirmation.select_rows([original], [], quotas={'bridge_comparison': 1}, seed='fixture', source='2wikimultihopqa')
    reference = selected[0]['reference']
    assert reference['answer_id'] == 'Qfixture' and reference['evidences'] == original['evidences']
    assert selected[0]['domain'] == '2wikimultihopqa' and selected[0]['type'] == 'bridge_comparison'


def test_projected_sample_size_is_fixed_before_test_and_does_not_silently_exceed_cap(monkeypatch):
    def simulate(records, target):
        return {'ready': True, 'target': target, 'scenarios': {'official': {'approximate_mde80': .06}, 'simple_title': {'approximate_mde80': .05}}}
    monkeypatch.setattr(confirmation, 'planning_simulation', simulate)
    target, _ = confirmation.choose_sample_size([])
    assert target == 720 and target % 2 == 0
    with pytest.raises(ValueError, match='before any final test access'):
        confirmation.choose_sample_size([], maximum=600)


def test_public_page_validation_rejects_truncation_or_a_different_dataset_revision():
    payload = {'num_rows_total': 1000, 'rows': [{'row_idx': i, 'truncated_cells': []} for i in range(100)]}
    acquisition.validate_page(payload, {'revision': 'fixture'}, {'revision': 'fixture', 'total': 1000}, 0)
    payload['rows'][0]['truncated_cells'] = ['context']
    with pytest.raises(ValueError, match='partial, truncated'):
        acquisition.validate_page(payload, {'revision': 'fixture'}, {'revision': 'fixture', 'total': 1000}, 0)


def test_offline_external_acquisition_splits_references_and_resumes_without_reopening_new_rows(tmp_path, monkeypatch):
    for name in acquisition.CODE:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    original = row(kind='inference')
    original['_id'] = original.pop('id')
    original.update(answer_id='Qfixture', evidences=[['Fixture subject', 'relation', 'Fixture object']], evidences_id=[])
    resource = tmp_path / 'data/fixture-external-resources'
    resource.mkdir(parents=True)
    archive = resource / 'data_ids_april7.zip'
    with zipfile.ZipFile(archive, 'w') as output:
        output.writestr('dev.json', json.dumps([original]))
    completion = tmp_path / 'research/completion'
    completion.mkdir(exist_ok=True)
    metadata = {'folder': resource.relative_to(tmp_path).as_posix(), 'files': {'data_ids_april7.zip': sha256(archive)}}
    (completion / 'secondary_benchmark_resources.json').write_text(json.dumps(metadata), encoding='utf-8')
    # This test isolates acquisition after its gate; the separate incomplete-
    # validation test asserts the real gate refuses to reach this point.
    frozen = {'id': 'fixture-final-candidate', 'spec': {'external_type_quotas': {'inference': 1},
               'sampling_seed': 'fixture', 'whole_passage_max_cl100k_tokens': 1000}}
    monkeypatch.setattr(acquisition, 'candidate', lambda *args: (frozen, 'fixture-selection-sha'))
    first = acquisition.run('2wikimultihopqa', root=tmp_path)
    assert first['n'] == 1 and first['model_requests'] == 0
    pointer = json.loads((completion / 'confirmation_2wikimultihopqa_pointer.json').read_text('utf-8'))
    folder = tmp_path / pointer['folder']
    questions = json.loads((folder / 'questions.json').read_text('utf-8'))
    references = json.loads((folder / 'references.json').read_text('utf-8'))
    assert 'reference_answer' not in json.dumps(questions) and references['fixture-new']['answer_id'] == 'Qfixture'
    assert acquisition.run('2wikimultihopqa', root=tmp_path)['files'] == first['files']
    (folder / 'references.json').write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='Frozen independent questions or references changed'):
        acquisition.run('2wikimultihopqa', root=tmp_path)


def test_hotpot_reads_only_a_fixed_candidate_block_and_preserves_later_unread_pages(tmp_path, monkeypatch):
    (tmp_path / 'protocol.json').write_text('{"fixture":true}', encoding='utf-8')
    requested = []

    def respond(request):
        offset = int(parse_qs(request.url.query.decode())['offset'][0])
        requested.append(offset)
        return httpx.Response(200, headers={'x-revision': 'fixture-revision'}, json={
            'num_rows_total': 4000, 'rows': [{'row_idx': index, 'truncated_cells': [], 'row': {'id': f'fixture-{index}'}}
                                          for index in range(offset, offset + 100)]})

    actual_client = httpx.Client
    monkeypatch.setattr(acquisition.httpx, 'Client', lambda **kwargs: actual_client(transport=httpx.MockTransport(respond), **kwargs))
    monkeypatch.setattr(acquisition.time, 'sleep', lambda *args: None)
    spec = {'seed': 'fixture', 'source_range': {'start': 0, 'stop': 4000},
            'dataset': {'repository': 'fixture-only', 'config': 'fixture', 'split': 'train', 'revision': 'fixture-revision', 'total': 4000}}
    rows, progress = acquisition.acquire_hotpot(tmp_path, spec, max_pages=32)
    assert len(requested) == 32 and len(rows) == 3200
    assert progress['sampling_checkpoint'] and progress['unread_pages_remain']
    rows, progress = acquisition.acquire_hotpot(tmp_path, spec, max_pages=1)
    assert len(requested) == 33 and len(rows) == 3300 and not progress['sampling_checkpoint']


@pytest.mark.parametrize('change', ['implementation', 'exposure_bank', 'dataset'])
def test_prepared_sampling_plan_cannot_reset_after_inputs_change(tmp_path, monkeypatch, change):
    for name in acquisition.CODE:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    completion = tmp_path / 'research/completion'
    completion.mkdir(exist_ok=True)
    resource = completion / 'secondary_benchmark_resources.json'
    resource.write_text('{"folder":"fixture-only","files":{}}', encoding='utf-8')
    frozen = {'id': 'fixture-candidate', 'spec': {'external_type_quotas': {'inference': 1},
               'sampling_seed': 'fixture', 'whole_passage_max_cl100k_tokens': 1000}}
    monkeypatch.setattr(acquisition, 'candidate', lambda *args: (frozen, 'fixture-protocol-sha'))
    folder, _ = acquisition.prepare('2wikimultihopqa', root=tmp_path)
    pointer = completion / 'confirmation_2wikimultihopqa_pointer.json'
    original_pointer, original_protocol = pointer.read_bytes(), (folder / 'protocol.json').read_bytes()
    if change == 'implementation':
        (tmp_path / acquisition.CODE[0]).write_text('# Changed fixture implementation', encoding='utf-8')
    elif change == 'exposure_bank':
        bank = completion / 'related_work/exposed_examples.json'
        bank.parent.mkdir(parents=True)
        bank.write_text('{"fixture":"newly exposed examples"}', encoding='utf-8')
    else:
        resource.write_text('{"folder":"different-fixture-only","files":{}}', encoding='utf-8')
    with pytest.raises(ValueError, match='An accessed independent sampling plan cannot change'):
        acquisition.prepare('2wikimultihopqa', root=tmp_path)
    assert pointer.read_bytes() == original_pointer
    assert (folder / 'protocol.json').read_bytes() == original_protocol
    assert [path for path in folder.parent.iterdir()] == [folder]
