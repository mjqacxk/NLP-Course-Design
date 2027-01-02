import json

import httpx
import pytest

from research import confirmation_analysis as analysis
from research import confirmation_study as study
from research.local_reproduction_client_v2 import LocalModelSession
from research.local_secondary_client import SecondaryReaderClient
from research.paper_protocol import content_hash
from research.public_benchmark import ROOT, sha256
from research.reproduction_io import write_json
from research.two_wiki_metrics import official_functions


def fixture_payload():
    return {'question': '[FIXTURE] Who is identified by this source?', 'graph': {},
            'evidence': [{'id': 'S0:0', 'title': 'Fixture source', 'sentence_index': 0,
                          'document_id': 'Fixture source', 'text': '[FIXTURE] The name is Example.'}]}


def fixture_sources():
    return {'fixture-chunk': {'source_index': 0, 'title': 'Fixture source', 'origin_id': 'Fixture source',
                              'sentences': ['[FIXTURE] The name is Example.']}}


def fixture_response(text):
    return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': text}}],
                                    'usage': {'prompt_tokens': 30, 'completion_tokens': 12}})


@pytest.mark.parametrize('source', ['hotpotqa', '2wikimultihopqa'])
def test_incomplete_validation_never_initializes_independent_execution(tmp_path, source):
    write_json(tmp_path / 'research/completion/validation_study_pointer.json', {'id': 'fixture', 'folder': 'data/validation'})
    write_json(tmp_path / 'research/completion/validation_study_status.json', {'id': 'fixture', 'complete': False, 'outcomes': 0})
    with pytest.raises(ValueError, match='Complete all200 validation questions'):
        study.prepare(source, tmp_path)
    assert not (tmp_path / 'data').exists()


def test_second_reader_subset_is_fixed_by_identity_and_type_not_outcomes():
    questions = [{'id': f'fixture-{kind}-{i}', 'type': kind} for kind in ('comparison', 'bridge') for i in range(5)]
    chosen = study.secondary_subset(questions, total=4)
    assert study.secondary_subset(list(reversed(questions)), total=4) == chosen
    assert sum('comparison' in key for key in chosen) == 2
    with pytest.raises(ValueError, match='Insufficient primary questions'):
        study.secondary_subset(questions, total=20)


def test_incorrect_model_identity_is_rejected_before_generation(tmp_path, monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={'model_alias': 'fixture-wrong-model', 'model_path': 'fixture.gguf',
                                        'default_generation_settings': {'n_ctx': 8192}, 'total_slots': 1})

    client = httpx.Client
    monkeypatch.setattr(study.httpx, 'Client', lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs))
    with pytest.raises(ValueError, match='not the pinned'):
        study.verify_runtime('secondary', {'secondary_model': {'file': 'fixture.gguf', 'sha256': 'fixture-only'}}, tmp_path)
    assert len(requests) == 1 and requests[0].method == 'GET' and requests[0].url.path == '/props'


@pytest.mark.parametrize('secondary', [False, True])
async def test_answer_receipts_resume_without_repeating_and_second_reader_has_same_evidence(tmp_path, secondary):
    calls = []

    def respond(request):
        calls.append(request)
        return fixture_response('{"answer":"Example","citations":["S0:0"]}')

    client_class = SecondaryReaderClient if secondary else LocalModelSession
    client = client_class(tmp_path / ('secondary_inference' if secondary else 'inference'),
                          caps={'requests': 1, 'input_tokens': 8192, 'output_tokens': 256}, transport=httpx.MockTransport(respond))
    row = {'question_id': 'fixture', 'method': 'candidate'}
    path = tmp_path / ('secondary' if secondary else 'primary') / 'fixture-candidate.json'
    payload = fixture_payload()
    if secondary:
        original = tmp_path / 'primary' / path.name
        write_json(original, {'payload': payload})
        row['primary_sha256'] = sha256(original)
    result = await study.answer(client, payload, row, path, secondary=secondary)
    assert await study.answer(client, payload, row, path, secondary=secondary) == result
    assert len(calls) == 1 and client.stats()['requests'] == 1
    _, parsed, evidence = analysis.verified_outcome(path, tmp_path, fixture_sources(), secondary=secondary)
    assert parsed['answer'] == 'Example' and evidence == payload['evidence']
    body = json.loads(calls[0].content)
    assert 'reference_answer' not in json.dumps(body) and body['max_tokens'] == 256
    result['payload']['evidence'][0]['text'] = '[FIXTURE] Tampered source text.'
    result['payload_sha256'] = content_hash(result['payload'])
    write_json(path, result)
    with pytest.raises(ValueError, match='not its frozen original sentence'):
        analysis.verified_outcome(path, tmp_path, fixture_sources(), secondary=secondary)


async def test_malformed_real_response_is_retained_and_never_quality_retried(tmp_path):
    calls = []

    def respond(request):
        calls.append(request)
        return fixture_response('[FIXTURE] invalid JSON')

    client = LocalModelSession(tmp_path / 'inference', caps={'requests': 1, 'input_tokens': 8192, 'output_tokens': 256},
                               transport=httpx.MockTransport(respond))
    path = tmp_path / 'primary/fixture-candidate.json'
    row = {'question_id': 'fixture', 'method': 'candidate'}
    first = await study.answer(client, fixture_payload(), row, path)
    assert first['parsed'] is None and 'error' in first and first['raw_answer'] == '[FIXTURE] invalid JSON'
    assert (await study.answer(client, fixture_payload(), row, path)) == first and len(calls) == 1
    _, parsed, _ = analysis.verified_outcome(path, tmp_path, fixture_sources())
    assert parsed is None and client.stats()['states'] == {'success': 1}


async def test_connection_failure_preserves_unknown_reservations_and_stops(tmp_path):
    def respond(request):
        raise httpx.ConnectError('[FIXTURE] connection failed', request=request)

    client = LocalModelSession(tmp_path / 'inference', caps={'requests': 1, 'input_tokens': 8192, 'output_tokens': 256},
                               transport=httpx.MockTransport(respond))
    path = tmp_path / 'primary/fixture-candidate.json'
    with pytest.raises(httpx.ConnectError):
        await study.answer(client, fixture_payload(), {'question_id': 'fixture', 'method': 'candidate'}, path)
    result = json.loads(path.read_text('utf-8'))
    assert result['parsed'] is None and 'error' in result and result['answer_receipt_sha256']
    assert client.stats()['input_tokens_charged'] == 8192 and client.stats()['states'] == {'failed': 1}


@pytest.mark.skipif(
    not (ROOT / 'data/reproduction_local/secondary_benchmark/2wiki-resources/2wikimultihop_evaluate_v1.1.py').exists(),
    reason='Requires optional local 2WikiMultihopQA official scorer',
)
def test_external_scoring_uses_aliases_and_does_not_invent_triple_joint_score():
    evidence = fixture_payload()['evidence']
    reference = {'reference_answer': 'The Example Republic', 'answer_id': 'Qfixture',
                 'supporting_facts': [['Fixture source', 0]], 'gold_documents': ['Fixture source'],
                 'evidences': [['Fixture subject', 'relation', 'Fixture object']], 'evidences_id': []}
    result = analysis.score_row({'answer': 'Exampleland', 'citations': ['S0:0']}, evidence, reference,
                                '2wikimultihopqa', evaluator=official_functions(),
                                aliases={'Qfixture': {'aliases': ['Exampleland'], 'demonyms': []}})
    assert result['answer_f1'] == 1 and result['support_f1'] == 1
    assert result['official_joint_f1'] is None and result['official_evidence_f1'] is None


def test_positive_primary_scores_without_mechanism_evidence_cannot_confirm_improvement():
    records = [{'id': f'fixture-{i}', 'domain': 'fixture-only', 'gold_documents': [f'fixture-source-{i}'],
                'scores': {method: {'answer_f1': 0. if method in ('official', 'simple_title') else 1., 'support_f1': 1.}
                            for method in ('official', 'simple_title', 'candidate', *analysis.ABLATIONS)}} for i in range(24)]
    assert not analysis.effect_checks(records, complete=True)['within_cohort_effect_conditions_met']
    assert not analysis.effect_checks(records, complete=False)['within_cohort_effect_conditions_met']


def test_execution_freezes_without_loading_reference_answers_and_rejects_changed_inputs(tmp_path, monkeypatch):
    for name in study.CODE:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    completion = tmp_path / 'research/completion'
    write_json(completion / 'secondary_model_preselection.json', {'repository': 'fixture-only', 'file': 'fixture.gguf', 'sha256': 'fixture-sha'})
    selected = {'id': 'fixture-candidate', 'spec': {'core_methods': ['official', 'simple_title', 'candidate',
                 *analysis.ABLATIONS, 'bm25', 'bge', 'hyde'], 'reader': {'system': study.STRONG_SYSTEM,
                 'schema': study.ANSWER_SCHEMA, 'max_output_tokens': 256, 'source_limit': 4, 'context_tokens': 4000,
                 'temperature': 0, 'seed': 20261106}, 'model': {}, 'embedding': {}}}
    monkeypatch.setattr(study, 'candidate', lambda *args: (selected, 'fixture-selection-sha'))
    cohort = tmp_path / 'data/fixture-cohort'
    doc = {'id': 'fixture-original', 'title': 'Fixture source', 'text': '[FIXTURE] The name is Example.',
           'sentences': ['[FIXTURE] The name is Example.']}
    write_json(cohort / 'questions.json', [{'id': 'fixture-question', 'type': 'inference',
                                          'question': '[FIXTURE] Who?', 'documents': [doc]}])
    write_json(cohort / 'documents.json', [doc])
    # Deliberately not JSON: the runner must hash but never parse labels.
    (cohort / 'references.json').write_text('[FIXTURE] labels inaccessible to inference', encoding='utf-8')
    sampling = {'candidate_id': selected['id'], 'source': '2wikimultihopqa', 'quotas': {'inference': 1},
                'code_sha256': {name: sha256(tmp_path / name) for name in study.CODE}}
    ident = content_hash(sampling)[:24]
    write_json(cohort / 'protocol.json', {'id': ident, 'spec': sampling})
    manifest = {'id': ident, 'source': '2wikimultihopqa', 'n': 1,
                'sampling_protocol_sha256': sha256(cohort / 'protocol.json'),
                'files': {name: sha256(cohort / name) for name in ('questions.json', 'documents.json', 'references.json')}}
    write_json(cohort / 'dataset.json', manifest)
    write_json(completion / 'confirmation_2wikimultihopqa_pointer.json', {'id': ident, 'folder': cohort.relative_to(tmp_path).as_posix()})
    folder, spec, docs, sources = study.prepare('2wikimultihopqa', root=tmp_path)
    assert spec['inference_reads_references'] is False and len(docs) == len(sources) == 1
    assert study.prepare('2wikimultihopqa', root=tmp_path)[0] == folder
    (cohort / 'questions.json').write_text('[]', encoding='utf-8')
    with pytest.raises(ValueError, match='data bytes changed'):
        study.prepare('2wikimultihopqa', root=tmp_path)
