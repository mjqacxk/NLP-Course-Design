"""Production explanation regressions, independent of live model quality."""
import asyncio
import json
from types import SimpleNamespace

import pymupdf
import pytest

from backend.course_explanation import (EXPLANATION_POLICY, comparison_subjects, concept_corrections, evidence_passages,
                                        explanation_pages, parse_explanation, ranked_comparison_pages,
                                        comparison_citation_corrections, retain_supported_sections,
                                        coverage_corrections, source_detail_corrections, subject_pattern)
from backend.course_parts import CoursePartsAnswerService
from backend.source_state import valid_sources
from backend.store import Store


@pytest.fixture
def reader(tmp_path, monkeypatch):
    store = Store(tmp_path / 'data')
    path = tmp_path / 'lesson.pdf'
    with pymupdf.open() as pdf:
        for _ in range(2):
            pdf.new_page().insert_text((40, 50), 'BERT uses masked language modeling.')
        pdf.save(path)
    doc = store.register(path)
    store.execute("UPDATE documents SET status='parsed',page_count=2 WHERE id=?", (doc['id'],))
    sources = [{'document_id': doc['id'], 'document_sha256': doc['sha256'],
                'name': 'lesson.pdf', 'title': 'BERT', 'chunk_id': f'bert-p{page}',
                'page_start': page, 'page_end': page, 'text': 'BERT uses masked language modeling.',
                'url': f"/api/documents/{doc['id']}/file#page={page}"} for page in (1, 2)]
    index = SimpleNamespace(id='snapshot', sources=sources,
        visible_scope=lambda allowed: {'id': 'snapshot', 'pages': 2, 'documents': len(allowed)})

    async def search(question, limit=12):
        return index.visible_scope({doc['id']}), sources

    text = SimpleNamespace(store=store, lock=asyncio.Lock(), index=lambda: index, search=search,
        allowed=lambda current: {r['document_id'] for r in valid_sources(store, current.sources)})
    client = SimpleNamespace(calls=0, after_chat=None, last_call={}, messages=None,
        response={'sections': [{'text': 'BERT 通过预测被遮盖的词学习上下文表示。', 'citations': ['C1']}],
                  'supplement': '可以把它理解为根据上下文完成填空。', 'limitation': ''})

    def chat(messages, **kwargs):
        client.calls += 1
        client.messages = messages
        client.last_call = {'requests': int(client.calls == 1), 'input_tokens_charged': 80 if client.calls == 1 else 0,
                            'output_tokens_charged': 30 if client.calls == 1 else 0}
        if client.after_chat:
            client.after_chat()
        return json.dumps(client.response, ensure_ascii=False)

    client.chat = chat
    client.stats = lambda: {'requests': int(client.calls > 0), 'input_tokens_charged': 80 if client.calls else 0,
                            'output_tokens_charged': 30 if client.calls else 0}
    monkeypatch.setattr('backend.course_explanation.RuntimeModelSession', lambda *a, **kw: client)
    return CoursePartsAnswerService(tmp_path, text, explain=True), client, sources, store, path


@pytest.mark.asyncio
async def test_paraphrase_is_published_as_explanation_without_quote_repair(reader, monkeypatch):
    service, client, sources, _, _ = reader
    async def forbidden(*a, **kw):
        raise AssertionError('Conversational answers must not be downgraded to quotes')
    monkeypatch.setattr('backend.answer_release.repair_citations', forbidden)
    result = await service.query('BERT是什么')
    assert '预测被遮盖的词' in result['answer'] and sources[0]['text'] not in result['answer']
    assert '可核对的课件原文' not in result['answer']
    assert result['release_policy'] == EXPLANATION_POLICY
    assert result['citation_validation'] == 'explanation_source_bound'
    assert result['grounding']['semantic_verification'] is False
    assert len(result['citations']) == 1
    supplement = result['answer'].split('**补充理解（通用知识）**')[1]
    assert '[SOURCE' not in supplement
    assert client.calls == 1 and result['usage_total']['requests'] == 1
    assert result['answer_cache_hit'] is False
    again = await service.query('BERT是什么')
    assert again['answer_cache_hit'] and again['usage_total']['requests'] == 0


@pytest.mark.asyncio
async def test_explicit_page_explanations_stay_within_requested_page(reader):
    service, client, _, _, _ = reader
    result = await service.query('只根据《lesson.pdf》第2页解释BERT是什么？')
    assert '预测被遮盖的词' in result['answer']
    assert {row['page_start'] for row in result['evidence']} == {2}
    assert {row['page_start'] for row in result['citations']} == {2}
    assert result['release_policy'] == EXPLANATION_POLICY
    missing = await service.query('只根据《lesson.pdf》第999页解释BERT是什么？')
    assert missing['citations'] == [] and missing['usage_total']['requests'] == 0
    assert client.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('change', ['archive', 'change_file', 'switch_index'])
async def test_sources_are_revalidated_after_generation(reader, change):
    service, client, sources, store, path = reader
    def mutate():
        if change == 'archive':
            store.execute('UPDATE documents SET removed=1 WHERE id=?', (sources[0]['document_id'],))
        elif change == 'change_file':
            path.write_bytes(path.read_bytes() + b' changed')
        else:
            service.text.index().id = 'another-index'
    client.after_chat = mutate
    with pytest.raises(ValueError, match='归档或变更|索引已切换'):
        await service.query('BERT是什么')


@pytest.mark.asyncio
async def test_empty_retrieval_does_not_generate_or_invent_background(reader):
    service, client, _, _, _ = reader
    service.text.index().sources.clear()
    result = await service.query('无相关资料的问题')
    assert '证据不足' in result['answer'] and not result['citations']
    assert client.calls == result['usage_total']['requests'] == 0


@pytest.mark.parametrize('section,supplement', [
    ({'text': 'Explanation', 'citations': ['C99']}, ''),
    ({'text': 'Explanation', 'citations': []}, ''),
    ({'text': 'Invented [SOURCE document=fake pages=1-1]', 'citations': ['C1']}, ''),
    ({'text': 'Explanation', 'citations': ['C1']}, 'Invented [C1]'),
])
def test_invalid_reference_cannot_be_silently_attached(reader, section, supplement):
    with pytest.raises(ValueError):
        parse_explanation(json.dumps({'sections': [section], 'supplement': supplement, 'limitation': ''}), reader[2])


def test_ocr_joined_mechanism_is_kept_and_section_expansion_is_scoped():
    def row(page, text, doc='doc', title='Topic'):
        return {'document_id': doc, 'chunk_id': f'{doc}-{page}', 'page_start': page, 'title': title, 'text': text}
    primary = row(10, 'Topic\nSummary of how the mechanism works.')
    joined = row(11, 'Topic\nInputgate(it):decideswhichvaluesweupdate.')
    foreign = row(12, 'Topic\n决定传递什么信息。', doc='other')
    distant = row(50, 'Topic\n决定传递什么信息。')
    other_section = row(13, 'Other\n决定传递什么信息。', title='Other')
    selected = explanation_pages('解释概念是什么', [primary], [primary, joined, foreign, distant, other_section])
    assert [r['chunk_id'] for r in selected] == ['doc-10', 'doc-11']


@pytest.mark.asyncio
async def test_concept_revision_preserves_explanation_and_counts_both_calls(reader):
    service, client, _, _, _ = reader
    good = {'sections': [{'text': 'LSTM通过门控机制有选择地保留远距离信息。', 'citations': ['C1']}],
            'supplement': '', 'limitation': ''}
    bad = {**good, 'sections': [{'text': 'LSTM有四个门。LSTM解决了梯度消失。', 'citations': ['C1']}]}
    def chat(messages, **kwargs):
        client.calls += 1
        if client.calls == 2:
            assert messages[-2]['role'] == 'assistant'
            assert json.loads(messages[-2]['content']) == bad
            assert 'three gates' in messages[-1]['content']
        client.last_call = {'requests': 1, 'input_tokens_charged': 80, 'output_tokens_charged': 30}
        return json.dumps(bad if client.calls == 1 else good)
    client.chat = chat
    result = await service.query('LSTM是什么')
    assert client.calls == result['usage_total']['requests'] == 2
    assert result['usage_total']['input_tokens_charged'] == 160
    assert result['grounding']['concept_correction_applied'] is True
    assert '四个门' not in result['answer']
    assert '有选择地保留远距离信息' in result['answer']  # Prose survives correction.


@pytest.mark.asyncio
async def test_failed_concept_revision_is_bounded_and_never_published(reader):
    service, client, _, _, _ = reader
    client.response['sections'][0]['text'] = 'LSTM有四个门。'
    with pytest.raises(ValueError, match='未能校正'):
        await service.query('LSTM是什么')
    assert client.calls == 2
    assert not list((service.root / 'data/runtime_answers').glob('**/answers/*.json'))


def test_concept_guard_distinguishes_mitigation_and_negative_claims():
    raw = json.dumps({'sections': [{'text': 'LSTM有助于缓解梯度消失。不完全消除梯度消失。不能保证完全消除梯度问题或解决梯度爆炸。',
                                    'citations': ['C1']}], 'supplement': '', 'limitation': ''})
    assert concept_corrections('LSTM是什么', raw) == []


def test_bert_keyword_pass_can_still_trigger_concept_revision():
    raw = json.dumps({'sections': [{'text': 'MLM 和 NSP。NSP 判断两句是否来自同一段落。', 'citations': ['C1']}],
                      'supplement': 'BERT还使用文本填充和文档旋转。', 'limitation': ''})
    assert len(concept_corrections('BERT的两项预训练任务是什么？', raw)) == 2


def test_answer_cites_two_distinct_spans_on_the_same_page(reader):
    original = 'First verified passage ' + 'a' * 240 + '\nSecond verified passage ' + 'b' * 240
    source = {**reader[2][0], 'text': original}
    passages = evidence_passages([source])
    assert len(passages) == 2
    raw = json.dumps({'sections': [{'text': '第一条解释', 'citations': ['C1']},
                                   {'text': '第二条解释', 'citations': ['C2']}],
                      'supplement': '', 'limitation': ''})
    answer, citations = parse_explanation(raw, passages)
    assert citations == passages
    assert len({row['citation_id'] for row in citations}) == 2
    for row in citations:
        assert row['excerpt'] == original[row['excerpt_start']:row['excerpt_end']]
        assert f"span={row['citation_id']}" in answer


def test_comparison_alternates_distinct_pages_and_preserves_single_topic_questions(reader):
    assert comparison_subjects('RNN 和 LSTM 有什么区别？') == ('RNN', 'LSTM')
    assert comparison_subjects('BERT 和 GPT 的区别是什么') == ('BERT', 'GPT')
    assert comparison_subjects('RNN vs. LSTM') == ('RNN', 'LSTM')
    assert comparison_subjects('介绍BERT和GPT') == ()
    a, b = reader[2]
    duplicate = {**a, 'chunk_id': 'duplicate', 'text': a['text'] + '\nPage 20'}
    different = {**b, 'text': 'Different evidence'}
    assert ranked_comparison_pages([[a, duplicate], [different]], []) == [a, different]


def test_comparison_citation_check_resolves_course_aliases_and_ignores_the_intro():
    passages = [{'excerpt': '隐马尔可夫模型描述隐藏状态与观察状态的联合分布。'},
                {'excerpt': '条件随机场直接建模给定输入时输出的条件分布。'}]
    raw = json.dumps({'sections': [
        {'text': 'HMM和CRF的主要区别在于建模方式。HMM描述联合分布。', 'citations': ['C1']},
        {'text': 'CRF建模条件分布。', 'citations': ['C2']}]})
    assert comparison_citation_corrections(raw, passages, ('HMM', 'CRF')) == []
    swapped = raw.replace('"C2"', '"C1"')
    assert comparison_citation_corrections(swapped, passages, ('HMM', 'CRF'))


def test_comparison_subject_anchors_do_not_mix_bert_with_bart():
    assert subject_pattern('BERT').search('BERT 使用编码器')
    assert not subject_pattern('BERT').search('BART 使用去噪自编码器')
    assert subject_pattern('HMM').search('隐马尔可夫模型')


def test_comparison_subjects_find_course_aliases_and_output_questions():
    assert comparison_subjects('逐词词性标注与成分句法分析的输出单位有什么区别？') == ('词性标注', '成分句法分析')
    assert comparison_subjects('信息检索和自动摘要可以都以用户查询为条件，但它们分别返回什么？') == ('信息检索', '自动摘要')
    assert subject_pattern('掩码词预测').search('Predict the masked word')
    assert subject_pattern('下一句预测').search('上下句检测')


def test_publication_keeps_valid_sections_when_another_section_fails_revision():
    raw = json.dumps({'sections': [
        {'text': 'LSTM有四个门。', 'citations': ['C1']},
        {'text': '输入门控制候选信息写入细胞状态。', 'citations': ['C2']}],
        'supplement': '', 'limitation': ''})
    filtered, removed = retain_supported_sections('LSTM是什么', raw, [], ())
    assert len(removed) == 1 and removed[0]['section'] == 1
    assert json.loads(filtered)['sections'] == [{'text': '输入门控制候选信息写入细胞状态。', 'citations': ['C2']}]


def test_hmm_emission_direction_is_checked_separately_from_citation_identity():
    raw = json.dumps({'sections': [{'text': '观察状态到隐藏状态的概率由发射矩阵B定义。', 'citations': ['C1']}],
                      'supplement': '', 'limitation': ''})
    assert concept_corrections('什么是隐马尔可夫模型？', raw)


def test_lstm_completeness_uses_only_mechanisms_present_in_the_selected_evidence():
    raw = json.dumps({'sections': [{'text': 'LSTM 用输入门和遗忘门选择信息。', 'citations': ['C1']}]})
    passages = [{'excerpt': 'Inputgate: decide which values to update. Forget gate: retain old state.'}]
    assert coverage_corrections('LSTM是什么', raw, passages, ()) == []
    passages.append({'excerpt': 'Outputgate: decide what to output.'})
    assert '输出门' in coverage_corrections('LSTM是什么', raw, passages, ())[0]
    assert coverage_corrections('LSTM的输入门是什么', raw, passages[:1], ()) == []


def test_unrequested_numeric_example_is_repaired_but_probability_questions_keep_numbers():
    raw = json.dumps({'sections': [{'text': '云的初始状态概率是0.25。', 'citations': ['C1']}]})
    assert source_detail_corrections('HMM是什么', raw, [])
    assert source_detail_corrections('云的初始状态概率是多少', raw, []) == []


def test_cbow_prediction_and_hmm_parameter_list_have_specific_repairs():
    raw = json.dumps({'sections': [{'text': 'CBOW 固定为两个上下文词，并计算相似度来预测中间词的向量。', 'citations': ['C1']}]})
    assert len(source_detail_corrections('什么是 CBOW', raw, [])) == 2
    raw = json.dumps({'sections': [{'text': 'HMM 三要素是隐藏状态、观测状态和概率关系。', 'citations': ['C1']}]})
    assert source_detail_corrections('HMM是什么', raw, [])


def test_example_window_does_not_erase_a_correct_cbow_definition():
    raw = json.dumps({'sections': [{'text': 'CBOW通过预测中心词来学习词向量。例如，给定上下文中的两个相邻词语预测中间词。', 'citations': ['C1']}]})
    assert source_detail_corrections('什么是CBOW', raw, []) == []


def test_sentence_filter_preserves_correct_mechanism_in_the_same_paragraph():
    raw = json.dumps({'sections': [{'text': 'LSTM有四个门。输入门控制候选信息写入细胞状态。', 'citations': ['C1']},
                                  {'text': '输入门控制候选信息写入细胞状态。', 'citations': ['C1']}],
                      'supplement': '', 'limitation': ''})
    filtered, removed = retain_supported_sections('LSTM是什么', raw, [], ())
    assert json.loads(filtered)['sections'] == [{'text': '输入门控制候选信息写入细胞状态。', 'citations': ['C1']}]
    assert len(removed) == 1 and removed[0]['text'] == 'LSTM有四个门。'


def test_schema_capped_section_ends_on_a_complete_sentence(reader):
    raw = json.dumps({'sections': [{'text': '合并最高频字符对并反复更新词表。' + '不完整' * 100, 'citations': ['C1']}],
                      'supplement': '', 'limitation': ''})
    answer, _ = parse_explanation(raw, reader[2])
    assert '不完整' not in answer and answer.startswith('合并最高频字符对并反复更新词表。')


def test_concept_context_prefers_explanations_over_parameter_count_summary():
    primary = {'document_id': 'doc', 'chunk_id': 'summary', 'page_start': 10,
               'title': 'Topic', 'text': 'Topic\nNumber of parameters: 4 x h x (h+x)'}
    mechanism = {**primary, 'chunk_id': 'mechanism', 'page_start': 9,
                 'text': 'Topic\nInputgate(it):decideswhichvaluesweupdate.'}
    assert explanation_pages('解释这个概念', [primary], [primary, mechanism])[0] == mechanism
    assert explanation_pages('解释这个概念的参数量', [primary], [primary, mechanism])[0] == primary


def test_teaching_reader_keeps_receipts_and_rejects_other_model_aliases(tmp_path):
    import httpx
    from backend.course_reader import CourseReaderSession, ENDPOINT, MODEL
    def respond(request):
        body = json.loads(request.content)
        assert str(request.url) == ENDPOINT + '/v1/chat/completions'
        assert body['model'] == MODEL and body['repeat_penalty'] == 1.12
        return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': '{}'}}],
                                         'usage': {'prompt_tokens': 15, 'completion_tokens': 3}})
    client = CourseReaderSession(tmp_path / 'reader', transport=httpx.MockTransport(respond))
    for _ in range(2):
        assert client.chat([{'role': 'user', 'content': 'fixture'}]) == '{}'
    assert client.stats()['requests'] == 1 and client.last_call['requests'] == 0
    with pytest.raises(ValueError, match='Dedicated local'):
        client.request(ENDPOINT + '/v1/chat/completions', {'model': 'wrong-alias'}, 'llm')


def test_unavailable_information_never_borrows_a_slide_citation(reader):
    raw = json.dumps({'sections': [{'text': '课程尚未公布期末试题与标准答案。', 'citations': ['C1']}],
                      'supplement': '请关注课程通知。', 'limitation': ''})
    answer, citations = parse_explanation(raw, reader[2])
    assert '证据不足' in answer and citations == [] and '[SOURCE' not in answer


def test_schema_capped_supplement_drops_incomplete_tail(reader):
    text = '完整的教学例子。' + '不完整' * 100
    raw = json.dumps({'sections': [{'text': '有效解释。', 'citations': ['C1']}],
                      'supplement': text[:220], 'limitation': ''})
    answer, _ = parse_explanation(raw, reader[2])
    assert answer.endswith('完整的教学例子。') and '不完整' not in answer


@pytest.mark.parametrize('alias,semantic_ready,ready', [
    ('qwen25-3b-instruct-q4km', True, True), ('different-model', True, False),
    ('qwen25-3b-instruct-q4km', False, False),
])
def test_readiness_checks_the_actual_teaching_model(reader, monkeypatch, alias, semantic_ready, ready):
    import httpx
    from backend.course_answer import CourseAnswerService
    from backend.course_reader import MODEL
    service = reader[0]
    monkeypatch.setattr(CourseAnswerService, 'status', lambda self: {
        'available': True, 'published': True, 'reason': '', 'index': {'pages': 2}})
    service.text.status = lambda: {'available': semantic_ready, 'reason': '' if semantic_ready else 'BGE offline'}
    monkeypatch.setattr('backend.answer_release.httpx.get', lambda *a, **kw:
                        httpx.Response(200, json={'model_alias': alias}))
    state = service.status()
    assert state['available'] is ready and state['model'] == MODEL and state['policy'] == EXPLANATION_POLICY
