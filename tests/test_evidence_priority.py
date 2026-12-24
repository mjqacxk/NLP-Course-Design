import asyncio
import json

import tiktoken

from research.four_domain_evidence_priority import BUDGET, evidence_for, generate, score


def test_source_first_preserves_whole_original_blocks_within_the_shared_budget():
    raw = {'data': {
        'entities': [{'description': 'entity ' * 220} for _ in range(4)],
        'relationships': [{'description': 'relation ' * 220} for _ in range(4)],
        'chunks': [{'chunk_id': str(i), 'content': 'word ' * 1180} for i in range(2)],
    }}
    old = evidence_for(raw, 'hybrid')
    new = evidence_for(raw, 'original_first')
    originals = [row for row in new if row['kind'] == 'original_chunk']
    assert len(originals) == 2
    assert len([row for row in old if row['kind'] == 'original_chunk']) < 2
    assert [row['data'] for row in originals] == raw['data']['chunks']
    assert len(new) > len(originals)
    encoder = tiktoken.get_encoding('cl100k_base')
    assert len(encoder.encode(json.dumps(new))) <= BUDGET


def test_citation_enum_does_not_constrain_the_prose_answer():
    class Reader:
        def chat(self, messages, *, schema, max_tokens):
            assert 'enum' not in schema['properties']['answer']
            assert schema['properties']['citations']['items']['enum'] == ['C0']
            return '{"answer":"A real prose answer","citations":["C0"]}'

    evidence = [{'id': 'C0', 'kind': 'original_chunk', 'data': {'chunk_id': 'source'}}]
    result = asyncio.run(generate(Reader(), 'Question', evidence))
    assert result['answer'] == 'A real prose answer'


def test_answer_match_requires_the_corresponding_original_citation_for_grounding():
    case = {'required': [['10,000']], 'gold_chunks': ['source']}
    answer = {'state': 'completed', 'answer': '10000', 'citations': ['E0'], 'evidence': [
        {'id': 'E0', 'kind': 'generated_graph_description', 'data': {}},
        {'id': 'C0', 'kind': 'original_chunk', 'data': {'chunk_id': 'source'}},
    ]}
    result = score(case, answer)
    assert result['answer_match'] and result['gold_in_context']
    assert not result['grounded_answer']
    answer['citations'] = ['C0']
    assert score(case, answer)['grounded_answer']
