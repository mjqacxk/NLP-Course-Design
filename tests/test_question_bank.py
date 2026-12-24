from research.evidence_question_bank import evaluate, locate, normalized


def test_literal_quote_offsets_preserve_original_unicode_and_whitespace():
    source = 'Prefix. Ａ ﬁnal\n  result is recorded here. End.'
    quote = 'A final result is recorded here.'
    span = locate(source, quote)
    assert span is not None
    assert source[span['start']:span['end']] == span['text']
    assert normalized(span['text']) == quote


def test_review_approval_cannot_override_a_quote_from_the_wrong_chunk():
    item = {'chunks': [{'id': 'first', 'content': 'The first excerpt has a different statement.'},
                       {'id': 'second', 'content': 'The evidence appears only in the second excerpt.'}]}
    candidate = {'question': 'Where does this evidence appear according to the original passage?',
                 'reference_answer': 'The second excerpt',
                 'points': [{'text': 'Identify the second excerpt.', 'source': 'C1',
                             'quote': 'The evidence appears only in the second excerpt.'}]}
    verdict = {'unsupported': False, 'ambiguous': False, 'duplicate': False}
    _, evidence, flags = evaluate(item, candidate, verdict)
    assert evidence[0]['chunk_id'] == 'first'
    assert evidence[0]['span'] is None
    assert flags == ['quotation_not_found']
