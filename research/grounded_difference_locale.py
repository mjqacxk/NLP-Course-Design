"""Support comma-decimal percentages while preserving the frozen study implementation."""

import re

from research.grounded_difference_safe import correct as frozen_correct

PERCENT_DECIMAL = re.compile(r'(?<![\d.,])(-?\d+),(\d{1,2})(?=\s*(?:%|percent\b))', re.I)
SCALAR_DECIMAL = re.compile(r'^\s*(-?\d+),(\d{1,2})\s*(%?)\s*$')


def normalize_percentages(text):
    return PERCENT_DECIMAL.sub(lambda match: match.group(1) + '.' + match.group(2), text)


def correct(question, evidence, parsed):
    normalized_evidence = [{**page, 'text': normalize_percentages(page['text'])} for page in evidence]
    normalized = {**parsed, 'calculation': normalize_percentages(parsed.get('calculation', ''))}
    if SCALAR_DECIMAL.fullmatch(parsed['answer']):
        normalized['answer'] = parsed['answer'].replace(',', '.')
    if normalized_evidence == evidence and normalized == parsed:
        return frozen_correct(question, evidence, parsed)
    result = frozen_correct(question, normalized_evidence, normalized)
    texts = {page['id']: page['text'] for page in evidence}
    for possibilities in result['bindings']:
        for source in possibilities:
            original = texts[source['source']]
            source['normalized_literal'] = source['literal']
            source['literal'] = original[source['start']:source['end']]
            source['normalized_unit_literal'] = source['unit_literal']
            source['unit_literal'] = original[source['end']:source['end'] + len(source['unit_literal'])]
    result['decimal_comma_normalized'] = True
    return result
