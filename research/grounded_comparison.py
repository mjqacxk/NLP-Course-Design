"""Conservative chronological comparison using only supplied, cited original facts."""

import re

from research.evidence_selector import mentions, title_groups
from research.paper_protocol import content_hash

MONTHS = {name: index for index, name in enumerate(('january', 'february', 'march', 'april', 'may', 'june',
           'july', 'august', 'september', 'october', 'november', 'december'), 1)}
MONTH = '(?:' + '|'.join(MONTHS) + ')'
DATE = rf'(?:{MONTH}\s+\d{{1,2}},?\s+\d{{4}}|\d{{1,2}}\s+{MONTH}\s+\d{{4}}|\d{{4}})'


def intent(question):
    q = question.casefold()
    if re.search(r'\b(not|except|neither|before christ|bce|bc)\b', q):
        return None
    if re.search(r'\bborn (?:first|earlier)\b', q) or re.search(r'\b(?:is|was) older\b', q):
        return 'birth_date', 'min'
    if re.search(r'\bborn (?:last|later)\b', q) or re.search(r'\b(?:is|was) younger\b', q):
        return 'birth_date', 'max'
    if re.search(r'\b(?:film|movie|documentary)\b', q):
        if re.search(r'\b(?:made|released|produced|filmed) (?:first|earlier)\b|\bcame out first\b', q):
            return 'film_year', 'min'
        if re.search(r'\b(?:made|released|produced|filmed) (?:last|later|more recently)\b', q):
            return 'film_year', 'max'
    return None


def date_value(text):
    tokens = re.sub(',', '', text.casefold()).split()
    if len(tokens) == 1:
        return (int(tokens[0]),), 'year'
    if tokens[0] in MONTHS:
        return (int(tokens[2]), MONTHS[tokens[0]], int(tokens[1])), 'day'
    return (int(tokens[2]), MONTHS[tokens[1]], int(tokens[0])), 'day'


def fact(row, attribute):
    # Opening sentences describe the title subject. Later sentences may name
    # relatives or collaborators; their dates must not be assigned to the title.
    if row['sentence_index'] != 0:
        return None
    text = row['text']
    if attribute == 'birth_date':
        match = re.search(rf'\bborn\s+(?P<date>{DATE})', text, re.I)
        if not match:
            match = re.search(rf'\(\s*(?P<date>{DATE})\s*[–—-]', text, re.I)
        if not match or re.search(r'\b(?:circa|about|around)\b|\bc\.|\?', text[max(0, match.start() - 10):match.end()], re.I):
            return None
        span = match.span('date')
        value, precision = date_value(text[span[0]:span[1]])
        if len(value) == 3:
            from datetime import date
            try:
                date(*value)
            except ValueError:
                return None
    else:
        if not re.search(r'\b(?:film|movie|documentary)\b', text, re.I):
            return None
        match = re.search(r'\b(?:is|was)\s+(?:an?\s+)?(?P<date>\d{4})\b', text, re.I)
        if not match:
            return None
        span = match.span('date')
        value, precision = (int(match.group('date')),), 'year'
    return {'source_id': row['id'], 'subject': row['title'], 'attribute': attribute, 'value': list(value),
            'precision': precision, 'span': list(span), 'quote': text[span[0]:span[1]]}


def matched_sources(question, evidence):
    titles = list(dict.fromkeys(row['title'] for row in evidence))
    groups = title_groups([{'id': title, 'title': title, 'text': ''} for title in titles])
    return [group['id'] for group in groups if any(mentions(question, alias) for alias in group['aliases'])]


def compare(question, evidence, *, variant='typed'):
    if variant not in ('typed', 'untyped'):
        raise ValueError('Unknown chronology comparator variant')
    subjects = matched_sources(question, evidence)
    task = intent(question)
    base = {'applied': False, 'variant': variant, 'evidence_sha256': content_hash(evidence)}
    if len(subjects) != 2 or variant == 'typed' and task is None:
        return {**base, 'reason': 'not_two_grounded_subjects_or_supported_intent'}
    attribute, operation = task or ('first_year', 'min')
    facts = []
    for subject in subjects:
        rows = [row for row in evidence if row['title'] == subject]
        if variant == 'untyped':
            row = next((row for row in rows if re.search(r'\b\d{4}\b', row['text'])), None)
            match = re.search(r'\b\d{4}\b', row['text']) if row else None
            value = {'source_id': row['id'], 'subject': subject, 'attribute': 'first_year', 'value': [int(match.group())],
                     'precision': 'year', 'span': list(match.span()), 'quote': match.group()} if match else None
        else:
            candidates = [value for row in rows if (value := fact(row, attribute)) is not None]
            value = candidates[0] if len(candidates) == 1 else None
        if value is None:
            return {**base, 'reason': 'missing_or_ambiguous_original_fact'}
        facts.append(value)
    common_precision = min(len(value['value']) for value in facts)
    values = [tuple(value['value'][:common_precision]) for value in facts]
    if values[0] == values[1]:
        return {**base, 'reason': 'tie_or_insufficient_date_precision'}
    winner = min(range(2), key=lambda i: values[i]) if operation == 'min' else max(range(2), key=lambda i: values[i])
    return {**base, 'applied': True, 'answer': facts[winner]['subject'], 'citations': [value['source_id'] for value in facts],
            'proof': {'attribute': attribute, 'operation': operation, 'operands': facts, 'comparison_precision': common_precision,
                      'winner': winner, 'labels_accessed': False}}
