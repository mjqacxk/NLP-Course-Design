"""Source-anchored sentence packing on original public text, with no label access."""

import json
import re

import tiktoken

from research.evidence_selector import bm25, hotpot_rankings

METHODS = ('title_bm25', 'facet_bridge', 'attribute_evidence', 'oracle_support')


def size(value):
    return len(tiktoken.get_encoding('cl100k_base').encode(json.dumps(value, ensure_ascii=False), disallowed_special=()))


def pack(question, documents, method, token_cap=900, supporting_facts=None):
    if method not in METHODS or token_cap < 1:
        raise ValueError('Known evidence method and positive token cap required')
    rankings, trace = hotpot_rankings(question, documents)
    selected_docs = rankings['title_bm25'] if method == 'title_bm25' else rankings['facet_bridge']
    sentences = [{'id': f'S{doc_index}:{sentence_index}', 'document_id': document['id'], 'title': document['title'],
                  'sentence_index': sentence_index, 'text': text}
                 for doc_index, document in enumerate(documents) for sentence_index, text in enumerate(document['sentences']) if text.strip()]
    if method == 'oracle_support':
        if not supporting_facts:
            raise ValueError('Diagnostic oracle requires explicit reference evidence')
        allowed = {tuple(value) for value in supporting_facts}
        candidates = [row for row in sentences if (row['title'], row['sentence_index']) in allowed]
    else:
        if supporting_facts is not None:
            raise ValueError('Reference labels are forbidden in ordinary evidence selection')
        candidates = [row for ident in selected_docs for row in sentences if row['document_id'] == ident]
    if method == 'attribute_evidence':
        # One original opening sentence per selected source prevents a long source
        # from consuming the budget before the second subject is represented.
        anchors = [next((row for row in candidates if row['document_id'] == ident), None) for ident in selected_docs]
        anchors = [row for row in anchors if row]
        remainder = [row for row in candidates if row not in anchors]
        order, scores = bm25(question, [{'id': row['id'], 'title': row['title'], 'text': row['text']} for row in remainder])
        positions = {key: index for index, key in enumerate(order)}
        comparison = bool(re.search(r'\b(younger|older|longer|larger|smaller|earlier|later|more|fewer|both|same|than)\b', question.casefold()))
        remainder.sort(key=lambda row: (-int(comparison and bool(re.search(r'\d', row['text']))),
                                        -scores[row['id']], positions[row['id']]))
        candidates = anchors + remainder
    output = []
    for row in candidates:
        if size(output + [row]) <= token_cap:
            output.append(row)
    return output, {'method': method, 'tokens': size(output), 'token_cap': token_cap,
                    'source_ids': sorted({row['document_id'] for row in output}),
                    'sentence_ids': [row['id'] for row in output], 'selection_trace': trace,
                    'reference_labels_used': method == 'oracle_support', 'scope': 'per-question distractor candidate set'}
