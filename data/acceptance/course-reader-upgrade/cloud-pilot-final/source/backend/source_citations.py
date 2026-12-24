"""Resolve both source-marker formats against supplied evidence, never guessed pages."""

import re

MARKER = re.compile(r'\[SOURCE document=([^\s\]]+) (?:chunk=([^\s\]]+)|pages=(\d+)-(\d+)'
                    r'(?: span=([a-f0-9]{24})| section=[^\]]*)?)\]')


def audit_sources(answer, citations):
    matched, invalid, selected = set(), [], {}
    chunk_count = page_count = 0
    for match in MARKER.finditer(answer):
        marker, document, chunk, start, end, span = match.group(0, 1, 2, 3, 4, 5)
        matched.add(marker)
        if chunk is not None:
            chunk_count += 1
            found = [row for row in citations if row['document_id'] == document and row.get('chunk_id') == chunk]
        else:
            page_count += 1
            start, end = int(start), int(end)
            found = [row for row in citations if row['document_id'] == document
                     and row['page_start'] <= start <= end <= row['page_end']
                     and (span is None or row.get('citation_id') == span)]
        if not found:
            invalid.append(marker)
        for row in found:
            selected[(row['document_id'], row.get('chunk_id'), row['page_start'], row['page_end'],
                      row.get('citation_id'))] = row
    unparsed = set(re.findall(r'\[SOURCE[^\]]*\]', answer)) - matched
    invalid.extend(sorted(unparsed))
    return {'valid_source_identity': bool(matched) and not invalid, 'chunk_markers': chunk_count,
            'page_markers': page_count, 'invalid_source_markers': invalid,
            'cited_sources': list(selected.values()), 'semantic_support_reviewed': False}
