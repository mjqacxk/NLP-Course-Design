from backend.source_citations import audit_sources


def test_chunk_and_physical_page_markers_resolve_only_within_delivered_evidence():
    source = {'document_id': 'doc', 'chunk_id': 'one', 'page_start': 68, 'page_end': 69, 'url': '/fixture#page=68'}
    answer = 'Fixture [SOURCE document=doc chunk=one] [SOURCE document=doc pages=68-68 section=LSTM]'
    audit = audit_sources(answer, [source])
    assert audit['valid_source_identity'] and len(audit['cited_sources']) == 1
    assert audit['chunk_markers'] == audit['page_markers'] == 1 and not audit['semantic_support_reviewed']


def test_invented_reversed_and_malformed_source_markers_are_reported():
    source = {'document_id': 'doc', 'chunk_id': 'one', 'page_start': 68, 'page_end': 69}
    for marker in ('[SOURCE document=doc pages=70-70]', '[SOURCE document=doc pages=69-68]',
                   '[SOURCE document=other chunk=one]', '[SOURCE document=doc pages=unknown]'):
        audit = audit_sources(marker, [source])
        assert not audit['valid_source_identity'] and not audit['cited_sources']
        assert audit['invalid_source_markers'] == [marker]
    assert not audit_sources('No reference', [source])['valid_source_identity']
