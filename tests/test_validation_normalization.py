from research.validation_normalization import canonical_text


def test_index_normalization_is_idempotent_for_nested_html_and_control_characters():
    raw = '  Rossi &amp;amp; Rovetti\nOriginal\x00 sentence.  '
    indexed = canonical_text(raw)
    assert indexed == 'Rossi & Rovetti\nOriginal sentence.'
    assert canonical_text(indexed) == indexed
    assert raw == '  Rossi &amp;amp; Rovetti\nOriginal\x00 sentence.  '
