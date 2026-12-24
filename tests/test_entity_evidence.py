import pytest

from research.entity_evidence import pack, query_groups, select_sources


def doc(title, text):
    return {'id': title, 'title': title, 'text': text, 'sentences': [text]}


def test_ambiguous_alias_keeps_person_and_song_candidates_then_resolves_person():
    docs = [doc('Alex Example', '[FIXTURE] Alex Example is a singer and record producer.'),
            doc('Alex Example (song)', '[FIXTURE] Alex Example is a song.'),
            doc('Other Person', '[FIXTURE] Other Person is a singer.'), doc('Unrelated', '[FIXTURE] Text.')]
    groups = dict(query_groups('Which singer produced records, Other Person or Alex Example?', docs))
    assert set(groups['alex example']) == {'Alex Example', 'Alex Example (song)'}
    for method in ('exact_priority', 'contextual_pairs'):
        selected, trace = select_sources('Which singer produced records, Other Person or Alex Example?', docs, method)
        assert set(selected) == {'Other Person', 'Alex Example'} and trace['labels_accessed'] is False


def test_explicit_qualified_title_is_not_replaced_with_short_alias():
    docs = [doc('Alpha', '[FIXTURE] A person.'), doc('Alpha (film)', '[FIXTURE] A film.'), doc('Beta', '[FIXTURE] Other film.')]
    groups = query_groups('Compare Alpha (film) with Beta.', docs)
    assert ('alpha film', ['Alpha (film)']) in groups and not any(alias == 'alpha' for alias, _ in groups)


def test_pair_preserves_two_subjects_and_packed_text_is_original():
    docs = [doc('Alice', '[FIXTURE] Alice worked with Distractor.'), doc('Bob', '[FIXTURE] Bob is a writer.'),
            doc('Distractor', '[FIXTURE] Alice Alice Alice writer.')]
    evidence, meta = pack('Are Alice and Bob both writers?', docs, 'contextual_pairs')
    assert set(meta['source_ids']) == {'Alice', 'Bob'}
    assert all(row['text'] == docs[int(row['id'][1])]['sentences'][row['sentence_index']] for row in evidence)
    assert meta['tokens'] <= 900


def test_disambiguation_pages_do_not_win_over_direct_identity():
    docs = [doc('Farsa', '[FIXTURE] Farsa is an opera genre.'), doc('Farsa (disambiguation)', '[FIXTURE] Farsa can mean many things.'),
            doc('Destiny', '[FIXTURE] Destiny is an opera.')]
    selected, _ = select_sources('Destiny is what while Farsa is a genre of this?', docs, 'contextual_pairs')
    assert set(selected) == {'Farsa', 'Destiny'}
    with pytest.raises(ValueError):
        select_sources('Fixture', docs, 'unknown')
