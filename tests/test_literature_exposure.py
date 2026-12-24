from research.literature_exposure import question_fingerprint, screen


def test_read_paper_examples_are_excluded_by_question_hash_or_title_without_copying_gold():
    question = '[FIXTURE] Which city contained the previously published example?'
    bank = {'question_fingerprints': [question_fingerprint(question)], 'normalized_title_watchlist': ['fixture seen city']}
    rows = [{'id': 'fixture-exact', 'question': question, 'context': {'title': ['unrelated']}},
            {'id': 'fixture-title', 'question': '[FIXTURE] A distinct factual query?', 'context': [['Fixture Seen City', []]]},
            {'id': 'fixture-unseen', 'question': '[FIXTURE] Who directed an unseen film?', 'context': {'title': ['Unseen movie']}}]
    kept, rejected = screen(rows, bank)
    assert [row['id'] for row in kept] == ['fixture-unseen']
    assert {row['reason'] for row in rejected} == {'previous_literature_question', 'previous_literature_example_title'}
