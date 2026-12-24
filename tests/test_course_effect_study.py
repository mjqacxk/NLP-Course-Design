from research.course_effect_audit import cluster_interval


def test_repeating_questions_within_a_source_does_not_shrink_cluster_uncertainty():
    two_sources = [('agriculture', 'one', 1), ('agriculture', 'two', -1)]
    repeated_questions = [row for row in two_sources for _ in range(5)]
    assert cluster_interval(two_sources) == [-1.0, 1.0]
    assert cluster_interval(repeated_questions) == cluster_interval(two_sources)


def test_stratified_interval_preserves_equal_domain_weight():
    rows = [('agriculture', 'one', 1)] * 5 + [('legal', 'two', -1)] * 50
    assert cluster_interval(rows) == [0.0, 0.0]
