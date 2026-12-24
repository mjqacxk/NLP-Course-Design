from research.shared_graph_analysis import holm, paired, planning_simulation


def test_support_connected_components_control_resampling_unit_and_interval():
    rows = [{'id': str(i), 'domain': 'unit', 'gold_documents': ['shared'] if i < 2 else [str(i)],
             'scores': {'candidate': {'answer_f1': 1.}, 'official': {'answer_f1': 0.}}} for i in range(4)]
    result = paired(rows, 'candidate', 'official', 'answer_f1', draws=200)
    assert result['clusters'] == 3 and result['largest_cluster'] == 2
    assert result['mean_difference'] == 1 and result['ci97_5'] == [1., 1.]


def test_missing_pairs_are_not_silently_zero_filled_or_called_complete():
    row = {'id': 'one', 'domain': 'unit', 'gold_documents': ['source'], 'scores': {'candidate': {'answer_f1': 1}}}
    result = paired([row], 'candidate', 'official', 'answer_f1', draws=100)
    assert result['n'] == 0 and result['mean_difference'] is None and result['ci97_5'] is None
    assert not planning_simulation([row])['ready']


def test_holm_correction_does_not_select_an_uncorrected_best_ablation():
    assert holm({'a': .02, 'b': .04, 'c': .05}) == {'a': .06, 'b': .08, 'c': .08}
