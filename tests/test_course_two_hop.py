from research.course_two_hop import SOURCE, build_cases, read, request_inputs, score


def case():
    pages = {(int(page['name'].split()[0][3:]), page['page_start']): page for page in read(SOURCE)}
    return build_cases(pages)[0]


def test_deletion_preserves_remaining_fragment_ids_and_text():
    row = case()
    full = row['evidence']['both']
    for control, page in [('bridge_only', row['final']['source']), ('final_only', row['bridge']['source'])]:
        chapter, physical_page = page
        assert row['evidence'][control] == [
            frag for frag in full
            if (int(frag['pdf'].split()[0][3:]), frag['physical_page']) != (chapter, physical_page)
        ]


def test_comparison_changes_only_reader_instruction():
    row = case()
    direct, direct_schema = request_inputs(row, 'both', 'direct')
    stepwise, stepwise_schema = request_inputs(row, 'both', 'stepwise')
    assert direct[0] != stepwise[0]
    assert direct[1:] == stepwise[1:]
    assert direct_schema == stepwise_schema


def test_correct_answer_cannot_pass_with_swapped_or_deleted_citation():
    row = case()
    parsed = {'bridge': 'BERT', 'answer': '11项',
              'bridge_citations': row['bridge']['gold_ids'], 'answer_citations': row['final']['gold_ids']}
    assert score(row, 'both', parsed)['complete']
    missing = score(row, 'bridge_only', parsed)
    assert missing['final']['match'] and not missing['final']['grounded']
    swapped = {**parsed, 'bridge_citations': parsed['answer_citations'],
               'answer_citations': parsed['bridge_citations']}
    result = score(row, 'both', swapped)
    assert result['bridge']['match'] and result['final']['match'] and not result['complete']
