from research.course_composition_analysis import matches


def test_fraction_and_currency_units_affect_reference_matching():
    assert matches('cp01', '1/5')
    assert matches('cp01', '0.2')
    assert not matches('cp01', '1/14')
    assert matches('cp05', '约97万美元')
    assert matches('cp05', '970000美元')
    assert not matches('cp05', '97美元')


def test_boundary_answer_requires_both_conditions():
    assert matches('cp06', '前一种操作可以实现，后一种在文本片段长度为0时违反限制。')
    assert not matches('cp06', '前一种操作无法实现，后一种在文本片段长度为0时违反限制。')
    assert not matches('cp06', '前一种操作可以实现，后一种在文本片段长度为1时违反限制。')
