from ptq_interlayer.results import percentage


def test_percentage():
    assert percentage(2, 10) == 20
    assert percentage(None, 10) is None
    assert percentage(2, 0) is None
