"""The significance test of onlp/pipeline.py (no downloads)."""
from onlp.pipeline import mcnemar


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(3, 3) == 1.0
    assert abs(mcnemar(10, 0) - 2 / 1024) < 1e-12
    assert mcnemar(7, 2) == mcnemar(2, 7)
    assert mcnemar(30, 10) < 0.05 < mcnemar(14, 9)
