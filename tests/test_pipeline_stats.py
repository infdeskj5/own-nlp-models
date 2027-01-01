"""The significance test of onlp/pipeline.py and the arbiter (no downloads)."""
import math

from onlp.pipeline import mcnemar


def test_mcnemar():
    assert mcnemar(0, 0) == 1.0
    assert mcnemar(3, 3) == 1.0
    assert abs(mcnemar(10, 0) - 2 / 1024) < 1e-12
    assert mcnemar(7, 2) == mcnemar(2, 7)
    assert mcnemar(30, 10) < 0.05 < mcnemar(14, 9)


def test_arbiter():
    from onlp.arbiter import Arbiter, features, fit_logistic
    x = features("长大", "zhang3", "chang2", {"chang2": 0.9, "zhang3": 0.1}, {"长大": (10, 3)})
    assert abs(x[0] - math.log(9)) < 1e-9 and abs(x[1] - math.log(3.5 / 7.5)) < 1e-9 and abs(x[2] - math.log(11)) < 1e-9
    b, w = fit_logistic([[0.0], [1.0], [2.0], [3.0]], [0, 0, 1, 1])
    assert w[0] > 0 and b < 0
    arb = Arbiter()
    assert len(arb.weights) == 3 and 0 < arb.threshold < 1
    assert arb.model_wins("长大", "zhang3", "chang2", {"chang2": 0.9999, "zhang3": 0.0001}) in (True, False)
