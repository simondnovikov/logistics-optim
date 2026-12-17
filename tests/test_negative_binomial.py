import math
from decimal import Decimal, localcontext
from itertools import islice

import numpy as np
import pytest

from logistics_optim.negative_binomial import (
    decimal_log_negative_binomial,
    decimal_probabilities_beyond,
    log_negative_binomial,
)
from logistics_optim.poisson import log_poisson

# a ratio next to 1, a pipeline of few units, a large one, and one whose mean is far out in its right tail
PIPELINES = [(0.01, 1.5), (3.0, 1.2), (20.0, 1 + 1e-13), (20.0, 2.0), (40.0, 9.0), (1.5, 400.0), (5000.0, 3.0)]


def by_recursion(mean: float, ratio: float, stop: int) -> list[Decimal]:
    """P(X = k) for k = 0..stop-1 by (3.14) and (3.15) themselves, in the active decimal context."""
    m, v = Decimal(mean), Decimal(ratio)
    p = [v ** (-m / (v - 1))]
    for k in range(stop - 1):
        p.append(p[-1] * (m + (v - 1) * k) / (v * (k + 1)))
    return p


@pytest.mark.parametrize(("mean", "ratio"), PIPELINES)
def test_the_logarithms_are_those_of_the_source_recursion(mean, ratio):
    stop = int(mean + 12 * math.sqrt(mean * ratio) + 30)
    with localcontext() as context:
        context.prec = 60
        expected = [p.ln() for p in by_recursion(mean, ratio, stop)]
        decimals = decimal_log_negative_binomial(Decimal(mean), Decimal(ratio), stop)
        assert max(abs(got - log) for got, log in zip(decimals, expected, strict=True)) < Decimal("1e-50")

    doubles = log_negative_binomial(mean, ratio, 0, stop)

    # within a few units in the last place of the logarithm, or of 1 where that is larger
    for got, log in zip(doubles, expected, strict=True):
        assert got == pytest.approx(float(log), rel=2e-15, abs=2e-15)


def test_a_run_of_levels_has_the_values_of_the_whole():
    whole = log_negative_binomial(40.0, 2.5, 0, 200)

    for start, stop in [(0, 1), (1, 2), (3, 30), (150, 200)]:
        np.testing.assert_array_equal(log_negative_binomial(40.0, 2.5, start, stop), whole[start:stop])


@pytest.mark.parametrize("ratio", [1.0, 1 - 1e-16, 0.5])
def test_a_ratio_of_at_most_one_is_the_poisson(ratio):
    np.testing.assert_array_equal(log_negative_binomial(6.0, ratio, 0, 40), log_poisson(6.0, 0, 40))


def test_the_smallest_ratio_above_one_is_the_poisson_to_the_last_digits():
    near = log_negative_binomial(300.0, math.nextafter(1.0, 2.0), 0, 900)

    assert near == pytest.approx(log_poisson(300.0, 0, 900), rel=1e-14)


def test_a_mean_of_zero_holds_nothing():
    assert log_negative_binomial(0.0, 2.0, 0, 3).tolist() == [0.0, -math.inf, -math.inf]
    with localcontext() as context:
        context.prec = 50
        assert list(decimal_probabilities_beyond(Decimal(0), Decimal(2), Decimal(0), 0, 3)) == [0, 0, 0]


@pytest.mark.parametrize(("mean", "ratio"), [(0.01, 1.5), (20.0, 2.0), (20.0, 1.0)])
@pytest.mark.parametrize("stock", [0, 1, 25])
def test_probabilities_beyond_a_table_continue_it(mean, ratio, stock):
    with localcontext() as context:
        context.prec = 50
        logs = decimal_log_negative_binomial(Decimal(mean), Decimal(ratio), stock + 41)

        beyond = list(islice(decimal_probabilities_beyond(Decimal(mean), Decimal(ratio), logs[stock], stock, 40), 41))

        assert len(beyond) == 40
        for got, log in zip(beyond, logs[stock + 1 :], strict=True):
            assert abs(got / log.exp() - 1) < Decimal("1e-45")
