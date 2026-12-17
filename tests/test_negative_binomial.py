import math
import warnings
from decimal import Decimal, localcontext
from itertools import islice

import numpy as np
import pytest

from logistics_optim.negative_binomial import (
    decimal_log_negative_binomial,
    decimal_probabilities_beyond,
    log_negative_binomial,
)
from logistics_optim.poisson import decimal_log_poisson, log_poisson

# means and excesses V - 1: next to 0 and beyond what a ratio holds next to 1, a pipeline of few units, a large
# one, and one whose mean is far out in its right tail
PIPELINES = [(0.01, 0.5), (3.0, 0.2), (20.0, 1e-13), (0.02, 3e-18), (20.0, 1.0), (40.0, 8.0), (1.5, 399.0), (5000.0, 2.0)]


def by_recursion(mean: float, excess: float, stop: int) -> list[Decimal]:
    """P(X = k) for k = 0..stop-1 by (3.14) and (3.15) themselves, in the active decimal context."""
    m, v = Decimal(mean), 1 + Decimal(excess)
    p = [v ** (-m / Decimal(excess))]
    for k in range(stop - 1):
        p.append(p[-1] * (m + Decimal(excess) * k) / (v * (k + 1)))
    return p


@pytest.mark.parametrize(("mean", "excess"), PIPELINES)
def test_the_logarithms_are_those_of_the_source_recursion(mean, excess):
    stop = int(mean + 12 * math.sqrt(mean * (1 + excess)) + 30)
    with localcontext() as context:
        # enough for 1 + excess to hold the smallest excess here
        context.prec = 110
        expected = [p.ln() for p in by_recursion(mean, excess, stop)]
    with localcontext() as context:
        context.prec = 60
        decimals = decimal_log_negative_binomial(Decimal(mean), Decimal(excess), stop)
        assert max(abs(got - log) for got, log in zip(decimals, expected, strict=True)) < Decimal("1e-50")

    doubles = log_negative_binomial(mean, excess, 0, stop)

    # within a few units in the last place of the logarithm, or of 1 where that is larger
    for got, log in zip(doubles, expected, strict=True):
        assert got == pytest.approx(float(log), rel=2e-15, abs=2e-15)


def test_a_run_of_levels_has_the_values_of_the_whole():
    whole = log_negative_binomial(40.0, 1.5, 0, 200)

    for start, stop in [(0, 1), (1, 2), (3, 30), (150, 200)]:
        np.testing.assert_array_equal(log_negative_binomial(40.0, 1.5, start, stop), whole[start:stop])


@pytest.mark.parametrize("excess", ["1e-20", "1e-40", "1e-48", "1e-60", "1e-200"])
def test_a_vanishing_excess_keeps_the_decimals_next_to_the_poisson(excess):
    # ln(1 + excess) in 50 digits is 0 from an excess of 1e-50 and nearly all rounding before: P(X = 0) was 1
    with localcontext() as context:
        context.prec = 50
        near = decimal_log_negative_binomial(Decimal(3), Decimal(excess), 60)
        poisson = decimal_log_poisson(Decimal(3), 60)
        assert max(abs(a - b) for a, b in zip(near, poisson, strict=True)) < 3000 * Decimal(excess) + Decimal("1e-45")


def test_a_numpy_scalar_whose_division_overflows_gives_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        logs = log_negative_binomial(np.float64(3.0), np.float64(1e-310), 0, 30)
    assert logs == pytest.approx(log_poisson(3.0, 0, 30), rel=1e-14)


def test_a_mean_and_an_excess_next_to_the_smallest_double_give_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        logs = log_negative_binomial(1e-310, 1e-310, 0, 4)
    # the Poisson's, whose mean and excess are a digit or two short of a double's there
    assert logs[1:].tolist() == pytest.approx([-713.8, -1427.6, -2141.4], rel=1e-3)


def test_the_far_tail_keeps_the_precision_of_one_logarithm():
    # far above the mean the logarithm of x / m is taken once; as the difference of two the mean error is 7.7e-14
    errors = []
    with localcontext() as context:
        context.prec = 60
        for mean, excess in [(3.0, 0.2), (40.0, 0.5), (200.0, 1.0)]:
            stop = int(12 * mean) + 200
            expected = decimal_log_negative_binomial(Decimal(mean), Decimal(excess), stop)
            logs = log_negative_binomial(mean, excess, 0, stop)
            errors += [abs(float(Decimal(float(logs[k])) - expected[k])) for k in range(int(4 * mean), stop)]
    assert sum(errors) / len(errors) < 6.5e-14


@pytest.mark.parametrize("excess", [0.0, -1e-16, -0.5])
def test_an_excess_of_at_most_zero_is_the_poisson(excess):
    np.testing.assert_array_equal(log_negative_binomial(6.0, excess, 0, 40), log_poisson(6.0, 0, 40))


@pytest.mark.parametrize("excess", [1e-17, 1e-200, 5e-324])
def test_a_vanishing_excess_is_the_poisson_to_the_last_digits(excess):
    near = log_negative_binomial(300.0, excess, 0, 900)

    assert near == pytest.approx(log_poisson(300.0, 0, 900), rel=1e-14)


def test_a_mean_of_zero_holds_nothing():
    assert log_negative_binomial(0.0, 1.0, 0, 3).tolist() == [0.0, -math.inf, -math.inf]
    with localcontext() as context:
        context.prec = 50
        assert list(decimal_probabilities_beyond(Decimal(0), Decimal(2), Decimal(0), 0, 3)) == [0, 0, 0]


@pytest.mark.parametrize(("mean", "excess"), [(0.01, 0.5), (20.0, 1.0), (20.0, 0.0)])
@pytest.mark.parametrize("stock", [0, 1, 25])
def test_probabilities_beyond_a_table_continue_it(mean, excess, stock):
    with localcontext() as context:
        context.prec = 50
        logs = decimal_log_negative_binomial(Decimal(mean), Decimal(excess), stock + 41)

        beyond = list(islice(decimal_probabilities_beyond(Decimal(mean), Decimal(excess), logs[stock], stock, 40), 41))

        assert len(beyond) == 40
        for got, log in zip(beyond, logs[stock + 1 :], strict=True):
            assert abs(got / log.exp() - 1) < Decimal("1e-45")


@pytest.mark.parametrize(("mean", "rel"), [(5e-324, 1e-2), (1e-310, 1e-3), (1e-200, 1e-14)])
@pytest.mark.parametrize("excess", [1e-5, 0.3, 2.0, 1e6])
def test_a_mean_next_to_the_smallest_double_keeps_its_probabilities(mean, rel, excess):
    # below 2e-308 a double, the probabilities themselves included, holds fewer digits
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        logs = log_negative_binomial(mean, excess, 0, 6)

    with localcontext() as context:
        context.prec, context.Emin, context.Emax = 60, -999999, 999999
        expected = [float(p.ln()) for p in by_recursion(mean, excess, 6)]
    assert logs.tolist() == pytest.approx(expected, rel=rel, abs=1e-190)
