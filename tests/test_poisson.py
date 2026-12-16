import math
from decimal import Context, Decimal, localcontext

import numpy as np
import pytest

from logistics_optim import poisson
from logistics_optim.poisson import (
    decimal_log_integers,
    decimal_log_poisson,
    log_poisson,
    poisson_probabilities_beyond,
)
from logistics_optim.precision import decimal_context


def reference(mean: float, ks: list[int]) -> dict[int, Decimal]:
    """log P(X = k) = k log(mean) - mean - log(k!) in 70 digits."""
    with localcontext(Context(prec=70)):
        m = Decimal(mean)
        log_mean = m.ln()
        log_factorial, values = Decimal(0), {}
        for k in range(max(ks) + 1):
            if k:
                log_factorial += Decimal(k).ln()
            if k in ks:
                values[k] = k * log_mean - m - log_factorial
        return values


@pytest.mark.parametrize("mean", [0.001, 0.3, 2.0, 17.5, 422.0, 650.5, 2781.0, 1e5])
def test_log_poisson_in_doubles_keeps_its_relative_precision(mean):
    top = math.ceil(mean + 12 * math.sqrt(mean) + 30)
    # either side of each branch of the deviance term and of the Stirling table
    ks = sorted(
        {0, 1, 2, 15, 16, 35, 36, 80, 81, 500, 501, top}
        | {int(mean * f) for f in (1 / 3, 0.34, 0.5, 0.8, 0.9, 1.0, 1.1, 1.5, 2.9, 3.1)}
    )
    ks = [k for k in ks if k <= top]
    expected = reference(mean, ks)
    got = log_poisson(mean, 0, top + 1)

    for k in ks:
        # the error of log P is the relative error of P once exponentiated
        assert abs(Decimal(got[k]) - expected[k]) <= Decimal("4e-16") * max(1, abs(expected[k])), k


def test_log_poisson_reaches_any_finite_mean():
    got = log_poisson(1e300, 0, 3)

    assert got[0] == -1e300
    assert np.isfinite(got).all() and (got < -1e299).all()


def test_a_mean_of_zero_carries_its_zero_probabilities_as_minus_infinity():
    assert log_poisson(0.0, 0, 4).tolist() == [0.0, -math.inf, -math.inf, -math.inf]
    with localcontext(decimal_context()):
        assert decimal_log_poisson(Decimal(0), 3)[1:] == [Decimal("-Infinity")] * 2


@pytest.mark.parametrize("mean", [0.3, 17.5, 2781.0])
def test_log_poisson_in_decimals_matches_more_digits(mean):
    top = math.ceil(mean + 12 * math.sqrt(mean) + 30)
    expected = reference(mean, list(range(top + 1)))
    with localcontext(decimal_context()):
        got = decimal_log_poisson(Decimal(mean), top + 1)

    # a rounding per step of the recursion, thousands of steps: still far below a double's precision
    assert max(abs(got[k] - expected[k]) / max(1, abs(expected[k])) for k in range(top + 1)) < Decimal("1e-40")


def test_decimal_logarithms_of_integers_match_the_context_logarithm():
    with localcontext(decimal_context()):
        logs = decimal_log_integers(5001)

        assert logs[:2] == [Decimal(0), Decimal(0)]
        assert max(abs(logs[k] - Decimal(k).ln()) for k in range(2, 5001)) < Decimal("1e-46")


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize(("stock", "count"), [(0, 5), (40, 30), (300, 7)])
def test_probabilities_beyond_a_table_continue_its_logarithms(monkeypatch, raised, stock, count):
    # several chunks of doubles
    monkeypatch.setattr(poisson, "CHUNK", 4)
    mean = 37.0
    with localcontext(decimal_context()):
        if raised:
            logs = decimal_log_poisson(Decimal(mean), stock + count + 1)
            got = list(poisson_probabilities_beyond(Decimal(mean), logs[stock], stock, count))
            expected = [value.exp() for value in logs[stock + 1 :]]
            assert max(abs(a - b) / b for a, b in zip(got, expected, strict=True)) < Decimal("1e-45")
        else:
            logs = log_poisson(mean, 0, stock + count + 1)
            got = list(poisson_probabilities_beyond(mean, logs[stock], stock, count))
            assert got == np.exp(logs[stock + 1 :]).tolist()
