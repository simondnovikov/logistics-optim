"""The probabilities of a negative binomial distribution, carried as their
logarithms, as `logistics_optim.poisson` carries a Poisson distribution's.

The distribution is given by its mean and its `excess`, V - 1 for the
variance-to-mean ratio V > 1, which a ratio close to 1 would no longer hold:
with n = mean / (V - 1), P(X = 0) = V^(-n) (3.14) and P(X = k + 1) = P(X =
k) (mean + (V - 1) k) / (V (k + 1)) (3.15), so P(X = k) = Gamma(n + k) /
(Gamma(n) k!) V^(-n) ((V - 1) / V)^k. Every function here takes an excess of
at most 0 as the Poisson distribution with that mean, the limit as V
approaches 1 (3.16)-(3.17).

In doubles, log P(X = k) is Loader's saddle-point form of that closed form
("Fast and accurate computation of binomial probabilities", 2000), the one
behind R's `dnbinom`: log(n / (2 pi k (n + k))) / 2 + stirlerr(n + k) -
stirlerr(n) - stirlerr(k) - D(n, (n + k) / V) - D(k, (n + k) (V - 1) / V),
with D(x, m) = x log(x / m) + m - x. Both differences x - m are (k - mean) /
V up to sign and are taken from it, so that no term is the difference of two
large numbers, however close V is to 1 (a large n). In `Decimal`s, at the
context's precision, it is the logarithm of the recursion (3.15).
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from decimal import Decimal

import numpy as np

from .poisson import (
    _HALF_LOG_TWO_PI,
    _stirlerr,
    decimal_log1p,
    decimal_log_poisson,
    decimal_log_ratio,
    log_poisson,
    poisson_probabilities_beyond,
)


def _real_stirlerr(z: np.ndarray) -> np.ndarray:
    """stirlerr(z) = log Gamma(z + 1) - (z + 1/2) log(z) + z - log(2 pi) /
    2 for real z > 0: `_stirlerr`'s series above 15, and up to it by its
    definition."""
    with np.errstate(over="ignore"):
        errors = _stirlerr(z)
    small = z <= 15
    errors[small] = [
        math.lgamma(x + 1) - (x + 0.5) * math.log(x) + x - _HALF_LOG_TWO_PI for x in z[small].tolist()
    ]
    return errors


def _deviance(x: np.ndarray, m: np.ndarray, difference: np.ndarray) -> np.ndarray:
    """x log(x / m) + m - x for x, m > 0, given `difference` = x - m to its
    own relative precision: the series of `logistics_optim.poisson._bd0`
    where x is within a factor of 3 of m, and directly further away."""
    v = difference / (x + m)
    near = np.abs(v) < 0.5
    v = np.where(near, v, 0.0)
    total = difference * v
    term = 2 * x * v
    v2 = v * v
    largest = float(v2.max())
    terms = math.ceil(-60 * math.log(2) / math.log(largest)) if largest > 0 else 0
    for j in range(1, min(terms, 63) + 1):
        term = term * v2
        total = total + term / (2 * j + 1)
    if near.all():
        return total
    with np.errstate(under="ignore", over="ignore"):
        share = x / m
    # x / m can be beyond the range of a double at either end, where two logarithms cost a digit instead
    within = (share > 1e-300) & (share < 1e300)
    log_share = np.where(within, np.log(np.where(within, share, 1.0)), np.log(x) - np.log(m))
    return np.where(near, total, x * log_share - difference)


# n = mean / (V - 1) is held to this range: 0 and infinity have no logarithm,
# and past either end it changes no digit of a probability
_LEAST_N, _MOST_N = 5e-324, 1e307


def log_negative_binomial(mean: float, excess: float, start: int, stop: int) -> np.ndarray:
    """log P(X = k) for k = start..stop-1, X negative binomial with this
    finite, non-negative mean and `excess`, its variance-to-mean ratio less
    1, in doubles (module docstring); Poisson where the excess is at most 0
    or the mean 0."""
    if excess <= 0 or mean == 0:
        return log_poisson(mean, start, stop)
    (log,) = log_negative_binomials([mean], [excess], np.arange(start, stop, dtype=float))
    return log


def log_negative_binomials(means: Sequence[float], excesses: Sequence[float], k: np.ndarray) -> np.ndarray:
    """`log_negative_binomial` of several distributions, every mean and
    excess above 0, at the same whole numbers `k`: a row each, whose values
    do not depend on the other rows."""
    # lists of Python's own numbers: the logarithms of a parameter are `math`'s, and a division that
    # overflows does not warn
    means, excesses = [float(mean) for mean in means], [float(excess) for excess in excesses]

    def column(values: list[float]) -> np.ndarray:
        return np.array(values)[:, None]

    n = column([min(max(mean / excess, _LEAST_N), _MOST_N) for mean, excess in zip(means, excesses, strict=True)])
    log_mean = column([math.log(mean) for mean in means])
    log_at_zero = column([-mean * (math.log1p(excess) / excess) for mean, excess in zip(means, excesses, strict=True)])
    mean, excess = column(means), column(excesses)
    ratio = 1 + excess
    positive = np.maximum(k, 1.0)
    both = n + positive
    # k less its share of n + k, (n + k) (V - 1) / V; n less its own share is the same with the other sign
    difference = (positive - mean) / ratio
    with np.errstate(over="ignore"):
        # log(n / (n + k)), k / n first, or beyond the range of a double as two logarithms
        share = positive * excess / mean
        log_share = np.where(np.isfinite(share), np.log1p(share), np.log(mean + positive * excess) - log_mean)
    log = (
        -log_share / 2
        - np.log(positive) / 2
        - _HALF_LOG_TWO_PI
        + (_real_stirlerr(both) - _real_stirlerr(n) - _stirlerr(positive))
        - _deviance(n, both / ratio, -difference)
        - _deviance(positive, (mean + positive * excess) / ratio, difference)
    )
    return np.where(k == 0, log_at_zero, log)


def _decimal_log_steps(mean: Decimal, excess: Decimal, k: int) -> Iterator[Decimal]:
    """log(P(X = i + 1) / P(X = i)) for i = k, k + 1, ... by (3.15), in the
    active decimal context: log((V - 1) / V) + log(n + i) - log(i + 1), the
    two logarithms each carried from the last by `decimal_log_ratio`."""
    n = mean / excess
    log_share = (excess / (1 + excess)).ln()
    log_numerator, log_denominator = (n + k).ln(), Decimal(k + 1).ln()
    while True:
        yield log_share + log_numerator - log_denominator
        # the series of `decimal_log_ratio` is long where its argument is near 1
        log_numerator += decimal_log_ratio(n + k + 1) if n + k >= 1 else ((n + k + 1) / (n + k)).ln()
        log_denominator += decimal_log_ratio(k + 2)
        k += 1


def decimal_log_negative_binomial(mean: Decimal, excess: Decimal, stop: int) -> list[Decimal]:
    """log P(X = k) for k = 0..stop-1 in the active decimal context, by the
    logarithm of (3.15) from log P(X = 0) = -mean log(V) / (V - 1) (3.14);
    `decimal_log_poisson` where the excess is at most 0 or the mean 0."""
    if excess <= 0 or mean == 0:
        return decimal_log_poisson(mean, stop)
    # not ln(1 + excess): 50 digits of 1 + excess hold few or none of a small excess's
    values = [-mean * decimal_log1p(excess) / excess] * stop
    for k, step in zip(range(1, stop), _decimal_log_steps(mean, excess, 0), strict=False):
        values[k] = values[k - 1] + step
    return values


def decimal_probabilities_beyond(
    mean: Decimal, excess: Decimal, log_last: Decimal, stock: int, count: int
) -> Iterator[Decimal]:
    """P(X = k) for k = stock + 1..stock + count, one at a time, continuing
    a table whose last row, `stock`, has log P(X = stock) `log_last`, in the
    active decimal context: each exponentiated from its logarithm as it is
    read. Poisson (`poisson_probabilities_beyond`) where the excess is
    at most 0 or the mean 0."""
    if excess <= 0 or mean == 0:
        yield from poisson_probabilities_beyond(mean, log_last, stock, count)
        return
    log = log_last
    for _, step in zip(range(count), _decimal_log_steps(mean, excess, stock), strict=False):
        log += step
        yield log.exp()
