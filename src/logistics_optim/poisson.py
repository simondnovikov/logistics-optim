"""The probabilities of a Poisson distribution, carried as their logarithms.

A Poisson pipeline's P(X = k) = exp(-mean) mean^k / k! is a product, and a
recursion over it multiplies: from exp(-mean), which is below the range of
a double from a mean of about 708 on. Here every such probability is
computed as its natural logarithm, `log P(X = k)`, which is representable
for any finite mean, and a caller exponentiates it only where it needs the
value itself (a table's `p` column). A probability that is zero is carried
as minus infinity.

In doubles, `log P(X = k)` is Loader's saddle-point form (C. Loader, "Fast
and accurate computation of binomial probabilities", 2000), the one behind
R's `dpois`: -log(2 pi k) / 2 - stirlerr(k) - bd0(k, mean), where neither
term is the difference of two large numbers, so that it keeps its relative
precision whatever the mean. In `Decimal`s, at the context's precision, it
is the recursion log P(X = k + 1) = log P(X = k) + log(mean) - log(k + 1)
from log P(X = 0) = -mean, with log(k + 1) from log(k) by a short series
rather than a logarithm of its own.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from decimal import ROUND_HALF_EVEN, Context, Decimal, localcontext

import numpy as np

# doubles at a time when a probability is continued past a table, so that
# memory does not grow with how far
CHUNK = 1 << 16

_HALF_LOG_TWO_PI = 0.5 * math.log(2 * math.pi)


def _stirling_errors() -> list[float]:
    """stirlerr(n) = log(n!) - (n + 1/2) log(n) + n - log(2 pi) / 2 for n =
    0..15, each computed in 40 decimal digits and rounded once."""
    pi = Decimal("3.14159265358979323846264338327950288419716939937510")
    values = [0.0]
    # every setting given, none copied from a context the host application may have changed
    with localcontext(Context(prec=40, rounding=ROUND_HALF_EVEN, traps=[])):
        half_log_two_pi = (2 * pi).ln() / 2
        factorial = 1
        for n in range(1, 16):
            factorial *= n
            exact = Decimal(factorial).ln() - (n + Decimal("0.5")) * Decimal(n).ln() + n - half_log_two_pi
            values.append(float(exact))
    return values


_STIRLING_ERRORS = np.array(_stirling_errors())

# the series of stirlerr(n) for n above 15: 1/12n - 1/360n^3 + 1/1260n^5 - 1/1680n^7 + 1/1188n^9
_S0, _S1, _S2, _S3, _S4 = 1 / 12, 1 / 360, 1 / 1260, 1 / 1680, 1 / 1188


def _stirlerr(n: np.ndarray) -> np.ndarray:
    """log(n!) - (n + 1/2) log(n) + n - log(2 pi) / 2 for whole n >= 1, as
    R's `stirlerr`: a table up to 15, then as many terms of its series as
    the double needs at that n."""
    small = n <= 15
    m = np.where(small, 16.0, n)
    nn = m * m
    series = np.where(
        m > 500,
        (_S0 - _S1 / nn) / m,
        np.where(
            m > 80,
            (_S0 - (_S1 - _S2 / nn) / nn) / m,
            np.where(
                m > 35,
                (_S0 - (_S1 - (_S2 - _S3 / nn) / nn) / nn) / m,
                (_S0 - (_S1 - (_S2 - (_S3 - _S4 / nn) / nn) / nn) / nn) / m,
            ),
        ),
    )
    return np.where(small, _STIRLING_ERRORS[np.minimum(n, 15).astype(int)], series)


def _bd0(x: np.ndarray, mean: float | np.ndarray) -> np.ndarray:
    """x log(x / mean) + mean - x, the deviance term, for x >= 1 and a
    positive mean: within a factor of 3 of the mean as the series
    (x - mean) v + 2x (v^3/3 + v^5/5 + ...) of v = (x - mean) / (x + mean),
    |v| < 1/2, whose terms are all of one sign and not the difference of
    two large numbers; further away directly, where the terms differ by at
    least a third."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        direct = x * np.log(x / mean) + mean - x
        near = np.abs(x - mean) < 0.5 * (x + mean)
        if not near.any():
            return direct
        v = np.where(near, (x - mean) / (x + mean), 0.0)
        total = (x - mean) * v
        term = 2 * x * v
        v2 = v * v
        # each term at most a quarter of the last, and next to the first, v2^j: as many as bring the
        # largest below 2^-60 of it, past which none changes a total
        largest = float(v2.max())
        terms = 63 if largest >= 0.25 else (math.ceil(-60 * math.log(2) / math.log(largest)) if largest > 0 else 0)
        for j in range(1, min(terms, 63) + 1):
            term = term * v2
            total = total + term / (2 * j + 1)
    return np.where(near, total, direct)


def log_poisson(mean: float, start: int, stop: int) -> np.ndarray:
    """log P(X = k) for k = start..stop-1, X Poisson with this finite,
    non-negative mean, in doubles (Loader's saddle-point form): -mean at k
    = 0, minus infinity where the probability is zero (k >= 1 at a mean of
    zero)."""
    k = np.arange(start, stop, dtype=float)
    if mean == 0:
        return np.where(k == 0, 0.0, -np.inf)
    return log_poissons(mean, k)


def log_poissons(mean: float | np.ndarray, k: np.ndarray) -> np.ndarray:
    """`log_poisson` at the whole numbers `k` for a mean above 0, or for a
    column of them, a row each, whose values do not depend on the other
    rows."""
    positive = np.maximum(k, 1.0)
    log = -np.log(positive) / 2 - _HALF_LOG_TWO_PI - _stirlerr(positive) - _bd0(positive, mean)
    return np.where(k == 0, -mean, log)


def decimal_log_poisson(mean: Decimal, stop: int) -> list[Decimal]:
    """log P(X = k) for k = 0..stop-1 in the active decimal context, by the
    recursion log P(X = k + 1) = log P(X = k) + log(mean) - log(k + 1) from
    -mean at k = 0 (`decimal_log_integers` for the log(k)). Minus infinity
    where the probability is zero."""
    log_mean = _decimal_log(mean)
    # allocated whole: a size no machine has the address space for fails here,
    # not after hours of filling
    values = [-mean] * stop
    logs = decimal_log_integers(stop)
    for k in range(1, stop):
        values[k] = values[k - 1] + log_mean - logs[k]
    return values


def decimal_log_integers(stop: int) -> list[Decimal]:
    """log(k) for k = 0..stop-1 (0 in place of log(0)) in the active decimal
    context, without a logarithm per k: log(2) + log(k / 2) for an even k,
    log(k - 1) + `decimal_log_ratio(k)` for an odd one, so that each is
    within a few units in the last place of the context's precision."""
    logs = [Decimal(0)] * max(stop, 2)
    log_two = Decimal(2).ln()
    for k in range(2, stop):
        logs[k] = log_two + logs[k // 2] if k % 2 == 0 else logs[k - 1] + decimal_log_ratio(k)
    return logs[:stop]


def decimal_log_ratio(k: int | Decimal) -> Decimal:
    """log(k / (k - 1)) for k >= 2, whole or not, in the active decimal context: 2
    atanh(x) = 2 (x + x^3/3 + x^5/5 + ...) at x = 1 / (2k - 1), summed
    until a term no longer changes the total."""
    x = Decimal(1) / (2 * k - 1)
    square = x * x
    total, power, j = x, x, 1
    while True:
        power *= square
        j += 2
        new = total + power / j
        if new == total:
            return 2 * total
        total = new


# where |z| is below this, ln(1 + z) and exp(z) - 1 are summed as their series
SERIES_BELOW = Decimal("0.01")


def decimal_log1p(z: Decimal) -> Decimal:
    """ln(1 + z) to the context's precision: the series z - z^2/2 + ...
    where |z| is small, so that 1 + z does not lose z's digits."""
    if z.is_nan() or abs(z) >= SERIES_BELOW:
        return (1 + z).ln()
    total = Decimal(0)
    power = z
    k = 1
    while True:
        new = total + power / k
        if new == total:
            return total
        total = new
        power *= -z
        k += 1


def decimal_expm1(y: Decimal) -> Decimal:
    """exp(y) - 1 to the context's precision: the series y + y^2/2! + ...
    where |y| is small, so that exp(y) does not round to 1."""
    if y.is_nan() or abs(y) >= SERIES_BELOW:
        return y.exp() - 1
    total = Decimal(0)
    term = y
    k = 1
    while True:
        new = total + term
        if new == total:
            return total
        total = new
        k += 1
        term = term * y / k


def _decimal_log(mean: Decimal) -> Decimal:
    return mean.ln() if mean > 0 else Decimal("-Infinity")


def poisson_probabilities_beyond(mean: float | Decimal, log_last: float | Decimal, stock: int, count: int) -> Iterator:
    """P(X = k) for k = stock + 1..stock + count, one at a time, continuing a
    table whose last row, `stock`, has log P(X = stock) `log_last`: from the
    logarithms, each exponentiated as it is read, in the arithmetic of
    `mean` (`Decimal`s in the active decimal context). Doubles are
    computed `CHUNK` at a time, so memory does not grow with `count`."""
    if isinstance(mean, Decimal):
        log_mean = _decimal_log(mean)
        log, log_k = log_last, Decimal(max(stock, 1)).ln()
        for k in range(stock + 1, stock + count + 1):
            log_k = log_k + decimal_log_ratio(k) if k >= 2 else Decimal(0)
            log = log + log_mean - log_k
            yield log.exp()
        return
    for first in range(stock + 1, stock + count + 1, CHUNK):
        yield from np.exp(log_poisson(mean, first, min(first + CHUNK, stock + count + 1))).tolist()
