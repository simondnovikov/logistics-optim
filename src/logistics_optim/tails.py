"""A pipeline's backorder moments from its tail probabilities, in doubles.

For the number X in a repair pipeline and a stock level s, the source
defines the shortage probability R(s) = P(X > s), (1.6), and the expected
backorders EBO(s) = sum_{k > s} (k - s) P(X = k), (1.9); the variance of
the backorders is VBO(s) = Var[(X - s)+]. Here each row is computed from
these definitions, not by the recursions (1.7), (1.11) and (1.18) from the
row before: a recursion subtracts, so its absolute rounding error stays
near that of its first rows while the values it is subtracted from fall,
and far beyond the mean it has no correct digit left.

R(s) comes from the distribution's own tail function (a regularized
incomplete gamma function for a Poisson pipeline, SciPy's `pdtrc`), which
keeps its relative precision however small R is. The sums are taken over
whichever side of the mean has the small terms, so that every term added
is positive and the sum grows from its small end:

- at or above the mean, from the right tail: EBO(s) = sum_{j >= s} R(j)
  and E[((X - s)+)^2] = sum_{j >= s} (2 (j - s) + 1) R(j), summed backward
  from where R(j) is zero in doubles, and VBO = E[((X - s)+)^2] - EBO^2;
- below it, from the left tail F(j) = P(X <= j) (`pdtr`), with Z = (s -
  X)+: A(s) = E[Z] = sum_{j < s} F(j), E[Z^2] = sum_{j < s} (2 (s - j) - 1)
  F(j), and, since (X - s)+ = X - s + Z and (X - s)+ Z = 0,
  EBO(s) = mean - s + A(s) and VBO(s) = Var(X) - E[Z^2] - 2 (mean - s) A(s)
  - A(s)^2, where the subtracted terms are small next to Var(X).

With a fleet of N systems, the expected share of systems up is 1 - (EBO(s)
- EBO(s + N)) / N (`share_up`), which below the mean subtracts two values
of about mean - s; there it is the same sum from the left, (A(s + N) -
A(s)) / N, the mean of F over the N levels, and never negative.

Against 70-digit values at the default horizon, every row of R, EBO and
VBO is within about 5e-14 of its own size at means from 0.5 to 100,000,
where the recursions' far rows have no correct digit and some are
negative.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from scipy.special import pdtr, pdtrc


class Moments(NamedTuple):
    """R(s), EBO(s) and VBO(s) for a run of stock levels, and A(s) = E[(s -
    X)+] where the row was summed from the left (NaN where it was not)."""

    r: np.ndarray
    ebo: np.ndarray
    vbo: np.ndarray
    below: np.ndarray


# a probability below exp(-750) is zero in doubles (the smallest is about
# exp(-744.4)), and Chernoff's bounds put a Poisson tail below it this far
# from the mean: P(X >= mean + t) <= exp(-mean h(t / mean)), h(u) = (1 + u)
# log(1 + u) - u >= u^2 / (2 (1 + u / 3)), and P(X <= mean - t) <=
# exp(-t^2 / (2 mean))
_LOG_ZERO = 750.0


def _poisson_reach(mean: float) -> int:
    """How far below the mean P(X <= k) is still a double."""
    return math.ceil(math.sqrt(2 * _LOG_ZERO) * math.sqrt(mean)) + 2


def _poisson_zero_from(mean: float) -> int:
    """A stock level from which P(X > s) is zero in doubles: t^2 = 2
    `_LOG_ZERO` (mean + t / 3) above the mean."""
    third = 2 * _LOG_ZERO / 3
    # the root of t^2 - third t - 2 _LOG_ZERO mean, without squaring the mean's root past a double
    return math.ceil(mean + (third + math.hypot(third, math.sqrt(8 * _LOG_ZERO) * math.sqrt(mean))) / 2) + 1


def poisson_backorder_moments(mean: float, start: int, stop: int) -> Moments:
    """R(s), EBO(s) and VBO(s) for s = start..stop-1, X Poisson with this
    finite, non-negative mean, as arrays of doubles (module docstring)."""
    return backorder_moments(
        lambda k: pdtr(k, mean),
        lambda k: pdtrc(k, mean),
        mean,
        mean,
        start,
        stop,
        lowest=max(0, math.floor(mean) - _poisson_reach(mean)),
        zero_from=_poisson_zero_from(mean),
    )


def poisson_levels_read(mean: float, start: float, stop: float) -> float:
    """The stock levels `poisson_backorder_moments(mean, start, stop)`
    evaluates its tail functions at, known without evaluating them, for
    `work`: its rows, and the levels below them that the left sums start
    from and above them up to where the right sums start."""
    split = min(max(math.floor(mean) + 1, start), stop)
    levels = stop - start
    if start < split:
        lowest = min(max(math.floor(mean) - _poisson_reach(mean), 0), split)
        levels += max(0, start - lowest)
    if split < stop:
        levels += max(0, _poisson_zero_from(mean) - stop)
    return float(levels)


def _levels(first: float, count: int) -> np.ndarray:
    """The stock levels first..first+count-1 as doubles."""
    return float(first) + np.arange(count, dtype=float)


def backorder_moments(
    cdf: Callable[[np.ndarray], np.ndarray],
    sf: Callable[[np.ndarray], np.ndarray],
    mean: float,
    variance: float,
    start: int,
    stop: int,
    *,
    lowest: int,
    zero_from: int,
) -> Moments:
    """R(s), EBO(s) and VBO(s) for s = start..stop-1 of a distribution on
    the integers from 0 with this mean and variance, from its `cdf` P(X <=
    k) and `sf` P(X > k), each evaluated on an array of stock levels
    (module docstring). Below `lowest` the cdf is zero in doubles, and from
    `zero_from` on the sf is: the right sums start there."""
    split = min(max(math.floor(mean) + 1, start), stop)
    parts = []
    if start < split:
        parts.append(_from_left(cdf, sf, mean, variance, start, split, lowest))
    if split < stop:
        parts.append(_from_right(sf, split, stop, zero_from))
    if len(parts) == 1:
        return parts[0]
    return Moments(*(np.concatenate(columns) for columns in zip(*parts, strict=True)))


def _from_left(
    cdf: Callable[[np.ndarray], np.ndarray],
    sf: Callable[[np.ndarray], np.ndarray],
    mean: float,
    variance: float,
    start: int,
    stop: int,
    lowest: int,
) -> Moments:
    """Rows start..stop-1, all at most the mean, from the left tail."""
    # every run sums A from the same level, so that two runs of one mean agree on A(s) (`share_up`)
    lowest = min(max(lowest, 0), stop)
    s = _levels(lowest, stop - lowest)
    f = cdf(s)
    a = np.concatenate([[0.0], np.cumsum(f)])[:-1]  # A(s) = sum_{j < s} F(j)
    z2 = np.concatenate([[0.0], np.cumsum(2 * a + f)])[:-1]  # E[Z^2](s + 1) = E[Z^2](s) + 2 A(s) + F(s)
    below = mean - s
    moments = Moments(sf(s), below + a, variance - (z2 + 2 * below * a + a * a), a)
    if start >= lowest:
        return Moments(*(column[start - lowest :] for column in moments))
    # rows where F is zero in doubles: Z is 0, (X - s)+ is X - s
    far = _levels(start, lowest - start)
    head = Moments(sf(far), mean - far, np.full(far.size, float(variance)), np.zeros(far.size))
    return Moments(*(np.concatenate(columns) for columns in zip(head, moments, strict=True)))


def _from_right(sf: Callable[[np.ndarray], np.ndarray], start: int, stop: int, zero_from: int) -> Moments:
    """Rows start..stop-1, all above the mean, from the right tail, summed
    backward from `zero_from`; zero from there on."""
    rows = stop - start
    computed = max(0, min(stop, zero_from) - start)
    r = sf(_levels(start, max(0, zero_from - start)))
    ebo = np.cumsum(r[::-1])[::-1]
    # E[((X - s)+)^2] = E[((X - s - 1)+)^2] + 2 EBO(s + 1) + R(s)
    after = np.concatenate([ebo[1:], [0.0]])
    second = np.cumsum((2 * after + r)[::-1])[::-1]
    zeros = np.zeros(rows - computed)
    return Moments(
        np.concatenate([r[:computed], zeros]),
        np.concatenate([ebo[:computed], zeros]),
        np.concatenate([second[:computed] - ebo[:computed] ** 2, zeros]),
        np.full(rows, np.nan),
    )


def share_up(table: Moments, beyond: Moments, number_of_systems: int) -> np.ndarray:
    """The expected share of systems up, 1 - E[min((X - s)+, N)] / N, for
    every row s of `table` (stock levels 0..len - 1), with `beyond` the
    moments at stock levels max(len, N)..len - 1 + N (module docstring)."""
    rows = len(table.ebo)
    shift = min(number_of_systems, rows)
    ebo_up = np.concatenate([table.ebo[shift:], beyond.ebo])
    below_up = np.concatenate([table.below[shift:], beyond.below])
    with np.errstate(invalid="ignore"):
        left = (below_up - table.below) / number_of_systems
    return np.where(np.isnan(below_up), 1 - (table.ebo - ebo_up) / number_of_systems, left)
