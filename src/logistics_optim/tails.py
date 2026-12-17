"""A pipeline's backorder moments from its probabilities, in doubles.

For the number X in a repair pipeline and a stock level s, the source
defines the shortage probability R(s) = P(X > s), (1.6), and the expected
backorders EBO(s) = sum_{k > s} (k - s) P(X = k), (1.9); the variance of
the backorders is VBO(s) = Var[(X - s)+]. Here each row is computed from
these definitions, not by the recursions (1.7), (1.11) and (1.18) from the
row before: a recursion subtracts, so its absolute rounding error stays
near that of its first rows while the values it is subtracted from fall,
and far beyond the mean it has no correct digit left.

Every sum is of the probabilities P(X = k) themselves, each exponentiated
from its logarithm (Loader's form, for a Poisson pipeline
`logistics_optim.poisson.log_poisson` and for a negative binomial one
`logistics_optim.negative_binomial.log_negative_binomial`, within a few
units in the last place of its own size), and runs over whichever side of the mean has the
small terms, so that every term added is positive and each sum grows from
its small end:

- above the mean (and at every row of a mean below 1, where 1 - P(X <= 0)
  would cancel), from the right tail: R(s) = sum_{k > s} P(X = k),
  EBO(s) = sum_{j >= s} R(j) and E[((X - s)+)^2] = sum_{j >= s} (2 (j - s)
  + 1) R(j), and VBO = E[((X - s)+)^2] - EBO^2, summed backward from the
  first level past the rows where what is left of the tail is below 2^-64
  of every row's value (`_right_end`), or where P(X = k) is zero in doubles;
- below it, from the left tail F(j) = P(X <= j) = sum_{k <= j} P(X = k),
  summed forward from where it is zero in doubles, with Z = (s - X)+: A(s)
  = E[Z] = sum_{j < s} F(j), E[Z^2] = sum_{j < s} (2 (s - j) - 1) F(j),
  and, since (X - s)+ = X - s + Z and (X - s)+ Z = 0 ((1.1), (1.2)),
  EBO(s) = mean - s + A(s), VBO(s) = Var(X) - E[Z^2] - 2 (mean - s) A(s)
  - A(s)^2, where the subtracted terms are small next to Var(X), and R(s)
  = 1 - F(s). The developer allowed this form below the mean (#89).

A negative binomial's mean can lie far out in its right tail (its mass near
0 and a few large values), where 1 - F would cancel: its rows are split one
standard deviation below the mean instead of at it, where F is at most 1/2
(Cantelli).

The probabilities are taken `CHUNK` stock levels at a time, each sum
carried from one chunk to the next, so that memory grows with the rows
asked for and not with how far the sums reach.

With a fleet of N systems, the expected share of systems up is 1 - (EBO(s)
- EBO(s + N)) / N (`share_up`), which below the mean subtracts two values
of about mean - s; there it is the same sum from the left, (A(s + N) -
A(s)) / N, the mean of F over the N levels, and never negative.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np

from .negative_binomial import log_negative_binomial
from .poisson import log_poisson

# stock levels whose probabilities are held at once
CHUNK = 1 << 16


class Moments(NamedTuple):
    """For a run of stock levels: P(X = s), R(s), EBO(s), VBO(s), P(X <= s),
    and A(s) = E[(s - X)+] where the row was summed from the left (NaN
    where it was not)."""

    p: np.ndarray
    r: np.ndarray
    ebo: np.ndarray
    vbo: np.ndarray
    at_most: np.ndarray
    below: np.ndarray


# a probability below exp(-750) is zero in doubles (the smallest is about
# exp(-744.4)), and Chernoff's bounds put a Poisson tail below it this far
# from the mean: P(X >= mean + t) <= exp(-mean h(t / mean)), h(u) = (1 + u)
# log(1 + u) - u >= u^2 / (2 (1 + u / 3)), and P(X <= mean - t) <=
# exp(-t^2 / (2 mean))
_LOG_ZERO = 750.0
# below it a double starts to lose digits (the smallest normal one is 2e-308)
_SMALLEST_PRECISE = 1e-290
# and how far P(X = k) has to fall past the rows before the tail beyond adds
# nothing to them: 2^-66, and the bound's other factors (`_right_end`)
_LOG_NEGLIGIBLE = 110.0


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
    """R(s), EBO(s), VBO(s) and P(X <= s) for s = start..stop-1, X Poisson
    with this finite, non-negative mean, as arrays of doubles (module
    docstring)."""
    return backorder_moments(
        lambda first, end: log_poisson(mean, first, end),
        mean,
        mean,
        start,
        stop,
        lowest=max(0, math.floor(mean) - _poisson_reach(mean)),
        zero_from=_poisson_zero_from(mean),
        right_from=_poisson_right_from(mean),
        # P(X = k + 1) / P(X = k) = mean / (k + 1), falling with k
        ratio_from=lambda k: mean / (k + 1),
    )


def negative_binomial_backorder_moments(mean: float, excess: float, start: int, stop: int) -> Moments:
    """`poisson_backorder_moments` for a negative binomial X with this
    finite, non-negative mean and `excess` V - 1, its variance-to-mean
    ratio V less 1; the Poisson's own where the excess is at most 0 or the
    mean 0."""
    if excess <= 0 or mean == 0:
        return poisson_backorder_moments(mean, start, stop)
    mean, excess = float(mean), float(excess)
    ratio = 1 + excess
    # P(X = k + 1) / P(X = k) = (mean + (V - 1) k) / (V (k + 1)) approaches (V - 1) / V from one side
    limit = excess / ratio
    return backorder_moments(
        lambda first, end: log_negative_binomial(mean, excess, first, end),
        mean,
        mean * ratio,
        start,
        stop,
        lowest=max(0, math.floor(mean) - _negative_binomial_reach(mean, ratio)),
        zero_from=_negative_binomial_zero_from(mean, ratio, _LOG_ZERO),
        settled_from=_negative_binomial_settled_from(mean, ratio, stop),
        right_from=_negative_binomial_right_from(mean, ratio),
        ratio_from=lambda k: np.maximum((mean + excess * k) / (ratio * (k + 1)), limit),
    )


def _negative_binomial_reach(mean: float, ratio: float) -> int:
    """`_poisson_reach` with the variance mean V: P(X <= mean - t) <=
    exp(-t^2 / (2 mean V)), as tilting X down only lowers its variance."""
    return math.ceil(math.sqrt(2 * _LOG_ZERO) * math.sqrt(mean) * math.sqrt(ratio)) + 2


def _negative_binomial_zero_from(mean: float, ratio: float, log_below: float) -> int:
    """A stock level from which P(X > s) is below exp(-`log_below`). X's
    cumulants are n sum_j (j - 1)! S(m, j) (V - 1)^j, S(m, j) the Stirling
    numbers of the second kind, at most m! / 2 times the variance v = mean
    V times V^(m - 2), so X is sub-gamma with scale V: P(X >= mean + t) <=
    exp(-t^2 / (2 (v + V t))), which is exp(-L) at t = L V + sqrt(L^2 V^2 +
    2 L v)."""
    spread = log_below * ratio
    root = math.hypot(spread, math.sqrt(2 * log_below) * math.sqrt(mean) * math.sqrt(ratio))
    return math.ceil(mean + spread + root) + 1


def _negative_binomial_settled_from(mean: float, ratio: float, stop: int) -> int:
    """A level by which the tail past row `stop` adds nothing to the rows
    (`_right_end`), within which that is looked for: as far past `stop`, or
    the mean, as P(X > s) takes to fall by exp(-`_LOG_NEGLIGIBLE`)."""
    fall = _negative_binomial_zero_from(mean, ratio, _LOG_NEGLIGIBLE) - math.floor(mean)
    return max(stop, math.floor(mean)) + fall


def _poisson_right_from(mean: float) -> int:
    """The first row summed from the right: the first above the mean, or
    every row of a mean below 1, where row 0's R(0) = 1 - P(X <= 0) would
    cancel."""
    return math.floor(mean) + 1 if mean >= 1 else 0


def _negative_binomial_right_from(mean: float, ratio: float) -> int:
    """The same, one standard deviation lower (module docstring)."""
    return max(0, math.floor(mean - math.sqrt(mean) * math.sqrt(ratio)) + 1)


def poisson_levels_read(mean: float, start: float, stop: float) -> float:
    """At most the stock levels whose probabilities
    `poisson_backorder_moments(mean, start, stop)` evaluates, known without
    evaluating them, for `work`: its rows, and the levels below them that
    the left sums start from and above them up to where the right sums
    start."""
    split = min(max(_poisson_right_from(mean), start), stop)
    levels = stop - start
    if start < split:
        lowest = min(max(math.floor(mean) - _poisson_reach(mean), 0), split)
        levels += max(0, start - lowest)
    if split < stop:
        levels += max(0, _poisson_zero_from(mean) - stop)
    return float(levels)


def levels_beyond(
    mean: float, ratio: float, rows: float, *, least_mean: float = 0.0, from_zero: bool = True
) -> float:
    """At most the stock levels beyond its own rows whose probabilities a
    table evaluates, for `work`: for any last row up to `rows`, any mean
    from `least_mean` up to `mean` and any variance-to-mean ratio from 1
    (the Poisson) up to `ratio`, known without evaluating them.

    The tail is read only where some row is summed from the right, which
    the rows of a table far below its mean are not, from the last row, at
    least a standard deviation below the mean, to where it is zero or
    negligible (`_negative_binomial_settled_from`). A table whose rows do
    not start at 0 (`from_zero`) also reads the levels below them from
    where P(X <= k) is a double. Where that and the rows are more than
    `CHUNK`, they count up to three times, as the search for the place
    doubles its probes and the sums read the levels again."""
    if not (math.isfinite(mean) and math.isfinite(ratio) and math.isfinite(least_mean)):
        return math.inf
    beyond = 0.0
    # both levels below the mean rise with it where they are positive; a mean just above 0 has the first at 0
    if rows > (_negative_binomial_right_from(least_mean, ratio) if least_mean >= 1 else 0):
        last = max(_poisson_zero_from(mean), _negative_binomial_zero_from(mean, ratio, _LOG_NEGLIGIBLE))
        beyond = last - math.floor(mean) + math.sqrt(mean) * math.sqrt(ratio) + 1
    if not from_zero:
        lowest = max(0, math.floor(least_mean) - _negative_binomial_reach(least_mean, ratio))
        beyond += min(_negative_binomial_reach(mean, ratio), max(0.0, rows - lowest))
    return beyond if rows + beyond <= CHUNK else 3 * beyond


def backorder_moments(
    log_pmf: Callable[[int, int], np.ndarray],
    mean: float,
    variance: float,
    start: int,
    stop: int,
    *,
    lowest: int,
    zero_from: int,
    right_from: int,
    ratio_from: Callable[[np.ndarray], np.ndarray],
    settled_from: int | None = None,
) -> Moments:
    """R(s), EBO(s), VBO(s) and P(X <= s) for s = start..stop-1 of a
    distribution on the integers from 0 with this mean and variance, from
    its `log_pmf(first, end)`, log P(X = k) for k = first..end-1 (module
    docstring). Below `lowest`, P(X <= k) is zero in doubles, and from
    `zero_from` on, P(X > k) is; the rows from `right_from` on are summed
    from the right; `ratio_from(k)` bounds P(X = j + 1) / P(X = j) for
    every j >= k. `settled_from`, where the tail is expected to add nothing
    to the rows any more, only saves evaluations: the probabilities up to it
    are taken at once, where they are at most `CHUNK`."""
    split = min(max(right_from, start), stop)
    # the levels the sums read: from `lowest` for rows summed from the left, up to `zero_from` for the others
    low = min(max(lowest, 0), split) if start < split else split
    high = min(zero_from, settled_from or zero_from) if split < stop else split
    if 0 < high - low <= CHUNK:
        # few enough to take every probability at once: one evaluation, sliced
        held, evaluate = log_pmf(low, high), log_pmf
        log_pmf = lambda first, end: held[first - low : end - low] if end <= high else evaluate(first, end)
    parts = []
    if start < split:
        parts.append(_from_left(log_pmf, mean, variance, start, split, lowest))
    if split < stop:
        parts.append(_from_right(log_pmf, split, stop, _right_end(log_pmf, split, stop, zero_from, ratio_from, high)))
    moments = parts[0] if len(parts) == 1 else Moments(*(np.concatenate(c) for c in zip(*parts, strict=True)))
    if start == 0:
        # (1.8): with no stock every unit in the pipeline is a backorder, EBO(0) the mean and VBO(0) the
        # variance, exactly, as the sums from the left give them, and the right ones to rounding
        moments.ebo[0], moments.vbo[0] = mean, variance
    return moments


def _exclusive_cumsum(values: np.ndarray) -> np.ndarray:
    """sum_{i < j} values[i] for each j."""
    return np.concatenate([[0.0], np.cumsum(values)])[:-1]


def _from_left(
    log_pmf: Callable[[int, int], np.ndarray], mean: float, variance: float, start: int, stop: int, lowest: int
) -> Moments:
    """Rows start..stop-1, all at most the mean, from the left tail, summed
    forward from `lowest`, `CHUNK` levels at a time from there (every run
    of one distribution alike, so that two runs agree on A(s),
    `share_up`)."""
    lowest = min(max(lowest, 0), stop)
    columns: list[tuple[np.ndarray, ...]] = []
    if start < lowest:
        # rows where F is zero in doubles: Z is 0, (X - s)+ is X - s
        far = float(start) + np.arange(lowest - start, dtype=float)
        columns.append((far, np.zeros(far.size), np.zeros(far.size), np.zeros(far.size), np.zeros(far.size)))
    at_most = below = second = 0.0  # F, A and E[Z^2] carried to the chunk's first level
    for first in range(lowest, stop, CHUNK):
        end = min(first + CHUNK, stop)
        p = np.exp(log_pmf(first, end))
        f = at_most + np.cumsum(p)
        a = below + _exclusive_cumsum(f)
        # E[Z^2](s + 1) = E[Z^2](s) + 2 A(s) + F(s)
        z2 = second + _exclusive_cumsum(2 * a + f)
        at_most, below, second = f[-1], a[-1] + f[-1], z2[-1] + 2 * a[-1] + f[-1]
        if end > start:
            cut = max(start - first, 0)
            s = float(first) + np.arange(cut, end - first, dtype=float)
            columns.append((s, p[cut:], f[cut:], a[cut:], z2[cut:]))
    s, p, f, a, z2 = (np.concatenate(column) for column in zip(*columns, strict=True))
    distance = mean - s
    # distance * a first: 2 * distance overflows at a mean near the largest double, where a is 0
    return Moments(p, 1 - f, distance + a, variance - (z2 + 2 * (distance * a) + a * a), f, a)


def _right_end(
    log_pmf: Callable[[int, int], np.ndarray],
    start: int,
    stop: int,
    zero_from: int,
    ratio_from: Callable[[np.ndarray], np.ndarray],
    held_to: int,
) -> int:
    """Where the right sums of rows start..stop-1 may start: the first
    level K from `stop` on where what the tail beyond it adds to any row's
    R, EBO or E[((X - s)+)^2] is below 2^-64 of that row's value, or
    `zero_from`. With rho = `ratio_from(K)` below 1, the probabilities from
    K on are at most P(X = K) rho^i, so the tail adds at most about (K -
    start + 1)^2 P(X = K) / (1 - rho)^3 to a row, whose value is at least
    P(X = stop). No probe crosses `held_to`, up to which the probabilities
    may be held already."""
    if stop >= zero_from:
        return zero_from
    (log_stop,) = log_pmf(stop, stop + 1)
    if log_stop == -math.inf:
        return stop
    target = log_stop - 66 * math.log(2)
    first, step = stop, 64
    while first < zero_from:
        end = min(first + step, zero_from, held_to if first < held_to else zero_from)
        k = np.arange(first, end, dtype=float)
        rho = np.minimum(ratio_from(k), 1.0)
        with np.errstate(divide="ignore"):
            bound = log_pmf(first, end) + 2 * np.log(k - start + 1) - 3 * np.log1p(-rho)
        enough = (rho < 1) & (bound <= target)
        if enough.any():
            return first + int(np.argmax(enough))
        # each probe at most `CHUNK` levels, so that memory does not grow with the mean
        first, step = end, min(2 * step, CHUNK)
    return zero_from


def _from_right(log_pmf: Callable[[int, int], np.ndarray], start: int, stop: int, zero_from: int) -> Moments:
    """Rows start..stop-1, all above the mean, from the right tail, summed
    backward from `zero_from` (here where the tail beyond adds nothing,
    `_right_end`), `CHUNK` levels at a time from there; zero from there
    on."""
    rows = stop - start
    computed = max(0, min(stop, zero_from) - start)
    kept: list[tuple[np.ndarray, ...]] = []
    tail = ebo_after = second_after = 0.0  # R, EBO and E[((X - s)+)^2] at the level after the chunk's last
    end = zero_from
    while end > start:
        first = max(start, end - CHUNK)
        p = np.exp(log_pmf(first, end))
        # R(s) = sum_{k > s} P(X = k): the chunk's probabilities above s, and the tail above the chunk
        r = tail + np.concatenate([np.cumsum(p[:0:-1])[::-1], [0.0]])
        ebo = ebo_after + np.cumsum(r[::-1])[::-1]
        after = np.concatenate([ebo[1:], [ebo_after]])
        second = second_after + np.cumsum((2 * after + r)[::-1])[::-1]
        tail, ebo_after, second_after = r[0] + p[0], ebo[0], second[0]
        if first < start + computed:
            keep = slice(0, min(end, start + computed) - first)
            kept.append((p[keep], r[keep], ebo[keep], second[keep]))
        end = first
    zeros = np.zeros(rows - computed)
    if kept:
        p, r, ebo, second = (np.concatenate([*column[::-1], zeros]) for column in zip(*kept, strict=True))
    else:
        p, r, ebo, second = (np.zeros(rows) for _ in range(4))
    return Moments(p, r, ebo, second - ebo * ebo, 1 - r, np.full(rows, np.nan))


def log_at_most(mean: float, excess: float, moments: Moments) -> np.ndarray:
    """log P(X <= s) for every row s of `moments`, the
    `negative_binomial_backorder_moments` of this mean and excess from row
    0 on: log(1 - R(s)) from R(s) where that is the smaller of the two, log
    F(s) where F(s) is, and where F(s) is below the range of a double the
    logarithm of the same sum, from the logarithms of its terms."""
    with np.errstate(divide="ignore"):
        log = np.where(moments.r < 0.5, np.log1p(-moments.r), np.log(moments.at_most))
    # F rises with s: the rows below the range come first
    tiny = int(np.count_nonzero(moments.at_most < _SMALLEST_PRECISE))
    if tiny:
        log[:tiny] = np.logaddexp.accumulate(log_negative_binomial(mean, excess, 0, tiny))
    return log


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
