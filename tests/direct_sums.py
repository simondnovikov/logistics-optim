"""What the tests hold the models' results to, from its definition and without the package: two distributions, the
moments of their right tails, and a convex hull."""

import math
from collections.abc import Callable


def poisson_pmf(mean: float, k: int) -> float:
    if mean == 0:
        return float(k == 0)
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    """Number of failures before r = mean / (ratio - 1) successes of
    probability 1 / ratio: mean `mean`, variance `ratio * mean`."""
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


def tail_moments(pmf: Callable[[int], float], s: int, terms: int = 400) -> tuple[float, float, float]:
    """P(X > s), E[(X - s)+] and Var[(X - s)+], summed term by term."""
    beyond = [(k - s, pmf(k)) for k in range(s + 1, s + terms)]
    ebo = sum(b * p for b, p in beyond)
    return sum(p for _, p in beyond), ebo, sum(b * b * p for b, p in beyond) - ebo**2


def lower_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The vertices of the southwestern boundary of the points' convex hull."""
    lowest: dict[float, float] = {}
    for x, y in points:
        x = round(x, 9)
        lowest[x] = min(y, lowest.get(x, math.inf))
    hull: list[tuple[float, float]] = []
    for x, y in sorted(lowest.items()):
        if hull and y >= hull[-1][1]:
            continue
        while len(hull) >= 2:
            (xa, ya), (xb, yb) = hull[-2:]
            if (yb - ya) * (x - xa) < (y - ya) * (xb - xa):
                break
            hull.pop()
        hull.append((x, y))
    return hull
