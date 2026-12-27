"""What several of Model 3's test files use: its measures summed term by term."""

import itertools
import math

from logistics_optim.models.depot_multi_site_single_lru import (
    DepotMultiSiteSingleLRUInput,
    Site,
)


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    """Number of failures before r = mean / (ratio - 1) successes of
    probability 1 / ratio: mean `mean`, variance `ratio * mean`."""
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


def tail_moments(pmf, s: int, terms: int = 400) -> tuple[float, float, float]:
    """P(X > s), E[(X - s)+] and Var[(X - s)+], summed term by term."""
    ks = range(s + 1, s + terms)
    backorder = sum(pmf(k) for k in ks)
    ebo = sum((k - s) * pmf(k) for k in ks)
    second = sum((k - s) ** 2 * pmf(k) for k in ks)
    return backorder, ebo, second - ebo**2


def small(approximation: str = "vari-metric", cost_cap: float = 7.0) -> DepotMultiSiteSingleLRUInput:
    return DepotMultiSiteSingleLRUInput(
        unit_price=1.0,
        repair_turnaround_time=3.0,
        transit_time_site_to_depot=1.0,
        transit_time_depot_to_site=1.0,
        sites=[Site(site_name="a", demand_rate=0.5), Site(site_name="b", demand_rate=0.3)],
        cost_cap=cost_cap,
        approximation=approximation,
    )


def direct_site_pmf(params: DepotMultiSiteSingleLRUInput, depot_stock: int, site: Site):
    """The site's pipeline distribution from the source's definitions, by
    direct summation: the depot's backorders, the binomial split of them to
    the site (3.3)-(3.6), and the distribution the approximation takes."""
    lam_0 = sum(b.demand_rate for b in params.sites)
    depot_mean = lam_0 * (params.transit_time_site_to_depot + params.repair_turnaround_time)
    _, ebo_0, vbo_0 = tail_moments(lambda k: poisson_pmf(depot_mean, k), depot_stock)
    share = site.demand_rate / lam_0
    in_transit = site.demand_rate * params.transit_time_depot_to_site
    mean = in_transit + share * ebo_0
    variance = in_transit + share * (1 - share) * ebo_0 + share**2 * vbo_0
    if params.approximation == "metric" or depot_stock == 0:
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_site_ebo(params: DepotMultiSiteSingleLRUInput, depot_stock: int, site: Site, stock: int) -> float:
    """EBO_j(s_0, s_j) by direct summation over `direct_site_pmf`."""
    return tail_moments(direct_site_pmf(params, depot_stock, site), stock)[1]


def direct_systems_down(pmfs: list, stocks: list[int], fleet: int, terms: int = 80) -> float:
    """E[min(B, N)], B = sum_j (X_j - s_j)+ over independent X_j, by direct
    summation over every combination of the X_j up to `terms`."""
    total = 0.0
    for xs in itertools.product(range(terms), repeat=len(pmfs)):
        backorders = sum(max(x - s, 0) for x, s in zip(xs, stocks, strict=True))
        total += min(backorders, fleet) * math.prod(pmf(x) for pmf, x in zip(pmfs, xs, strict=True))
    return total


def southwest_boundary(y: list[float]) -> list[bool]:
    """A point (i, y[i]) is on the southwestern boundary when it lies on or
    below every segment between a point to its left and one to its right,
    and no point before it is lower or as low."""
    n = len(y)
    end = y.index(min(y))
    return [
        i <= end
        and all(
            y[i] <= y[j] + (y[k] - y[j]) * (i - j) / (k - j) + 1e-12 for j in range(i) for k in range(i + 1, n)
        )
        for i in range(n)
    ]
