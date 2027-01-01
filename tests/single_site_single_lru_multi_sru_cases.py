"""What several of Model 4's test files use: inputs, and its measures summed term by term."""

import itertools
import math

import pandas as pd
from direct_sums import negative_binomial_pmf, poisson_pmf, tail_moments

from logistics_optim.models.single_site_single_lru_multi_sru import (
    SRU,
    SingleSiteSingleLRUMultiSRUInput,
)


def small(
    approximation: str = "vari-metric",
    *,
    lru_cost: float = 3.0,
    b_cost: float = 2.0,
    cost_cap: float = 12.0,
    lru_time: float = 1.0,
) -> SingleSiteSingleLRUMultiSRUInput:
    return SingleSiteSingleLRUMultiSRUInput(
        unit_price=lru_cost,
        repair_turnaround_time_sru_in_stock=lru_time,
        srus=[
            SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
            SRU(sru_name="b", demand_rate=0.3, repair_turnaround_time=4.0, unit_price=b_cost),
        ],
        cost_cap=cost_cap,
        approximation=approximation,
    )


def direct_sru_moments(params: SingleSiteSingleLRUMultiSRUInput, stock: tuple[int, ...]) -> tuple[float, float]:
    """(4.1)-(4.2): the SRUs' Poisson backorders' means and variances, summed directly."""
    moments = [
        tail_moments(lambda k, m=sru.demand_rate * sru.repair_turnaround_time: poisson_pmf(m, k), s)
        for sru, s in zip(params.srus, stock, strict=True)
    ]
    return sum(ebo for _, ebo, _ in moments), sum(vbo for _, _, vbo in moments)


def direct_lru_pmf(params: SingleSiteSingleLRUMultiSRUInput, stock: tuple[int, ...]):
    """The LRU's pipeline pmf from (4.3)-(4.4): Poisson under METRIC or with
    no SRU stock (4.7), else negative binomial."""
    ebo, vbo = direct_sru_moments(params, stock)
    in_repair = sum(sru.demand_rate for sru in params.srus) * params.repair_turnaround_time_sru_in_stock
    mean, variance = in_repair + ebo, in_repair + vbo
    if params.approximation == "metric" or not any(stock):
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_lru_ebo(params: SingleSiteSingleLRUMultiSRUInput, lru_stock: int, stock: tuple[int, ...]) -> float:
    """EBO_0(s_0, s) from the pipeline's pmf summed directly."""
    return tail_moments(direct_lru_pmf(params, stock), lru_stock)[1]


def stock_of(row: pd.Series, params: SingleSiteSingleLRUMultiSRUInput) -> tuple[int, ...]:
    return tuple(int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus)


def all_points(params: SingleSiteSingleLRUMultiSRUInput) -> dict[tuple[int, ...], tuple[float, float]]:
    """Every stock of the LRU and the SRUs within the cost cap: (cost, EBO_0)."""
    costs = [sru.unit_price for sru in params.srus]
    points = {}
    for stock in itertools.product(*[range(math.floor(params.cost_cap / c) + 1) for c in costs]):
        sru_cost = sum(c * s for c, s in zip(costs, stock, strict=True))
        if sru_cost > params.cost_cap:
            continue
        for lru in range(math.floor((params.cost_cap - sru_cost) / params.unit_price) + 1):
            points[(lru, *stock)] = (sru_cost + params.unit_price * lru, direct_lru_ebo(params, lru, stock))
    return points


def on_southwest_boundary(points: list[tuple[float, float]], x: float, y: float) -> bool:
    """(x, y) lies on the southwestern boundary of the convex hull of
    `points`: no dearer than the cheapest lowest point, no other point at
    its cost lower, and on or below every segment between a point to its
    left and one to its right."""
    lowest = min(py for _, py in points)
    end = min(px for px, py in points if py == lowest)
    if x > end or any(px == x and py < y for px, py in points):
        return False
    return all(
        y <= ly + (ry - ly) * (x - lx) / (rx - lx) + 1e-12
        for lx, ly in points
        if lx < x
        for rx, ry in points
        if rx > x
    )
