"""Model 4's two-stage heuristic against one greedy pass over the spares of the LRU and the SRUs together, and both
against every stock within the cost cap, on random cases. The README's table of this comparison is `COUNTS`."""

import functools
import itertools
import math
import random
import statistics
from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import pytest
from direct_sums import lower_hull, poisson_pmf, tail_moments
from single_site_single_lru_multi_sru_cases import (
    all_points,
    direct_lru_ebo,
    small,
    stock_of,
)

from logistics_optim.models.single_site_single_lru_multi_sru import (
    SRU,
    SingleSiteSingleLRUMultiSRUInput,
    analytic_efficient_curve,
    lru_demand_rate,
    sru_solutions,
    sru_tables,
)
from logistics_optim.tails import pipeline_backorders

# the LRU's stock, then each SRU's
Stock = tuple[int, ...]
Point = tuple[float, float]

CASES = 300
SEED = 136
# of the expected backorders: a smaller difference is rounding, neither a gain nor a miss
TOLERANCE = 1e-9


def unit_prices(params: SingleSiteSingleLRUMultiSRUInput) -> list[float]:
    return [params.unit_price, *(sru.unit_price for sru in params.srus)]


def cost_of(params: SingleSiteSingleLRUMultiSRUInput, stock: Stock) -> float:
    return sum(price * s for price, s in zip(unit_prices(params), stock, strict=True))


def every_stock(params: SingleSiteSingleLRUMultiSRUInput) -> dict[Stock, float]:
    """EBO_0 of every stock within the cost cap, and of every stock one spare beyond one of those."""
    limit = params.cost_cap + max(unit_prices(params))
    srus_ebo, srus_vbo = (
        [table[column].tolist() for table in sru_tables(params).values()]
        for column in ("expected_backorders", "backorder_variance")
    )
    in_repair = lru_demand_rate(params) * params.repair_turnaround_time_sru_in_stock
    pipelines = {}
    for srus in itertools.product(*(range(len(levels)) for levels in srus_ebo)):
        left = limit - cost_of(params, (0, *srus))
        if left < 0:
            continue
        ebo, vbo = (sum(levels[s] for levels, s in zip(moment, srus, strict=True)) for moment in (srus_ebo, srus_vbo))
        poisson = params.approximation == "metric" or not any(srus)
        excess = 0.0 if poisson else (vbo - ebo) / (in_repair + ebo)
        pipelines[srus] = (in_repair + ebo, excess, math.floor(left / params.unit_price) + 1)
    curves = pipeline_backorders(*zip(*pipelines.values(), strict=True))
    return {
        (lru, *srus): value
        for srus, curve in zip(pipelines, curves, strict=True)
        for lru, value in enumerate(curve.ebo.tolist())
    }


def joint_pass(params: SingleSiteSingleLRUMultiSRUInput, ebo: dict[Stock, float], *, skip: bool) -> list[Stock]:
    """From no stock, buy the spare with the largest drop in EBO_0 per unit of cost, given the stocks so far. It ends
    when that spare would cross the cost cap, or with `skip` goes on with the best spare that the cap still pays for."""
    prices = unit_prices(params)
    stocks = [(0,) * len(prices)]
    while True:
        at = stocks[-1]
        offers = [(price, (*at[:i], at[i] + 1, *at[i + 1 :])) for i, price in enumerate(prices)]
        if skip:
            offers = [(price, stock) for price, stock in offers if cost_of(params, stock) <= params.cost_cap]
        if not offers:
            return stocks
        _, best = max(offers, key=lambda offer: (ebo[at] - ebo[offer[1]]) / offer[0])
        if cost_of(params, best) > params.cost_cap:
            return stocks
        stocks.append(best)


def boundary_at(points: list[Point], costs: list[float]) -> list[float]:
    """The southwestern boundary of the points at each cost; beyond its last vertex, that vertex's backorders."""
    return np.interp(costs, *zip(*lower_hull(points), strict=True)).tolist()


def missed(vertices: list[Point], points: list[Point]) -> list[Point]:
    """The vertices of every stock's boundary that the boundary of `points` passes above."""
    boundary = boundary_at(points, [cost for cost, _ in vertices])
    return [vertex for vertex, above in zip(vertices, boundary, strict=True) if above > vertex[1] * (1 + TOLERANCE)]


def random_case(rng: random.Random, approximation: str, *, equal_prices: bool) -> SingleSiteSingleLRUMultiSRUInput:
    """Prices and the cap are whole quarters, so that the costs are exact."""

    def quarters(low: int, high: int) -> float:
        return rng.randint(4 * low, 4 * high) / 4

    count = rng.choice([2, 3])
    prices = [quarters(1, 4)] * count
    while not equal_prices and len(set(prices)) == 1:
        prices = [quarters(1, 4) for _ in range(count)]
    return SingleSiteSingleLRUMultiSRUInput(
        unit_price=quarters(2, 6),
        repair_turnaround_time_sru_in_stock=rng.uniform(0, 2),
        srus=[
            SRU(
                sru_name=f"sru_{i}",
                demand_rate=rng.uniform(0.1, 1),
                repair_turnaround_time=rng.uniform(0.5, 4),
                unit_price=price,
            )
            for i, price in enumerate(prices)
        ],
        cost_cap=quarters(8, 24),
        approximation=approximation,
    )


@dataclass(frozen=True)
class PassResult:
    """One case's pass, against the model's table and the boundary of every stock. `sequence_replaced` is the model's
    second stage, every LRU stock within the cap, on the SRU stocks that the pass reaches, `sequence_extended` the same
    beside the model's own table."""

    outside_sequence: set[Stock]
    largest_drop: float
    undominated: bool
    missed_vertices_found: int
    misses_a_vertex: bool
    added_misses_a_vertex: bool
    sequence_replaced_misses_a_vertex: bool
    sequence_extended_misses_a_vertex: bool


@dataclass(frozen=True)
class CaseResult:
    vertices_missed: int
    stop: PassResult
    skip: PassResult


def compared(params: SingleSiteSingleLRUMultiSRUInput) -> CaseResult:
    ebo = every_stock(params)
    within = {stock: (cost, y) for stock, y in ebo.items() if (cost := cost_of(params, stock)) <= params.cost_cap}
    vertices = lower_hull(list(within.values()))
    table = analytic_efficient_curve(params)
    rows = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))
    sequence = {stock_of(row, params) for _, row in sru_solutions(params).iterrows()}
    missed_by_table = missed(vertices, rows)

    def result(stocks: list[Stock]) -> PassResult:
        points = [within[stock] for stock in stocks]
        reached = {stock[1:] for stock in stocks}
        replaced = [point for stock, point in within.items() if stock[1:] in reached]
        boundary = boundary_at(rows, [cost for cost, _ in points])
        return PassResult(
            outside_sequence=reached - sequence,
            largest_drop=max(1 - y / above for (_, y), above in zip(points, boundary, strict=True)),
            undominated=any(
                all(row_cost > cost or row_ebo > y * (1 + TOLERANCE) for row_cost, row_ebo in rows)
                for cost, y in points
            ),
            missed_vertices_found=len(missed_by_table) - len(missed(missed_by_table, points)),
            misses_a_vertex=bool(missed(vertices, points)),
            added_misses_a_vertex=bool(missed(vertices, rows + points)),
            sequence_replaced_misses_a_vertex=bool(missed(vertices, replaced)),
            sequence_extended_misses_a_vertex=bool(missed(vertices, rows + replaced)),
        )

    stop, skip = (result(joint_pass(params, ebo, skip=ending)) for ending in (False, True))
    return CaseResult(len(missed_by_table), stop=stop, skip=skip)


@functools.cache
def results(approximation: str, prices: str) -> list[CaseResult]:
    rng = random.Random(SEED)
    return [compared(random_case(rng, approximation, equal_prices=prices == "equal")) for _ in range(CASES)]


@dataclass(frozen=True)
class Counts:
    """Of `CASES` cases, but for the two drops, in percent, and the vertices."""

    table_misses: int
    outside_sequence: int
    below_boundary: int
    median_drop: float | None
    largest_drop: float | None
    undominated: int
    missed_vertices_found: int
    missed_vertices: int
    pass_misses: int
    added_misses: int
    sequence_replaced_misses: int
    sequence_extended_misses: int


def counted(approximation: str, prices: str, ending: str) -> Counts:
    cases = results(approximation, prices)
    passes = [getattr(case, ending) for case in cases]
    drops = [100 * p.largest_drop for p in passes if p.largest_drop > TOLERANCE]
    return Counts(
        table_misses=sum(case.vertices_missed > 0 for case in cases),
        outside_sequence=sum(bool(p.outside_sequence) for p in passes),
        below_boundary=len(drops),
        median_drop=round(statistics.median(drops), 1) if drops else None,
        largest_drop=round(max(drops), 1) if drops else None,
        undominated=sum(p.undominated for p in passes),
        missed_vertices_found=sum(p.missed_vertices_found for p in passes),
        missed_vertices=sum(case.vertices_missed for case in cases),
        pass_misses=sum(p.misses_a_vertex for p in passes),
        added_misses=sum(p.added_misses_a_vertex for p in passes),
        sequence_replaced_misses=sum(p.sequence_replaced_misses_a_vertex for p in passes),
        sequence_extended_misses=sum(p.sequence_extended_misses_a_vertex for p in passes),
    )


# in the order of `Counts`
COUNTS = {
    ("metric", "equal", "stop"): Counts(0, 0, 0, None, None, 0, 0, 0, 195, 0, 72, 0),
    ("metric", "equal", "skip"): Counts(0, 0, 0, None, None, 0, 0, 0, 174, 0, 29, 0),
    ("metric", "unequal", "stop"): Counts(84, 7, 6, 0.8, 39.6, 7, 6, 101, 228, 81, 131, 80),
    ("metric", "unequal", "skip"): Counts(84, 68, 49, 4.7, 42.4, 57, 40, 101, 200, 56, 77, 55),
    ("vari-metric", "equal", "stop"): Counts(30, 16, 15, 4.4, 16.7, 15, 17, 48, 186, 19, 69, 14),
    ("vari-metric", "equal", "skip"): Counts(30, 23, 22, 3.1, 16.7, 22, 23, 48, 168, 14, 24, 9),
    ("vari-metric", "unequal", "stop"): Counts(102, 26, 26, 4.1, 68.9, 26, 37, 137, 219, 85, 110, 79),
    ("vari-metric", "unequal", "skip"): Counts(102, 85, 68, 5.2, 68.9, 77, 70, 137, 191, 58, 58, 52),
}


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_every_stock_has_the_backorders_summed_directly(approximation):
    params = small(approximation, cost_cap=8.0)
    direct = all_points(params.model_copy(update={"cost_cap": params.cost_cap + 3.0}))

    ebo = every_stock(params)

    assert {stock for stock, (cost, _) in direct.items() if cost <= params.cost_cap} < ebo.keys() <= direct.keys()
    for stock, value in ebo.items():
        cost, expected = direct[stock]
        assert cost_of(params, stock) == cost
        # the direct sum takes the variance-to-mean ratio less 1 from the ratio: from 7 spares of a on it loses digits
        assert value == pytest.approx(expected, rel=1e-6 if stock[1] >= 7 else 1e-9, abs=1e-14), stock


@pytest.mark.parametrize(("skip", "after_the_stop"), [(False, []), (True, [(1, 3, 1)])], ids=["stop", "skip"])
@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_each_step_of_the_pass_has_the_largest_drop_per_unit_of_cost(approximation, skip, after_the_stop):
    """At (1, 2, 1), which costs 7 of the 8, the best spare is the LRU for 3: one ending stops there, the other
    spends the 1 that is left."""
    params = small(approximation, cost_cap=8.0)
    direct = all_points(params.model_copy(update={"cost_cap": params.cost_cap + 3.0}))

    stocks = joint_pass(params, every_stock(params), skip=skip)

    assert stocks[0] == (0, 0, 0) and stocks[stocks.index((1, 2, 1)) + 1 :] == after_the_stop
    for at, bought in itertools.pairwise([*stocks, None]):
        quotients = {}
        for price, spare in ((3.0, (1, 0, 0)), (1.0, (0, 1, 0)), (2.0, (0, 0, 1))):
            stock = tuple(s + more for s, more in zip(at, spare, strict=True))
            if not skip or direct[stock][0] <= params.cost_cap:
                quotients[stock] = (direct[at][1] - direct[stock][1]) / price
        best = max(quotients, key=quotients.__getitem__, default=None)
        if bought is None:
            assert best is None or (not skip and direct[best][0] > params.cost_cap)
        else:
            assert bought == best


def test_under_metric_with_equal_sru_prices_the_pass_keeps_to_the_sru_sequence():
    for case in results("metric", "equal"):
        assert not case.stop.outside_sequence and not case.skip.outside_sequence


def test_under_metric_with_unequal_sru_prices_the_pass_can_leave_the_sru_sequence():
    """The two SRUs differ in price alone. Of the SRUs' own backorders the dearer b's second spare saves more per unit
    of cost than a's third. With 4 LRUs in stock the LRU's backorders fall less than in proportion to the SRUs', so
    that b's larger saving counts for less, and the pass buys a. The cost cap pays for either."""
    params = SingleSiteSingleLRUMultiSRUInput(
        unit_price=3.0,
        repair_turnaround_time_sru_in_stock=0.5,
        srus=[
            SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
            SRU(sru_name="b", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=3.0),
        ],
        cost_cap=24.0,
        approximation="metric",
    )
    above_1, above_2 = (tail_moments(lambda k: poisson_pmf(1.0, k), s)[0] for s in (1, 2))
    at = direct_lru_ebo(params, 4, (2, 1))
    joint_a, joint_b = at - direct_lru_ebo(params, 4, (3, 1)), (at - direct_lru_ebo(params, 4, (2, 2))) / 3

    assert (above_2, above_1 / 3) == pytest.approx((0.0803, 0.0881), abs=5e-5)
    assert (joint_a, joint_b) == pytest.approx((0.00121, 0.00097), abs=5e-6)
    sequence = [stock_of(row, params) for _, row in sru_solutions(params).iterrows()]
    assert sequence[sequence.index((2, 1)) + 1] == (2, 2) and (3, 1) not in sequence
    for skip in (False, True):
        stocks = joint_pass(params, every_stock(params), skip=skip)
        assert stocks[stocks.index((4, 2, 1)) + 1] == (4, 3, 1)
    assert cost_of(params, (4, 2, 2)) < params.cost_cap


@pytest.mark.parametrize(("approximation", "prices", "ending"), COUNTS)
def test_the_pass_against_the_models_table_and_every_stock(approximation, prices, ending):
    assert counted(approximation, prices, ending) == COUNTS[approximation, prices, ending]


def test_the_readme_has_these_counts():
    readme = (files("logistics_optim.models.single_site_single_lru_multi_sru") / "README.md").read_text()

    for (approximation, prices, ending), counts in COUNTS.items():
        setting = [f"`{approximation}`, {prices}", ending]
        drops = "—" if counts.median_drop is None else f"{counts.median_drop}%, {counts.largest_drop}%"
        found = f"{counts.missed_vertices_found} of {counts.missed_vertices}"
        gains = [counts.outside_sequence, counts.below_boundary, drops, counts.undominated, found]
        misses = [
            counts.table_misses,
            counts.pass_misses,
            counts.added_misses,
            counts.sequence_replaced_misses,
            counts.sequence_extended_misses,
        ]
        for cells in (gains, misses):
            assert f"| {' | '.join(map(str, setting + cells))} |\n" in readme
    assert f"{CASES} random cases" in readme
