import itertools
import math
import random
import tracemalloc
from decimal import Decimal
from functools import partial

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.eligibility import read_frames
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    EXAMPLE,
    DepotMultiSiteSingleLRUMultiSRUInput,
    DepotMultiSiteSingleLRUMultiSRURawInput,
    ItemRawInput,
    Site,
    SiteRawInput,
    SRURawInput,
    analytic_efficient_curve,
    basket_for_availability_targets,
    compute,
    depot_curves,
    depot_lru_table,
    depot_solutions,
    efficient_curve,
    lru_cost,
    postcheck,
    precompute,
    resolve,
    restricted_curves,
    site_curve,
    site_tables,
    sru_solutions,
    systems_down,
    table_rows,
    workshop_input,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    bounds as model_5_bounds,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    depot as model_5_depot,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru.plots import (
    plot_efficient_curve,
    plot_stock_levels,
)
from logistics_optim.models.single_site_single_lru_multi_sru import SRU
from logistics_optim.models.single_site_single_lru_multi_sru import (
    sru_solutions as model_4_sru_solutions,
)
from logistics_optim.pipeline_start import after_start, pay_for_start
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError


def poisson_pmf(mean: float, k: int) -> float:
    if mean == 0:
        return float(k == 0)
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def poisson_ebo(mean: float, s: int) -> float:
    """E[(X - s)+] for a Poisson X, summed term by term up to far beyond its mean."""
    return sum((k - s) * poisson_pmf(mean, k) for k in range(s + 1, s + math.ceil(mean + 30 * math.sqrt(mean)) + 100))


def small(
    *,
    lru_cost: float = 1.0,
    site_costs: tuple[float, float] | None = None,
    b_cost: float = 2.0,
    cost_cap: float = 8.0,
    repair_time: float = 0.5,
    to_depot: float = 0.5,
    to_site: float = 0.5,
) -> DepotMultiSiteSingleLRUMultiSRUInput:
    """`lru_cost` at the depot, and at the sites unless `site_costs` gives theirs."""
    n_cost, s_cost = site_costs or (lru_cost, lru_cost)
    return DepotMultiSiteSingleLRUMultiSRUInput(
        depot_unit_price=lru_cost,
        repair_turnaround_time_sru_in_stock=repair_time,
        transit_time_site_to_depot=to_depot,
        transit_time_depot_to_site=to_site,
        sites=[
            Site(site_name="n", demand_rate=1.0, unit_price=n_cost),
            Site(site_name="s", demand_rate=0.5, unit_price=s_cost),
        ],
        srus=[
            SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=1.0),
            SRU(sru_name="b", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=b_cost),
        ],
        cost_cap=cost_cap,
    )


Stock = tuple[tuple[int, ...], int, tuple[int, ...]]


def stock_of(row: pd.Series, params: DepotMultiSiteSingleLRUMultiSRUInput) -> Stock:
    """(SRU stocks, depot stock, site stocks) of a result row."""
    return (
        tuple(int(row[f"stock_level_{sru.sru_name}"]) for sru in params.srus),
        int(row["stock_level_depot"]),
        tuple(int(row[f"stock_level_{site.site_name}"]) for site in params.sites),
    )


def direct_depot_ebo(params: DepotMultiSiteSingleLRUMultiSRUInput, srus: tuple[int, ...], depot: int) -> float:
    """EBO_00 from (5.1)-(5.2): Poisson SRU and depot pipelines, summed directly."""
    sru_ebo = sum(poisson_ebo(sru.demand_rate * sru.repair_turnaround_time, s) for sru, s in zip(params.srus, srus, strict=True))
    lam_00 = sum(site.demand_rate for site in params.sites)
    t_00 = params.transit_time_site_to_depot + params.repair_turnaround_time_sru_in_stock
    return poisson_ebo(lam_00 * t_00 + sru_ebo, depot)


def direct_ebo(params: DepotMultiSiteSingleLRUMultiSRUInput, stock: Stock) -> float:
    """F(s), the sites' EBO_0j added up, each a Poisson pipeline with mean (5.3)."""
    srus, depot, sites = stock
    depot_ebo = direct_depot_ebo(params, srus, depot)
    lam_00 = sum(site.demand_rate for site in params.sites)
    return sum(
        poisson_ebo(site.demand_rate * (params.transit_time_depot_to_site + depot_ebo / lam_00), s)
        for site, s in zip(params.sites, sites, strict=True)
    )


def cost_of(params: DepotMultiSiteSingleLRUMultiSRUInput, stock: Stock) -> float:
    srus, depot, sites = stock
    return (
        sum(sru.unit_price * s for sru, s in zip(params.srus, srus, strict=True))
        + params.depot_unit_price * depot
        + sum(site.unit_price * s for site, s in zip(params.sites, sites, strict=True))
    )


def all_points(params: DepotMultiSiteSingleLRUMultiSRUInput) -> dict[Stock, tuple[float, float]]:
    """Every stock of the SRUs, the depot and the sites within the cost cap: (cost, F)."""
    points = {}
    sru_ranges = [range(math.floor(params.cost_cap / sru.unit_price) + 1) for sru in params.srus]
    for srus in itertools.product(*sru_ranges):
        sru_cost = sum(sru.unit_price * s for sru, s in zip(params.srus, srus, strict=True))
        if sru_cost > params.cost_cap:
            continue
        left = params.cost_cap - sru_cost
        prices = [params.depot_unit_price, *(site.unit_price for site in params.sites)]
        for lru in itertools.product(*(range(math.floor(left / price) + 1) for price in prices)):
            stock = (srus, lru[0], lru[1:])
            if cost_of(params, stock) <= params.cost_cap:
                points[stock] = (cost_of(params, stock), direct_ebo(params, stock))
    return points


def on_southwest_boundary(points: list[tuple[float, float]], x: float, y: float) -> bool:
    """(x, y) lies on the southwestern boundary of the convex hull of
    `points`: no dearer than the cheapest lowest point, no other point at
    its cost lower, and on or below every segment between a point to its
    left and one to its right."""
    lowest = min(py for _, py in points)
    end = min(px for px, py in points if py == lowest)
    if x > end or any(px == x and py < y - 1e-12 for px, py in points):
        return False
    return all(
        y <= ly + (ry - ly) * (x - lx) / (rx - lx) + 1e-12
        for lx, ly in points
        if lx < x
        for rx, ry in points
        if rx > x
    )


def test_step_1_is_model_4s_sru_solutions_for_the_depots_workshop():
    params = small()

    pd.testing.assert_frame_equal(sru_solutions(params), model_4_sru_solutions(workshop_input(params)))
    assert workshop_input(params).repair_turnaround_time_sru_in_stock == 1.0


def test_step_2_is_the_depots_backorders_over_every_depot_stock_of_every_sru_solution():
    params = small()
    solutions = sru_solutions(params)
    curves = list(depot_curves(params))

    assert len(curves) == len(solutions)
    for (step, solution), curve in zip(solutions.iterrows(), curves, strict=True):
        srus = (int(solution["stock_level_a"]), int(solution["stock_level_b"]))
        sru_cost = solution["cumulative_cost"]
        # every depot stock the cap leaves after the SRUs, and no more
        assert curve["stock_level_depot"].tolist() == list(range(math.floor(params.cost_cap - sru_cost) + 1))
        assert (curve["sru_step"] == step).all()
        for _, row in curve.iterrows():
            depot_ebo = direct_depot_ebo(params, srus, int(row["stock_level_depot"]))
            assert row["depot_expected_backorders"] == pytest.approx(depot_ebo, rel=1e-12, abs=1e-14)
            # (5.5): the sites hold nothing, so their backorders are their whole pipelines
            assert row["expected_backorders"] == pytest.approx(1.5 * 0.5 + depot_ebo, rel=1e-12)
            assert row["cumulative_cost"] == sru_cost + row["stock_level_depot"]


def test_step_2s_efficient_solutions_are_the_boundary_of_its_curves():
    table = depot_solutions(small())
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))

    assert table["efficient"].tolist() == [on_southwest_boundary(points, x, y) for x, y in points]


def test_step_3_is_the_best_split_of_every_number_of_site_spares():
    params = small()
    step_2 = depot_solutions(params)

    for _, solution in step_2[step_2["efficient"]].iterrows():
        curve = site_curve(params, solution)
        srus, depot, _ = stock_of(curve.iloc[0], params)
        spares = math.floor(params.cost_cap - cost_of(params, (srus, depot, (0, 0))))
        assert len(curve) == spares + 1
        for k, row in curve.iterrows():
            assert sum(stock_of(row, params)[2]) == k
            best = min(direct_ebo(params, (srus, depot, (n, k - n))) for n in range(k + 1))
            assert row["expected_backorders"] == pytest.approx(best, rel=1e-10, abs=1e-14)
            assert row["cumulative_cost"] == pytest.approx(cost_of(params, stock_of(row, params)))


def test_every_row_is_the_least_backorders_over_step_2s_efficient_depot_stocks():
    """Each row, at its SRU solution and total LRU stock, has the least of
    Step 3's backorders over the depot stocks Step 2 found efficient for
    that SRU solution."""
    params = small()
    step_2 = depot_solutions(params)
    efficient = step_2[step_2["efficient"]]
    table = analytic_efficient_curve(params)

    for _, row in table.iterrows():
        srus, depot, sites = stock_of(row, params)
        total = depot + sum(sites)
        depots = efficient.loc[efficient["sru_step"] == row["sru_step"], "stock_level_depot"]
        assert depot in depots.tolist()
        best = min(
            direct_ebo(params, (srus, d, (n, total - d - n))) for d in depots if d <= total for n in range(total - d + 1)
        )
        assert row["expected_backorders"] == pytest.approx(best, rel=1e-10, abs=1e-14)
        assert row["expected_backorders"] == pytest.approx(direct_ebo(params, (srus, depot, sites)), rel=1e-10)
    keys = list(zip(table["sru_step"], table.filter(regex="stock_level_(depot|n|s)$").sum(axis=1), strict=True))
    assert len(keys) == len(set(keys))


def test_efficient_flag_is_the_boundary_of_the_computed_points():
    table = analytic_efficient_curve(small(lru_cost=2.0, cost_cap=6.0))
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))

    assert table["efficient"].tolist() == [on_southwest_boundary(points, x, y) for x, y in points]
    assert table["efficient"].iloc[0]
    assert (table["cumulative_cost"].diff().dropna() >= 0).all()


def test_points_repeated_on_two_curves_do_not_keep_later_points_efficient():
    """With no repair or transit time to the depot and an SRU costing what
    the LRU costs, a spare of either at the depot lowers the backorders
    alike, so many points occur on two of Step 2's curves; a point is
    efficient exactly when it lies on the boundary of all the points."""
    params = DepotMultiSiteSingleLRUMultiSRUInput(
        depot_unit_price=1.0,
        repair_turnaround_time_sru_in_stock=0.0,
        transit_time_site_to_depot=0.0,
        transit_time_depot_to_site=0.4,
        sites=[
            Site(site_name="b0", demand_rate=1.0, unit_price=1.0),
            *(Site(site_name=f"b{i}", demand_rate=0.3, unit_price=1.0) for i in (1, 2, 3)),
        ],
        srus=[SRU(sru_name="s0", demand_rate=0.7, repair_turnaround_time=0.5, unit_price=1.0)],
        cost_cap=10.0,
    )
    for table in [depot_solutions(params), analytic_efficient_curve(params)]:
        points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))
        reference = pd.Series([on_southwest_boundary(points, x, y) for x, y in points], index=table.index)
        # Step 2's curves flatten onto the sites' transit backorders, 0.76, within rounding;
        # above that the reference's absolute tolerance of 1e-12 cannot blur two points at one cost
        resolved = table["expected_backorders"] > 0.76 + 1e-9
        assert table.loc[resolved, "efficient"].tolist() == reference[resolved].tolist()
        assert not (table["efficient"] & ~reference).any()
    assert depot_solutions(params).duplicated(["cumulative_cost", "expected_backorders"]).any()


def efficient_stocks(params: DepotMultiSiteSingleLRUMultiSRUInput) -> tuple[set[Stock], set[Stock], dict]:
    """The stocks the heuristic computes, those it marks efficient, and
    every stock within the cap with its (cost, F)."""
    table = analytic_efficient_curve(params)
    computed = {stock_of(row, params) for _, row in table.iterrows()}
    found = {stock_of(row, params) for _, row in table[table["efficient"]].iterrows()}
    return computed, found, all_points(params)


def test_on_this_input_the_efficient_points_are_the_brute_force_boundary():
    """The source promises no more than a very good approximation in most
    cases; on this input, with unequal SRU prices, its heuristic finds every
    efficient solution of the brute-force boundary, and marks no other."""
    params = small()
    _, found, brute = efficient_stocks(params)
    every = list(brute.values())

    assert found == {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)}


def test_step_3_buys_where_the_backorders_drop_most_per_price_until_the_cap():
    """With a price per site, Step 3 is still Model 2's marginal allocation:
    each step buys a spare at the site whose expected backorders drop most
    per unit of its price, and the curve ends before the first step whose
    cost is over the cap."""
    params = small(site_costs=(2.0, 1.0), cost_cap=10.0)
    step_2 = depot_solutions(params)

    for _, solution in step_2[step_2["efficient"]].iterrows():
        curve = site_curve(params, solution)
        srus, depot, _ = stock_of(curve.iloc[0], params)
        depot_ebo = direct_depot_ebo(params, srus, depot)
        means = {site.site_name: site.demand_rate * (0.5 + depot_ebo / 1.5) for site in params.sites}
        prices = {site.site_name: site.unit_price for site in params.sites}
        stock = {"n": 0, "s": 0}
        for _, row in curve.iterrows():
            assert stock_of(row, params) == (srus, depot, (stock["n"], stock["s"]))
            assert row["expected_backorders"] == pytest.approx(direct_ebo(params, stock_of(row, params)), rel=1e-10)
            assert row["cumulative_cost"] == pytest.approx(cost_of(params, stock_of(row, params)))
            drop = {
                name: (poisson_ebo(means[name], level) - poisson_ebo(means[name], level + 1)) / prices[name]
                for name, level in stock.items()
            }
            stock[max(drop, key=drop.get)] += 1
        assert cost_of(params, (srus, depot, (stock["n"], stock["s"]))) > params.cost_cap


def test_step_2_can_rule_out_the_depot_stock_of_an_efficient_solution():
    """With no SRU stock, Step 2 finds only none and three spare LRUs at the
    depot efficient, with none at the sites, so Step 3 never puts a spare
    at a site on top of two at the depot; the stock (no SRU, 2 at the
    depot, 1 at site n), a vertex of the brute-force boundary, is never
    computed, and the curve marks efficient the point of the same cost
    with all three at the depot, which lies above that boundary."""
    params = small(lru_cost=2.0, cost_cap=6.0)
    computed, found, brute = efficient_stocks(params)
    every = list(brute.values())

    missed = {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)} - computed
    assert missed == {((0, 0), 2, (1, 0))}
    step_2 = depot_solutions(params)
    no_srus = step_2[step_2["sru_step"] == 0]
    assert no_srus.loc[no_srus["efficient"], "stock_level_depot"].tolist() == [0, 3]
    assert [stock for stock in found if not on_southwest_boundary(every, *brute[stock])] == [((0, 0), 3, (0, 0))]


def test_step_1_can_rule_out_the_sru_stock_of_an_efficient_solution():
    """As in Model 4: with b at 2 and a at 1, Model 2's marginal allocation
    buys b before a second a, so the SRU stock (2 a, 0 b) is not one of
    Step 1's solutions, and the efficient stock (2 a, 2 at the depot, 1 at
    site n) is never computed."""
    params = small(lru_cost=2.0, cost_cap=8.0)
    computed, _, brute = efficient_stocks(params)
    every = list(brute.values())

    missed = {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)} - computed
    assert missed == {((2, 0), 2, (1, 0))}
    assert (2, 0) not in set(map(tuple, sru_solutions(params)[["stock_level_a", "stock_level_b"]].to_numpy().tolist()))


def test_step_3_can_miss_what_the_rest_of_the_cap_buys_at_a_cheaper_site():
    """With unequal site prices, Step 3 has Step 1's kind of miss: Model 2's
    marginal allocation ends at the first step over the cap. From Step 2's
    efficient solution of one a, one b and no spare at the depot, it buys a
    spare at s (price 1), then one at n (price 2), and would then buy a
    second at n, at a total cost of 7, over the cap of 6; a second at s,
    which the cap still pays for, is never tried. The stock (one a, one b,
    one at n and two at s), a vertex of the brute-force boundary, is never
    computed, and the curve marks efficient the point of the same cost with
    two at n and one at s, which lies above that boundary."""
    params = small(lru_cost=2.0, site_costs=(2.0, 1.0), cost_cap=6.0, b_cost=1.0)
    computed, found, brute = efficient_stocks(params)
    every = list(brute.values())

    reached = {brute[stock] for stock in computed}
    boundary = {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)}
    # a and b have the same price and pipeline, so a stock with b for a reaches the same point
    assert {stock for stock in boundary - computed if brute[stock] not in reached} == {((1, 1), 0, (1, 2))}
    step_2 = depot_solutions(params)
    solution = step_2[step_2["efficient"] & (step_2["sru_step"] == 2) & (step_2["stock_level_depot"] == 0)].iloc[0]
    curve = site_curve(params, solution)
    assert curve[["stock_level_n", "stock_level_s"]].to_numpy().tolist() == [[0, 0], [0, 1], [1, 1]]
    assert [stock for stock in found if not on_southwest_boundary(every, *brute[stock])] == [((1, 0), 0, (2, 1))]


def test_example_needs_stock_at_the_depot_every_site_and_of_every_sru_for_the_lowest_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    lowest = basket_for_availability_targets(table, [0.80]).iloc[0]

    assert table.loc[0, "expected_backorders"] / EXAMPLE.number_of_systems > 0.2
    for column in ["stock_level_depot", "stock_level_north", "stock_level_south", "stock_level_east"]:
        assert lowest[column] > 0, column
    for sru in params.srus:
        assert lowest[f"stock_level_{sru.sru_name}"] > 0, sru.sru_name


def test_availability_baskets_are_the_cheapest_solution_meeting_each_target():
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 10})
    table = analytic_efficient_curve(params)

    baskets = basket_for_availability_targets(table, [0.8, 0.9, 0.95])

    for target, basket in baskets.iterrows():
        meeting = table[table["availability"] >= target]
        assert basket["cumulative_cost"] == meeting["cumulative_cost"].min()
        assert basket["solution"] == meeting.index[0]
        assert basket["achieved_availability"] == table.loc[basket["solution"], "availability"]


def direct_systems_down(params: DepotMultiSiteSingleLRUMultiSRUInput, stock: Stock, fleet: int, terms: int = 60) -> float:
    """E[min(B, N)], B the sites' backorders added up, each site's Poisson
    pipeline with mean (5.3) and the sites independent, by direct summation
    over every combination of the sites' pipelines up to `terms`."""
    srus, depot, sites = stock
    depot_ebo = direct_depot_ebo(params, srus, depot)
    lam_00 = sum(site.demand_rate for site in params.sites)
    means = [site.demand_rate * (params.transit_time_depot_to_site + depot_ebo / lam_00) for site in params.sites]
    total = 0.0
    for xs in itertools.product(range(terms), repeat=len(means)):
        backorders = sum(max(x - s, 0) for x, s in zip(xs, sites, strict=True))
        total += min(backorders, fleet) * math.prod(poisson_pmf(m, x) for m, x in zip(means, xs, strict=True))
    return total


def test_availability_is_the_whole_fleets_expected_share_of_systems_up():
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 2})

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        down = direct_systems_down(params, stock_of(row, params), 2)
        assert row["availability"] == pytest.approx(1 - down / 2, rel=1e-9, abs=1e-12), solution
    assert table["availability"].between(0, 1).all()
    assert (table["availability"] > 1 - table["expected_backorders"] / 2 + 0.05).any()
    assert "availability" not in analytic_efficient_curve(small(cost_cap=12.0)).columns


@pytest.mark.parametrize("fleet", [1, 4, 30])
def test_availability_with_one_site_is_its_expected_share_of_systems_up(fleet):
    model = small(cost_cap=12.0)
    params = model.model_copy(update={"sites": model.sites[:1], "number_of_systems": fleet})

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        down = direct_systems_down(params, stock_of(row, params), fleet)
        assert row["availability"] == pytest.approx(1 - down / fleet, rel=1e-9, abs=1e-12), solution


def test_systems_down_with_one_site_holds_no_table_as_long_as_the_fleet():
    model = small(cost_cap=3.0)
    params = model.model_copy(update={"sites": model.sites[:1], "number_of_systems": 200_000})
    table = analytic_efficient_curve(params.model_copy(update={"number_of_systems": None}))

    tracemalloc.start()
    try:
        down = systems_down(params, table)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # a site table 200,000 rows longer takes tens of megabytes
    assert peak < 5_000_000
    # EBO(s) - EBO(s + N) keeps the continued recursion's rounding residue, which adds up over the N levels
    assert [float(value) for value in down] == pytest.approx(table["expected_backorders"].tolist(), abs=200_000 * 1e-15)


def test_availability_at_raised_precision_agrees_with_doubles():
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 2})

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert raised["availability"].dtype == float
    assert raised["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)
    assert all(isinstance(value, Decimal) for value in systems_down(params, raised, raised_precision=True))


def test_raised_precision_agrees_with_doubles():
    params = small(cost_cap=12.0)

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    pd.testing.assert_frame_equal(doubles.drop(columns="expected_backorders"), raised.drop(columns="expected_backorders"))
    assert raised["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), rel=1e-12)


def test_precompute_records_every_path_double_precision_and_metric():
    given = raw(depot_unit_price=90.0, cost_cap=500.0)
    given.sites[0].unit_price = 120.0
    checks = precompute(given, resolve(given))

    assert [(check.item, check.level) for check in checks] == [
        ("north", "info"),
        ("south", "info"),
        ("blade", "info"),
        ("pump", "info"),
        ("south", "info"),
        ("all", "info"),
        ("all", "info"),
    ]
    assert checks[2].decision == "It is taken from the share path: 0.375 per day."
    assert (checks[4].finding, checks[4].decision) == (
        "No unit_price was given for this site.",
        "The item's unit_price, 100, is used.",
    )
    assert checks[5].finding.startswith("The largest mean number of units in a pipeline is ")
    assert checks[6].finding == "The approximation is metric, the only one the source gives for this model."
    assert precompute(None, small(), raised_precision=True)[0].finding == "Raised precision was requested."


def test_precompute_records_the_prices_and_the_cost_cap_taken_by_default():
    given = raw()
    params = resolve(given)

    defaults = [check for check in precompute(given, params) if check.finding.startswith("No ")]

    assert [(check.item, check.finding) for check in defaults] == [
        ("depot", "No depot_unit_price was given."),
        ("north", "No unit_price was given for this site."),
        ("south", "No unit_price was given for this site."),
        ("all", "No cost_cap was given."),
    ]
    assert defaults[0].decision == "The item's unit_price, 100, is used."
    assert defaults[3].decision.startswith(f"cost_cap is {params.cost_cap:,.15g}: Model 1's default horizon")
    assert {check.level for check in defaults} == {"info"}


def test_precompute_warns_when_the_srus_do_not_add_up_to_the_sites():
    given = raw(srus=[SRURawInput(sru_name="blade", unit_price=10.0, repair_turnaround_time=10.0, demand_rate=1.0)])

    checks = precompute(given, resolve(given))

    warning = next(check for check in checks if check.level == "warning")
    assert warning.item == "engine"
    assert warning.finding.startswith(
        "The SRUs' demand rates add up to 1 per day, more than 1% away from the sites' added up, 1.5;"
    )


def test_a_large_pipeline_is_computed_in_doubles():
    params = small(cost_cap=4.0).model_copy(
        update={
            "sites": [
                Site(site_name="n", demand_rate=400.0, unit_price=1.0),
                Site(site_name="s", demand_rate=200.0, unit_price=1.0),
            ],
            "srus": [
                SRU(sru_name="a", demand_rate=300.0, repair_turnaround_time=0.004, unit_price=1.0),
                SRU(sru_name="b", demand_rate=300.0, repair_turnaround_time=0.002, unit_price=2.0),
            ],
        }
    )

    checks = precompute(None, params)
    table = analytic_efficient_curve(params)

    assert all(check.level == "info" for check in checks)
    assert checks[0].finding.startswith("The largest mean number of units in a pipeline is 601.8, depot's.")
    for solution, row in table.iterrows():
        assert row["expected_backorders"] == pytest.approx(direct_ebo(params, stock_of(row, params)), rel=1e-9), solution
    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_step_1_runs_in_the_arithmetic_the_precompute_records(monkeypatch):
    # the SRUs' rates add up to 20 a day, far above the site's 0.1: the workshop's own pipeline mean is 2,000
    params = small(cost_cap=4.0).model_copy(
        update={
            "sites": [Site(site_name="n", demand_rate=0.1, unit_price=1.0)],
            "srus": [
                SRU(sru_name=name, demand_rate=10.0, repair_turnaround_time=0.01, unit_price=1.0) for name in ("a", "b")
            ],
            "repair_turnaround_time_sru_in_stock": 100.0,
        }
    )
    arithmetic = []
    original = compute.sru_tables
    monkeypatch.setattr(
        model_5_depot,
        "sru_tables",
        lambda *args, **keywords: (tables := original(*args, **keywords), arithmetic.append(type(tables["a"]["p"].iloc[0])))[0],
    )

    analytic_efficient_curve(params)
    analytic_efficient_curve(params, raised_precision=True)

    assert not issubclass(arithmetic[0], Decimal) and arithmetic[1] is Decimal


@pytest.mark.parametrize(
    "function",
    [analytic_efficient_curve, sru_solutions, lambda *a, **k: list(depot_curves(*a, **k)), partial(precompute, None)],
)
@pytest.mark.parametrize(("where", "name"), [("srus", "depot"), ("sites", "n")])
def test_a_pipeline_beyond_the_decimals_is_refused_by_name_only_at_raised_precision(monkeypatch, function, where, name):
    if where == "srus":
        update = {"srus": [SRU(sru_name="a", demand_rate=1e50, repair_turnaround_time=4.0, unit_price=1.0)]}
    else:
        update = {"transit_time_depot_to_site": 1e50}
    params = small(cost_cap=2.0).model_copy(update=update)
    function(params)

    def computed(*args, **kwargs):
        raise AssertionError("a table was computed")

    monkeypatch.setattr(model_5_depot, "backorder_columns", computed)
    monkeypatch.setattr(model_5_depot, "sru_tables", computed)
    with pytest.raises(ValueError, match=f"{name}: the mean number of units in its pipeline, .* compute it without raised"):
        function(params, raised_precision=True)


def test_a_site_whose_mean_is_beyond_a_double_is_refused_by_name_where_only_its_table_shows_it():
    params = small()
    solution = depot_solutions(params).iloc[0]
    params = params.model_copy(
        update={"sites": [params.sites[0], params.sites[1].model_copy(update={"demand_rate": 5.0})], "transit_time_depot_to_site": 1e308}
    )

    with pytest.raises(ValueError, match="^s: demand_rate \\* repair_turnaround_time = inf is not a finite number"):
        site_curve(params, solution)


def test_postcheck_flags_a_negative_value_and_suggests_raised_precision():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[table.index[-1], "depot_expected_backorders"] = -1e-15

    (check,) = postcheck(params, table)

    assert check.level == "warning" and check.suggests_raised_precision
    assert check.finding.startswith(
        f"depot_expected_backorders is outside its valid range (at least 0) in 1 of {len(table)}"
    )
    (raised,) = postcheck(params, table, raised_precision=True)
    assert raised.level == "warning" and not raised.suggests_raised_precision


def test_postcheck_flags_backorders_going_up_with_the_site_stock_on_one_curve():
    params = small(site_costs=(1.0, 0.5))
    table = analytic_efficient_curve(params)
    curve = table[(table["sru_step"] == 0) & (table["stock_level_depot"] == 0)]
    assert len(curve) >= 3
    table.loc[curve.index[2], "expected_backorders"] = table.loc[curve.index[1], "expected_backorders"] + 1e-15
    first = table.loc[curve.index[2]]

    (check,) = postcheck(params, table)

    assert check.finding == (
        f"expected_backorders goes up with the site stock on one of Step 3's curves in 1 of {len(table)} rows, the "
        f"first at SRU solution 0, depot stock 0 and site stock {int(first['stock_level_n'] + first['stock_level_s'])}."
    )
    # at another depot stock or SRU solution, fewer backorders at more LRU stock is not a rise
    assert [check.level for check in postcheck(params, analytic_efficient_curve(params))] == ["info"]


def test_postcheck_with_one_price_flags_a_rise_with_the_total_lru_stock_across_curves():
    params = small()
    table = analytic_efficient_curve(params)
    curve = table[table["sru_step"] == 0]
    zero = curve.index[(curve["stock_level_depot"] == 0) & (curve["stock_level_n"] + curve["stock_level_s"] == 0)][0]
    one = curve.index[(curve["stock_level_depot"] == 1) & (curve["stock_level_n"] + curve["stock_level_s"] == 0)][0]
    table.loc[one, "expected_backorders"] = table.loc[zero, "expected_backorders"] + 0.5

    (check,) = postcheck(params, table)

    assert check.finding == (
        f"expected_backorders goes up with the LRU stock in 1 of {len(table)} rows, the first at SRU solution 0 "
        "and LRU stock 1."
    )


def test_an_lru_pipeline_at_the_depot_with_no_mean_is_empty_and_flagged():
    params = small(repair_time=0.0, to_depot=0.0)

    table, distribution = depot_lru_table(params, 0.0, 3)

    assert distribution == "empty"
    assert table["p"].tolist() == [1.0, 0.0, 0.0, 0.0] and (table["expected_backorders"] == 0).all()
    curve = analytic_efficient_curve(params)
    curve.loc[5, "depot_distribution"] = "empty"
    (_, check) = postcheck(params, curve)
    assert check.level == "info" and "below the smallest positive double" in check.decision
    assert check.finding.startswith(f"The LRU's pipeline at the depot has no positive mean in 1 of {len(curve)} rows")


@pytest.mark.parametrize("raised_precision", [False, True])
def test_site_pipelines_with_no_mean_are_empty_and_flagged(raised_precision):
    params = small(to_site=0.0)

    tables = site_tables(params, 0.0, {"n": 2, "s": 2}, raised_precision=raised_precision)

    for table in tables.values():
        assert [float(p) for p in table["p"]] == [1.0, 0.0, 0.0] and (table["expected_backorders"] == 0).all()
    curve = analytic_efficient_curve(params)
    curve.loc[3, "site_distribution"] = "empty"
    (_, check) = postcheck(params, curve)
    assert check.level == "info" and "below the smallest positive double" in check.decision
    assert check.finding.startswith(f"The sites' pipelines have no positive mean in 1 of {len(curve)} rows")


@pytest.mark.parametrize("cost_cap", [2.0, 8.0, 40.0])
@pytest.mark.parametrize("to_site", [0.0, 0.5])
def test_the_least_means_work_counts_with_hold_at_every_solution(cost_cap, to_site):
    params = small(cost_cap=cost_cap, to_site=to_site, repair_time=8.0)
    least = compute._least_means(params)
    step_2 = depot_solutions(params)

    depot_means = 1.5 * (0.5 + 8.0) + step_2["sru_expected_backorders"]
    site_means = {name: rate * (to_site + step_2["depot_expected_backorders"] / 1.5) for name, rate in (("n", 1.0), ("s", 0.5))}

    assert (depot_means >= least["depot"] * (1 - 1e-12)).all()
    for name, means in site_means.items():
        assert (means >= least[name] * (1 - 1e-12)).all()
    if cost_cap == 2.0:
        # with two spares the sites still wait for nearly all the depot repairs
        assert least["n"] > 0.5 * site_means["n"].max()


def test_rates_whose_sum_is_beyond_a_double_are_refused_by_name():
    params = small(cost_cap=4.0).model_copy(
        update={"sites": [Site(site_name=name, demand_rate=1.7e308, unit_price=1.0) for name in ("n", "s")]}
    )

    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, inf"):
        precompute(None, params)


def test_with_no_transit_or_repair_time_the_pipelines_hold_only_backorders():
    params = small(repair_time=0.0, to_depot=0.0, to_site=0.0)

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        assert row["expected_backorders"] == pytest.approx(direct_ebo(params, stock_of(row, params)), rel=1e-9), solution
    assert table.loc[0, "expected_backorders"] == pytest.approx(0.5 * 2.0 + 1.0 * 1.0)
    assert [check.level for check in postcheck(params, table)] == ["info"]


@pytest.mark.parametrize("site_costs", [None, (2.0, 1.0), (0.5, 3.0)])
@pytest.mark.parametrize("cost_cap", [1.0, 5.0, 12.0, 30.0])
@pytest.mark.parametrize("step_2_computed", [True, False])
def test_table_rows_bounds_the_table(monkeypatch, cost_cap, site_costs, step_2_computed):
    params = small(cost_cap=cost_cap, site_costs=site_costs)
    if not step_2_computed:
        monkeypatch.setattr(model_5_bounds, "STEP_2_ROWS_COMPUTED", 0)

    assert len(analytic_efficient_curve(params)) <= table_rows(params)


@pytest.mark.parametrize("raised_precision", [False, True])
def test_table_rows_bounds_the_table_at_the_precision_it_is_computed_in(raised_precision):
    """On this input, which of Step 2's points are efficient differed
    between doubles and decimals while Model 1's tables were the recursions
    in doubles too; from their definitions the two agree."""
    params = DepotMultiSiteSingleLRUMultiSRUInput(
        depot_unit_price=1.0,
        repair_turnaround_time_sru_in_stock=0.3,
        transit_time_site_to_depot=0.2,
        transit_time_depot_to_site=0.1,
        sites=[Site(site_name="b0", demand_rate=0.6, unit_price=0.7)],
        srus=[
            SRU(sru_name="s0", demand_rate=1.0, repair_turnaround_time=0.7, unit_price=1.0),
            SRU(sru_name="s1", demand_rate=0.9, repair_turnaround_time=1.0, unit_price=1.0),
        ],
        cost_cap=18.0,
    )

    rows = len(analytic_efficient_curve(params, raised_precision=raised_precision))

    assert rows <= table_rows(params, raised_precision=raised_precision)
    assert rows == len(analytic_efficient_curve(params, raised_precision=not raised_precision))


def test_table_rows_with_unequal_prices_is_the_curves_of_step_2s_efficient_solutions():
    params = small(cost_cap=12.0, site_costs=(2.0, 1.0))
    step_2 = depot_solutions(params)

    efficient = step_2[step_2["efficient"]]

    # each curve as long as the rest of the cap buys at the cheapest site, s at 1
    assert table_rows(params) == sum(math.floor(12.0 - cost) + 1 for cost in efficient["cumulative_cost"])
    assert table_rows(params) >= sum(len(site_curve(params, row)) for _, row in efficient.iterrows())


def test_the_cost_of_as_many_spares_at_every_price_is_exactly_the_same():
    params = small(lru_cost=0.1, site_costs=(0.1, 0.3))
    stock = pd.DataFrame({"stock_level_n": [0, 3, 1], "stock_level_s": [0, 0, 1]})

    cost = lru_cost(params, 3, stock[:1]).tolist() + lru_cost(params, 0, stock[1:]).tolist()

    assert cost[0] == cost[1] and cost[2] == pytest.approx(0.4)


def test_table_rows_of_a_huge_cost_cap_is_computed_at_once():
    assert table_rows(small(cost_cap=1e200)) > 1e300


def test_restricted_curves_hold_only_sru_solutions_step_2_found_efficient():
    params = small()
    step_2 = depot_solutions(params)

    steps = [int(curve["sru_step"].iloc[0]) for curve in restricted_curves(params)]

    assert steps == sorted(set(step_2.loc[step_2["efficient"], "sru_step"]))


def raw(srus: list[SRURawInput] | None = None, **settings) -> DepotMultiSiteSingleLRUMultiSRURawInput:
    return DepotMultiSiteSingleLRUMultiSRURawInput(
        items=[ItemRawInput(item_name="engine", unit_price=100.0, repair_turnaround_time_sru_in_stock=24.0, repair_turnaround_time_sru_in_stock_unit="hour")],
        sites=[
            SiteRawInput(site_name="north", demand_rate=7.0, demand_rate_time_unit="week", number_of_systems=8),
            SiteRawInput(site_name="south", number_of_systems=4, operating_hours_per_system=6.0, mtbr_hours=48.0),
        ],
        srus=srus
        or [
            SRURawInput(sru_name="blade", unit_price=10.0, repair_turnaround_time=10.0, share_of_lru_removals=0.25),
            SRURawInput(
                sru_name="pump", unit_price=20.0, repair_turnaround_time=1.0, repair_turnaround_time_unit="week", demand_rate=7.875,
                demand_rate_time_unit="week",
            ),
        ],
        transit_time_site_to_depot=12.0,
        transit_time_site_to_depot_unit="hour",
        transit_time_depot_to_site=2.0,
        **settings,
    )


def test_resolve_converts_every_time_to_days_and_derives_the_defaults():
    params = resolve(raw())

    assert [site.demand_rate for site in params.sites] == pytest.approx([1.0, 0.5])
    # a share is of the sites' rates added up
    assert [sru.demand_rate for sru in params.srus] == pytest.approx([0.375, 1.125])
    assert [sru.repair_turnaround_time for sru in params.srus] == pytest.approx([10.0, 7.0])
    assert (params.repair_turnaround_time_sru_in_stock, params.transit_time_site_to_depot) == pytest.approx((1.0, 0.5))
    assert params.transit_time_depot_to_site == 2.0
    # every LRU in transit or repair, 1.5 a day for 3.5 days, and the SRUs' 3.75 + 7.875
    pipeline = 1.5 * 3.5 + 3.75 + 7.875
    assert params.cost_cap == pytest.approx(100.0 * math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10))
    assert params.number_of_systems == 12
    assert resolve(raw(number_of_systems=20, cost_cap=500.0)).number_of_systems == 20


@pytest.mark.parametrize(
    ("sites", "srus", "kind"),
    [
        (["north", "north"], ["blade"], "repeated_site_name"),
        (["depot"], ["blade"], "reserved_site_name"),
        (["north"], ["blade", "blade"], "repeated_sru_name"),
        (["north"], ["depot"], "reserved_sru_name"),
        (["north"], ["north"], "sru_named_as_site"),
    ],
)
def test_names_must_differ_and_not_be_the_depots(sites, srus, kind):
    with pytest.raises(ValidationError) as caught:
        DepotMultiSiteSingleLRUMultiSRURawInput(
            items=[ItemRawInput(unit_price=1.0, repair_turnaround_time_sru_in_stock=1.0)],
            sites=[SiteRawInput(site_name=name, demand_rate=1.0) for name in sites],
            srus=[SRURawInput(sru_name=name, unit_price=1.0, repair_turnaround_time=1.0, demand_rate=1.0) for name in srus],
            transit_time_site_to_depot=1.0,
            transit_time_depot_to_site=1.0,
        )

    assert [error["type"] for error in caught.value.errors()] == [kind]


@pytest.mark.parametrize(
    "update",
    [
        {"srus": [SRU(sru_name="n", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0)]},
        {"srus": [SRU(sru_name="depot", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0)]},
        {"sites": [Site(site_name="depot", demand_rate=1.0, unit_price=1.0)]},
        {"cost_cap": 1e308, "depot_unit_price": 1e-10},
        {"cost_cap": 1e308, "sites": [Site(site_name="n", demand_rate=1.0, unit_price=1e-10)]},
    ],
)
def test_the_final_input_refuses_what_would_break_the_result(update):
    with pytest.raises(ValidationError):
        DepotMultiSiteSingleLRUMultiSRUInput.model_validate(small().model_dump() | update)


def test_a_price_left_blank_at_the_depot_or_at_a_site_is_the_items():
    given = raw(depot_unit_price=90.0)
    given = given.model_copy(update={"sites": [given.sites[0], given.sites[1].model_copy(update={"unit_price": 120.0})]})

    params = resolve(given)

    assert params.depot_unit_price == 90.0
    assert [site.unit_price for site in params.sites] == [100.0, 120.0]
    # the default cap buys the default horizon at the dearest place
    pipeline = 1.5 * 3.5 + 3.75 + 7.875
    assert params.cost_cap == pytest.approx(120.0 * math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10))
    assert resolve(raw()).depot_unit_price == 100.0


def test_tabular_round_trip_sheets_and_another_models_approximation():
    spec = get_model("depot_multi_site_single_lru_multi_sru")
    frames = spec.tabular.to_frames(EXAMPLE)

    assert "unit_price" in frames["sites"].columns and "depot_unit_price" in frames["settings"].columns

    assert list(frames) == ["items", "sites", "srus", "settings"]
    assert list(frames["srus"].columns) == list(get_model("single_site_single_lru_multi_sru").tabular.to_frames(
        get_model("single_site_single_lru_multi_sru").example
    )["srus"].columns)
    assert spec.tabular.from_frames(frames) == EXAMPLE
    frames["settings"]["approximation"] = "vari-metric"
    assert read_frames(spec, frames) == EXAMPLE
    with pytest.raises(TabularInputError) as caught:
        spec.tabular.from_frames(frames)
    assert [str(problem) for problem in caught.value.problems] == ["settings, column approximation: unknown column"]


# --- least stocks ---


def bought_above(stock: Stock, least: Stock) -> Stock:
    (srus, depot, sites), (own_srus, own_depot, own_sites) = stock, least
    less = [tuple(s - held for s, held in zip(*pair, strict=True)) for pair in ((srus, own_srus), (sites, own_sites))]
    return less[0], depot - own_depot, less[1]


# n and s share a pipeline and a price here, and not their least stock
@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("least", [((0, 2), 1, (2, 0)), ((3, 0), 4, (0, 0)), ((0, 0), 0, (1, 3))])
def test_from_least_stocks_every_row_is_at_least_them_and_pays_for_what_is_above(least, raised_precision):
    params = small(cost_cap=6.0)
    params = params.model_copy(update={"sites": [site.model_copy(update={"demand_rate": 0.75}) for site in params.sites]})
    (a, b), depot, (n, s) = least
    stocks = {"depot": depot, "n": n, "s": s, "a": a, "b": b}

    table = analytic_efficient_curve(params, raised_precision=raised_precision, least_stocks=stocks)

    assert stock_of(table.iloc[0], params) == least and table["cumulative_cost"].iloc[0] == 0
    for _, row in table.iterrows():
        bought = bought_above(stock_of(row, params), least)
        assert min(*bought[0], bought[1], *bought[2]) >= 0
        assert row["cumulative_cost"] == pytest.approx(cost_of(params, bought), abs=1e-12)
        assert row["expected_backorders"] == pytest.approx(direct_ebo(params, stock_of(row, params)), rel=1e-9)
        assert row["depot_expected_backorders"] == pytest.approx(
            direct_depot_ebo(params, *stock_of(row, params)[:2]), rel=1e-9, abs=1e-14
        )
    assert table["cumulative_cost"].max() == 6.0
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))
    assert table["efficient"].tolist() == [on_southwest_boundary(points, x, y) for x, y in points]
    assert len(table) <= table_rows(params, raised_precision=raised_precision, least_stocks=stocks)


def test_least_stocks_can_make_more_rows_than_none_and_table_rows_counts_them():
    params = DepotMultiSiteSingleLRUMultiSRUInput(
        depot_unit_price=1.0,
        repair_turnaround_time_sru_in_stock=1.0,
        transit_time_site_to_depot=1.0,
        transit_time_depot_to_site=1.0,
        sites=[Site(site_name="n", demand_rate=1.0, unit_price=1.3)],
        srus=[SRU(sru_name="a", demand_rate=0.8, repair_turnaround_time=2.0, unit_price=0.3)],
        cost_cap=8.0,
    )
    least = {"depot": 2, "n": 2}

    rows = len(analytic_efficient_curve(params, least_stocks=least))

    assert table_rows(params) < rows <= table_rows(params, least_stocks=least)


def test_a_residue_from_least_stocks_is_not_told_to_lower_the_cap():
    params = small()
    table = analytic_efficient_curve(params).assign(expected_backorders=-1e-46)

    def decisions(least: dict[str, int] | None) -> list[str]:
        return [check.decision for check in postcheck(params, table, raised_precision=True, least_stocks=least)]

    assert decisions(None) == decisions({"n": 0}) and all("lower cost_cap" in decision for decision in decisions(None))
    assert decisions({"n": 1}) and all(decision.endswith("read their values as zero.") for decision in decisions({"n": 1}))


def test_step_2_from_least_stocks_keeps_the_sources_backorders_of_empty_sites():
    params = small()
    least = {"depot": 1, "n": 2, "b": 1}

    step_2 = depot_solutions(params, least_stocks=least)

    assert step_2["stock_level_depot"].min() == 1 and step_2["stock_level_b"].min() == 1
    assert step_2["cumulative_cost"].min() == 0
    # (5.5), whatever the sites hold
    assert step_2["expected_backorders"].tolist() == pytest.approx((1.5 * 0.5 + step_2["depot_expected_backorders"]).tolist())
    curves = list(restricted_curves(params, least_stocks=least))
    assert min(curve["stock_level_n"].min() for curve in curves) == 2
    solution = step_2[step_2["efficient"]].iloc[0]
    curve = site_curve(params, solution, least_stocks=least)
    assert curve["stock_level_n"].iloc[0] == 2 and solution["cumulative_cost"] == 0
    # nothing bought yet, so the whole cap is left for the sites
    assert curve["cumulative_cost"].tolist() == [float(k) for k in range(9)]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_availability_from_least_stocks_is_that_of_the_rows_stocks(raised_precision):
    params = small(cost_cap=4.0).model_copy(update={"number_of_systems": 2})

    table = analytic_efficient_curve(params, raised_precision=raised_precision, least_stocks={"depot": 2, "s": 2, "a": 1})

    for _, row in table.iterrows():
        down = direct_systems_down(params, stock_of(row, params), 2)
        assert row["availability"] == pytest.approx(1 - down / 2, rel=1e-9)


def test_least_stocks_of_none_change_nothing():
    params = small().model_copy(update={"number_of_systems": 2})
    zeros = dict.fromkeys(["depot", "n", "s", "a", "b"], 0)

    pd.testing.assert_frame_equal(
        analytic_efficient_curve(params, least_stocks=zeros), analytic_efficient_curve(params), check_exact=True
    )
    assert compute.work(params, least_stocks=zeros) == compute.work(params)
    assert table_rows(params, least_stocks=zeros) == table_rows(params)
    # the rows below them are computed too, however few solutions are left
    for place in zeros:
        assert compute.work(params, least_stocks={place: 100_000}) > compute.work(params), place
    with pytest.raises(ValueError, match="least_stocks names rotor"):
        analytic_efficient_curve(params, least_stocks={"rotor": 1})


def every_curves_table(
    params: DepotMultiSiteSingleLRUMultiSRUInput, least_stocks: dict[str, int] | None = None
) -> pd.DataFrame:
    """The core table from the public step functions, which leave no depot stock out."""
    params, least, start_cost = after_start(params, compute.pipeline_start(params, least_stocks))
    return pay_for_start(efficient_curve(restricted_curves(params, least_stocks=least)), start_cost)


def counted(monkeypatch, name: str) -> list[int]:
    """[0], and in it from now on how often `compute`'s function `name` is called."""
    calls, original = [0], getattr(compute, name)

    def call(*arguments, **keywords):
        calls[0] += 1
        return original(*arguments, **keywords)

    monkeypatch.setattr(compute, name, call)
    return calls


KINDS = ["one price", "several prices", "no transit", "far below the means", "least stocks", "from the means", "a few spares"]


def random_case(kind: str, rng: random.Random) -> tuple[DepotMultiSiteSingleLRUMultiSRUInput, dict[str, int] | None]:
    """An input of this kind, and the least stocks to start it from."""
    price = rng.choice([0.1, 7.0, 8500.0])
    # with the largest scale every spare lowers the backorders by one wherever it is, and depot stocks tie but for rounding
    scale = 1e4 if kind == "far below the means" else 1.0
    sites = [
        Site(
            site_name=f"b{j}",
            demand_rate=scale * rng.choice([0.05, 0.3, 1.0, 10 ** rng.uniform(-2, 0.5)]),
            unit_price=price * rng.choice([0.4, 1.7, 3.0]) if kind == "several prices" else price,
        )
        for j in range(rng.randint(1, 5))
    ]
    srus = [
        SRU(
            sru_name=f"s{i}",
            demand_rate=scale * 10 ** rng.uniform(-1.5, 0),
            repair_turnaround_time=rng.uniform(0.5, 10),
            unit_price=price * rng.choice([0.2, 0.5, 1.0, rng.uniform(0.1, 2)]),
        )
        for i in range(rng.randint(1, 3))
    ]
    params = DepotMultiSiteSingleLRUMultiSRUInput(
        item_name="engine",
        depot_unit_price=price,
        repair_turnaround_time_sru_in_stock=rng.uniform(0, 5),
        transit_time_site_to_depot=rng.choice([0.0, 2.0]),
        transit_time_depot_to_site=0.0 if kind == "no transit" else rng.choice([0.01, 1.0, rng.uniform(0.1, 8)]),
        sites=sites,
        srus=srus,
        cost_cap=price * (rng.randint(1, 4) if kind == "a few spares" else rng.randint(15, 50)),
        start_at_pipeline_mean=kind == "from the means",
    )
    if kind == "from the means":
        start = compute.pipeline_start(params.model_copy(update={"cost_cap": 1e9}))
        params = params.model_copy(update={"cost_cap": params.cost_cap + start.cost})
    places = ["depot", *(site.site_name for site in sites), *(sru.sru_name for sru in srus)]
    return params, {place: rng.randint(0, 9) for place in places} if kind == "least stocks" else None


@pytest.mark.parametrize("kind", KINDS)
def test_the_depot_stocks_left_out_change_nothing(monkeypatch, kind):
    rng = random.Random(kind)
    curves, bounds = counted(monkeypatch, "_site_curve"), counted(monkeypatch, "_least_backorders")
    left_out = bounded = 0
    for _ in range(12):
        params, least = random_case(kind, rng)
        curves[0] = bounds[0] = 0
        table = analytic_efficient_curve(params, least_stocks=least)
        made, curves[0] = curves[0], 0

        pd.testing.assert_frame_equal(table, every_curves_table(params, least), check_exact=True)
        left_out += curves[0] - made
        # at most once, and `restricted_curves` never needs it
        assert bounds[0] <= 1 and (bounds[0] == 1 or made == curves[0])
        bounded += bounds[0]
    if kind == "several prices":
        assert left_out == bounded == 0
    elif kind == "far below the means":
        # some curves gain nothing there, for rounding alone, but a later one still may
        assert left_out == 0 < bounded
    elif kind != "a few spares":
        assert left_out > 0


@pytest.mark.parametrize("kind", [kind for kind in KINDS if kind != "several prices"])
def test_no_site_curve_has_fewer_backorders_than_the_sites_with_the_least_wait_at_the_depot(kind):
    rng = random.Random(kind)
    for _ in range(4):
        params, least = random_case(kind, rng)
        params, least, _ = after_start(params, compute.pipeline_start(params, least))
        step_2 = depot_solutions(params, least_stocks=least)
        efficient = step_2[step_2["efficient"]]
        at_least = compute._least_backorders(params, efficient.to_dict("records"), least)
        for _, solution in efficient.iterrows():
            curve = site_curve(params, solution, least_stocks=least)
            assert (curve["expected_backorders"].to_numpy() >= at_least[: len(curve)]).all()


@pytest.mark.parametrize("kind", ["one price", "far below the means", "a few spares"])
def test_the_least_backorders_are_computed_only_where_a_depot_stock_gained_nothing(monkeypatch, kind):
    rng = random.Random(kind)
    bounds = counted(monkeypatch, "_least_backorders")
    needed = []
    for _ in range(6):
        params, _ = random_case(kind, rng)
        bounds[0] = 0
        analytic_efficient_curve(params)

        step_2 = depot_solutions(params)
        gained_nothing = False
        for _, solutions in step_2[step_2["efficient"]].groupby("sru_step"):
            fewest: dict[float, float] = {}
            # with the last depot stock there is nothing left to stop
            for _, solution in solutions.sort_values("stock_level_depot").iloc[:-1].iterrows():
                curve = site_curve(params, solution)
                points = dict(zip(curve["cumulative_cost"], curve["expected_backorders"], strict=True))
                gained_nothing |= all(ebo >= fewest.get(cost, math.inf) for cost, ebo in points.items())
                fewest |= {cost: min(ebo, fewest.get(cost, math.inf)) for cost, ebo in points.items()}
        assert bounds[0] == gained_nothing
        needed.append(gained_nothing)
    assert all(needed) if kind == "one price" else not all(needed)


def test_the_example_stops_early_only_with_one_price_and_in_doubles(monkeypatch):
    example = resolve(EXAMPLE).model_copy(update={"number_of_systems": None})
    one_price = example.model_copy(
        update={"sites": [site.model_copy(update={"unit_price": example.depot_unit_price}) for site in example.sites]}
    )
    curves = counted(monkeypatch, "_site_curve")

    def left_out(params: DepotMultiSiteSingleLRUMultiSRUInput, raised_precision: bool) -> int:
        curves[0] = 0
        analytic_efficient_curve(params, raised_precision=raised_precision)
        return depot_solutions(params, raised_precision=raised_precision)["efficient"].sum() - curves[0]

    assert left_out(one_price, False) > 0
    assert left_out(one_price, True) == 0
    assert left_out(example, False) == 0


def test_plots_return_figures():
    table = analytic_efficient_curve(small())

    assert plot_efficient_curve(table).axes[0].get_ylabel() == "Expected backorders at the sites"
    labels = [line.get_label() for line in plot_stock_levels(table).axes[0].get_lines()]
    assert labels == ["depot", "n", "s", "a", "b"]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_every_row_is_a_stock_with_no_less_anywhere_at_its_cost_and_backorders(raised_precision):
    # 1.5 LRUs at the depot, 2.2 and 1.1 on their way to the sites, 1 of each SRU
    params = small(to_site=2.2, cost_cap=12.0)
    first = ((1, 1), 1, (2, 1))
    above = {
        stock: point
        for stock, point in all_points(params).items()
        if min(*(more := bought_above(stock, first))[0], more[1], *more[2]) >= 0
    }

    table = analytic_efficient_curve(
        params.model_copy(update={"start_at_pipeline_mean": True}), raised_precision=raised_precision
    )

    stocks = [stock_of(row, params) for _, row in table.iterrows()]
    assert stocks[0] == first and table["cumulative_cost"].iloc[0] == cost_of(params, first) == 7.0
    assert len(set(stocks)) > 5
    for stock, (_, row) in zip(stocks, table.iterrows(), strict=True):
        cost, ebo = above[stock]
        assert (row["cumulative_cost"], row["expected_backorders"]) == (cost, pytest.approx(ebo, rel=1e-9))


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> the SRU solutions (Step 1),
    the depot's curves and their hull (Step 2), the sites' allocation for
    each efficient one and the efficient curve (Step 3) -> outputs, written
    to real files for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    table = analytic_efficient_curve(params)
    baskets = basket_for_availability_targets(
        table, availability_targets=[0.80, 0.90, 0.95]
    )
    step_2 = depot_solutions(params)

    output_dir = write_end_to_end_outputs(
        "depot_multi_site_single_lru_multi_sru",
        raw_input=pd.concat(
            [
                pd.DataFrame([site.model_dump() for site in raw_input.sites]).add_prefix("site_"),
                pd.DataFrame([sru.model_dump() for sru in raw_input.srus]).add_prefix("sru_"),
            ],
            axis=1,
        ).assign(
            **{f"lru_{k}": v for k, v in raw_input.items[0].model_dump().items()},
            **raw_input.model_dump(exclude={"items", "sites", "srus"}),
        ),
        sheets={
            "efficient_curve": table,
            "availability_targets": baskets,
            "sru_solutions": sru_solutions(params),
            "depot_solutions": step_2,
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels": plot_stock_levels(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels.png"):
        assert (output_dir / name).exists()
