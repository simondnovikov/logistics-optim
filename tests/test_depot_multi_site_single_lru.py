import itertools
import math
import random
import tracemalloc
from decimal import Decimal
from fractions import Fraction

import pandas as pd
import pytest
from depot_multi_site_single_lru_cases import (
    direct_site_ebo,
    direct_site_pmf,
    direct_systems_down,
    small,
    southwest_boundary,
)
from direct_sums import negative_binomial_pmf, poisson_pmf, tail_moments
from e2e_helpers import write_end_to_end_outputs

from logistics_optim.models.depot_multi_site_single_lru import (
    EXAMPLE,
    DepotMultiSiteSingleLRUInput,
    Site,
    analytic_efficient_curve,
    basket_for_availability_targets,
    compute,
    depot_table,
    efficient_curve,
    fixed_depot_solutions,
    max_total_stock,
    negative_binomial_table,
    pipeline_moments,
    postcheck,
    resolve,
    restricted_curves,
    site_tables,
    systems_down,
)
from logistics_optim.models.depot_multi_site_single_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_location,
)
from logistics_optim.models.single_site_single_lru import (
    SingleSiteSingleLRUInput,
    backorder_table,
)


def test_depot_table_is_the_poisson_pipeline_of_all_sites():
    params = small()
    table = depot_table(params)

    assert list(table.index) == list(range(max_total_stock(params) + 1))
    for s in table.index:
        _, ebo, vbo = tail_moments(lambda k: poisson_pmf(0.8 * 4.0, k), s)
        assert table.loc[s, "expected_backorders"] == pytest.approx(ebo, rel=1e-12)
        assert table.loc[s, "backorder_variance"] == pytest.approx(vbo, rel=1e-9)


@pytest.mark.parametrize("depot_stock", [0, 1, 3, 6])
def test_pipeline_moments_match_the_binomial_split_of_depot_backorders(depot_stock):
    params = small()
    depot = depot_table(params)

    moments = pipeline_moments(
        params, depot.loc[depot_stock, "expected_backorders"], depot.loc[depot_stock, "backorder_variance"]
    )

    _, ebo_0, vbo_0 = tail_moments(lambda k: poisson_pmf(3.2, k), depot_stock)
    for site in params.sites:
        share = site.demand_rate / 0.8
        mean = site.demand_rate * 1.0 + share * ebo_0
        variance = site.demand_rate * 1.0 + share * (1 - share) * ebo_0 + share**2 * vbo_0
        assert moments.loc[site.site_name, "mean"] == pytest.approx(mean, rel=1e-12)
        assert moments.loc[site.site_name, "variance"] == pytest.approx(variance, rel=1e-9)
    if depot_stock == 0:
        # (3.13): with no stock at the depot, variance and mean are both lambda_j (T_db + T_bd + T_rep)
        expected = [site.demand_rate * 5.0 for site in params.sites]
        assert moments["mean"].tolist() == pytest.approx(expected)
        assert moments["variance"].tolist() == pytest.approx(expected)
    else:
        assert (moments["variance"] > moments["mean"]).all()


@pytest.mark.parametrize(("mean", "ratio"), [(0.7, 1.3), (4.0, 2.5), (25.0, 1.05)])
def test_negative_binomial_table_matches_its_pmf_summed_directly(mean, ratio):
    table = negative_binomial_table("x", mean, ratio - 1, 10.0, 40)

    for s in table.index:
        pmf = negative_binomial_pmf(mean, ratio, s)
        backorder, ebo, _ = tail_moments(lambda k: negative_binomial_pmf(mean, ratio, k), s)
        assert table.loc[s, "p"] == pytest.approx(pmf, rel=1e-10, abs=1e-300)
        # the recursion's subtractions leave an absolute residue near 1e-14
        assert table.loc[s, "backorder_prob"] == pytest.approx(backorder, rel=1e-8, abs=1e-13)
        assert table.loc[s, "expected_backorders"] == pytest.approx(ebo, rel=1e-8, abs=1e-13)
    assert table["cumulative_cost"].tolist() == [10.0 * s for s in table.index]


def test_negative_binomial_table_tends_to_poisson_as_the_ratio_tends_to_one():
    poisson = backorder_table(
        SingleSiteSingleLRUInput(demand_rate=4.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=20)
    )
    near = negative_binomial_table("x", 4.0, 1e-9, 1.0, 20)

    # each table's double recursions leave a residue of about 1e-15 in its last rows
    for column in ("p", "backorder_prob", "expected_backorders"):
        assert near[column].tolist() == pytest.approx(poisson[column].tolist(), rel=1e-6, abs=4e-15)


def test_vari_metric_is_metric_when_the_depot_holds_no_stock():
    vari = fixed_depot_solutions(small("vari-metric"), 0)
    metric = fixed_depot_solutions(small("metric"), 0)

    pd.testing.assert_frame_equal(vari, metric)
    assert not fixed_depot_solutions(small("vari-metric"), 2).equals(fixed_depot_solutions(small("metric"), 2))


def test_a_depot_variance_not_above_its_mean_takes_the_poisson_limit():
    params = small()
    tables = site_tables(params, 2, 0.4, 0.4)

    for site in params.sites:
        poisson = backorder_table(
            SingleSiteSingleLRUInput(
                demand_rate=site.demand_rate,
                repair_turnaround_time=1.0 + 0.4 / 0.8,
                unit_price=1.0,
                max_stock_level=5,
                item_name=site.site_name,
            )
        )
        pd.testing.assert_frame_equal(tables[site.site_name], poisson)


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_each_row_is_the_sum_of_its_sites_expected_backorders(approximation):
    params = small(approximation)
    for restricted in restricted_curves(params):
        depot_stock = int(restricted["stock_level_depot"].iloc[0])
        for total, row in restricted.iterrows():
            assert row["cumulative_cost"] == total * params.unit_price
            assert sum(row[f"stock_level_{b.site_name}"] for b in params.sites) == total - depot_stock
            direct = sum(
                direct_site_ebo(params, depot_stock, b, row[f"stock_level_{b.site_name}"]) for b in params.sites
            )
            assert row["expected_backorders"] == pytest.approx(direct, rel=1e-9)


def brute_force(params: DepotMultiSiteSingleLRUInput) -> dict[int, float]:
    """The fewest expected backorders over every split of each total stock."""
    ebo = {
        (s_0, b.site_name, s): direct_site_ebo(params, s_0, b, s)
        for s_0 in range(max_total_stock(params) + 1)
        for b in params.sites
        for s in range(max_total_stock(params) + 1 - s_0)
    }
    best: dict[int, float] = {}
    for split in itertools.product(range(max_total_stock(params) + 1), repeat=len(params.sites) + 1):
        total = sum(split)
        if total <= max_total_stock(params):
            value = sum(ebo[split[0], b.site_name, s] for b, s in zip(params.sites, split[1:], strict=True))
            best[total] = min(best.get(total, math.inf), value)
    return best


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_efficient_curve_is_the_brute_force_best_split_and_its_lower_convex_hull(approximation):
    params = small(approximation)
    table = analytic_efficient_curve(params)
    best = brute_force(params)

    assert list(table.index) == sorted(best)
    assert table["expected_backorders"].tolist() == pytest.approx([best[t] for t in sorted(best)], rel=1e-9)
    assert table["efficient"].tolist() == southwest_boundary([best[t] for t in sorted(best)])
    assert table["efficient"].iloc[0]


def test_efficient_curve_prefers_the_least_depot_stock_among_equal_splits():
    first = pd.DataFrame(
        {"stock_level_depot": [0, 0], "cumulative_cost": [0.0, 1.0], "expected_backorders": [3.0, 2.0]},
        index=pd.Index([0, 1], name="total_stock"),
    )
    second = pd.DataFrame(
        {"stock_level_depot": [1, 1], "cumulative_cost": [1.0, 2.0], "expected_backorders": [2.0, 0.5]},
        index=pd.Index([1, 2], name="total_stock"),
    )

    table = efficient_curve([first, second])

    assert table["stock_level_depot"].tolist() == [0, 0, 1]
    assert table["efficient"].tolist() == [True, False, True]


def test_a_point_on_an_edge_of_the_hull_is_efficient():
    points = pd.DataFrame(
        {
            "stock_level_depot": [0, 0, 0, 0],
            "cumulative_cost": [0.0, 1.0, 2.0, 3.0],
            "expected_backorders": [3.0, 2.0, 1.0 + 1e-15, 0.0],
        },
        index=pd.Index([0, 1, 2, 3], name="total_stock"),
    )

    assert efficient_curve([points])["efficient"].tolist() == [True, True, True, True]
    above = points.assign(expected_backorders=[3.0, 2.0, 1.01, 0.0])
    assert efficient_curve([above])["efficient"].tolist() == [True, True, False, True]


@pytest.mark.parametrize(
    ("x", "y", "efficient"),
    [
        # (3, 0.36) lies above the chord from (2, 0.4) to (4, 0.1), once or twice
        ([0, 1, 2, 3, 4], [1.0, 0.6, 0.4, 0.36, 0.1], [True, True, True, False, True]),
        ([0, 1, 2, 3, 3, 4], [1.0, 0.6, 0.4, 0.36, 0.36, 0.1], [True, True, True, False, False, True]),
        # a vertex given twice is efficient twice
        ([0, 1, 2, 2, 3, 4], [1.0, 0.6, 0.4, 0.4, 0.36, 0.1], [True, True, True, True, False, True]),
        ([0, 0, 1], [1.0, 1.0, 0.0], [True, True, True]),
        # (1, 9) lies 4 above the chord whether given once or next to a near copy
        ([0, 1, 1, 2], [10.0, 9.0, 9.0, 0.0], [True, False, False, True]),
        ([0.0, 1.0, 1.0 + 2**-40, 2.0], [10.0, 9.0, 9.0 - 2**-30, 0.0], [True, False, False, True]),
        # whether a point is on an edge depends on the edge's drop, not on its height
        ([0, 1, 2], [2e-3, 1.5e-3, 0.0], [True, False, True]),
        ([0, 1, 2], [1e6 + 2e-3, 1e6 + 1.5e-3, 1e6], [True, False, True]),
    ],
)
def test_a_repeated_or_nearly_repeated_point_counts_as_one(x, y, efficient):
    assert compute.southwest_boundary(x, y) == efficient


def test_the_boundary_is_the_exact_one_on_random_points_with_near_copies():
    rng = random.Random(0)
    for _ in range(500):
        points, x, y = [], 0, 20
        for _ in range(rng.randint(2, 8)):
            points.append((Fraction(x), Fraction(y)))
            x, y = x + rng.randint(1, 3), max(0, y - rng.randint(0, 6))
        points += [(Fraction(rng.randint(0, x)), Fraction(rng.randint(0, 20))) for _ in range(rng.randint(0, 3))]
        floats = sorted({(float(px), float(py)) for px, py in points})
        for px, py in list(floats):
            if rng.random() < 0.5:
                floats.append((px * (1 + 1e-14), py * (1 - 1e-14)))
        floats.sort()
        got = compute.southwest_boundary([p[0] for p in floats], [p[1] for p in floats])
        exact = _exact_southwest([(Fraction(px), Fraction(py)) for px, py in floats])
        for flag, (px, py), on in zip(got, floats, exact):
            assert flag or not on, (floats, px, py)
            # a point within the tolerance of an edge (drops here are at most 20) may count as on it
            if flag and not on:
                assert _distance_to_boundary(floats, exact, px, py) <= 1e-9 * 20


def _exact_southwest(points: list[tuple[Fraction, Fraction]]) -> list[bool]:
    """Section 2.1's definition: the points minimising cost + q * F for some
    q > 0, up to the first point with the fewest F, in exact arithmetic."""
    lowest = min(range(len(points)), key=lambda i: points[i][1])
    candidates = range(lowest + 1)
    on = []
    for i, (xi, yi) in enumerate(points):
        if xi > points[lowest][0] or (xi == points[lowest][0] and yi > points[lowest][1]):
            on.append(False)
            continue
        low, high = Fraction(0), None
        feasible = True
        for j in candidates:
            xj, yj = points[j]
            # xi + q yi <= xj + q yj  <=>  q (yi - yj) <= xj - xi
            if yi > yj:
                bound = (xj - xi) / (yi - yj)
                high = bound if high is None else min(high, bound)
            elif yi < yj:
                low = max(low, (xi - xj) / (yj - yi))
            elif xi > xj:
                feasible = False
        on.append(feasible and (high is None or (high > 0 and low <= high)))
    return on


def _distance_to_boundary(points, exact, px, py) -> float:
    vertices = [p for p, on in zip(points, exact) if on]
    gaps = [abs(py - vy) + abs(px - vx) for vx, vy in vertices]
    for (x1, y1), (x2, y2) in itertools.pairwise(vertices):
        if x1 < px < x2:
            gaps.append(abs(py - (y1 + (y2 - y1) * (px - x1) / (x2 - x1))))
    return min(gaps)


def test_example_needs_stock_at_the_depot_and_every_site_for_the_lowest_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    lowest = basket_for_availability_targets(table, [0.80]).iloc[0]

    assert lowest["stock_level_depot"] > 0
    assert all(lowest[f"stock_level_{site.site_name}"] > 0 for site in params.sites)
    assert lowest["total_stock"] == lowest.filter(like="stock_level_").sum()


def test_availability_baskets_are_the_cheapest_total_stock_meeting_each_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    baskets = basket_for_availability_targets(table, [0.8, 0.9, 0.95])

    for target, row in baskets.iterrows():
        meets = table[1 - table["expected_backorders"] / 36 >= target]
        assert row["total_stock"] == meets.index[0]
        assert row["achieved_availability"] == table.loc[row["total_stock"], "availability"]
    assert "stock_level" not in baskets.columns
    assert baskets["cumulative_cost"].is_monotonic_increasing


@pytest.mark.parametrize("approximation", ["metric", "vari-metric"])
def test_availability_is_the_whole_fleets_expected_share_of_systems_up(approximation):
    params = small(approximation, cost_cap=12.0).model_copy(update={"number_of_systems": 3})

    table = analytic_efficient_curve(params)

    for total, row in table.iterrows():
        depot_stock = int(row["stock_level_depot"])
        pmfs = [direct_site_pmf(params, depot_stock, site) for site in params.sites]
        stocks = [int(row[f"stock_level_{site.site_name}"]) for site in params.sites]
        down = direct_systems_down(pmfs, stocks, 3)
        assert row["availability"] == pytest.approx(1 - down / 3, rel=1e-9, abs=1e-12), total
    assert table["availability"].between(0, 1).all()
    # fewer systems down than backorders where the pipelines can hold more units than the fleet
    assert table.loc[0, "availability"] > 1 - table.loc[0, "expected_backorders"] / 3 + 0.05
    assert "availability" not in analytic_efficient_curve(small(approximation)).columns


@pytest.mark.parametrize("approximation", ["metric", "vari-metric"])
@pytest.mark.parametrize("fleet", [1, 4, 30])
def test_availability_with_one_site_is_its_expected_share_of_systems_up(approximation, fleet):
    model = small(approximation, cost_cap=12.0)
    params = model.model_copy(update={"sites": model.sites[:1], "number_of_systems": fleet})

    table = analytic_efficient_curve(params)

    for total, row in table.iterrows():
        pmf = direct_site_pmf(params, int(row["stock_level_depot"]), params.sites[0])
        down = direct_systems_down([pmf], [int(row["stock_level_a"])], fleet)
        assert row["availability"] == pytest.approx(1 - down / fleet, rel=1e-9, abs=1e-12), total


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
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 3})

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert raised["availability"].dtype == float
    assert raised["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)


def test_systems_down_is_in_decimals_at_raised_precision():
    params = small(cost_cap=6.0).model_copy(update={"number_of_systems": 2})
    table = analytic_efficient_curve(params, raised_precision=True)

    down = systems_down(params, table, raised_precision=True)

    assert all(isinstance(value, Decimal) for value in down)
    assert [float(value) for value in down] == pytest.approx((2 * (1 - table["availability"])).tolist(), abs=1e-15)


def test_raised_precision_agrees_with_doubles():
    params = small(cost_cap=12.0)

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert raised["expected_backorders"].dtype == float
    assert raised["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-13)
    assert [check.level for check in postcheck(params, raised, raised_precision=True)] == ["info"]


def test_sites_with_the_same_demand_rate_share_a_table_computed_once(monkeypatch):
    params = small().model_copy(
        update={"sites": [Site(site_name=name, demand_rate=rate) for name, rate in [("a", 0.5), ("b", 0.3), ("c", 0.5)]]}
    )
    depot = depot_table(params).loc[2]
    computed = []
    original = compute.negative_binomial_columns
    monkeypatch.setattr(
        compute, "negative_binomial_columns", lambda mean, *values: (computed.append(mean), original(mean, *values))[1]
    )

    tables = site_tables(params, 2, depot["expected_backorders"], depot["backorder_variance"])

    moments = pipeline_moments(params, depot["expected_backorders"], depot["backorder_variance"])
    assert computed == moments.loc[["a", "b"], "mean"].tolist()
    pd.testing.assert_frame_equal(tables["c"].drop(columns="item"), tables["a"].drop(columns="item"))
    assert (tables["c"]["item"] == "c").all() and (tables["a"]["item"] == "a").all()


def test_efficient_curve_takes_tables_computed_any_other_way():
    # whole numbers first, stocks the first table lacks, a tie, and a column the function does not read
    def restricted(depot_stock, first, backorders, **columns):
        stock = [first + k for k in range(len(backorders))]
        return pd.DataFrame(
            {
                "stock_level_depot": depot_stock,
                "stock_level_a": [total - depot_stock for total in stock],
                "cumulative_cost": [2.0 * total for total in stock],
                "expected_backorders": backorders,
                **columns,
                "source": f"run {depot_stock}",
            },
            index=pd.Index(stock, name="total_stock"),
        )

    tables = [
        restricted(1, 1, [5, 4, 3], site_purchased=[None, "a", "a"], marginal_value=[math.nan, 1.0, 1.0]),
        restricted(0, 0, [9.0, 5.0, 3.5]),
        restricted(3, 3, [2.5, 2.25]),
    ]
    given = [table.copy() for table in tables]

    curve = efficient_curve(iter(tables))

    assert curve.index.tolist() == [0, 1, 2, 3, 4] and curve.index.name == "total_stock"
    assert curve["expected_backorders"].tolist() == [9.0, 5.0, 3.5, 2.5, 2.25]
    assert curve["stock_level_depot"].tolist() == [0, 1, 0, 3, 3]
    assert curve["source"].tolist() == ["run 0", "run 1", "run 0", "run 3", "run 3"]
    assert list(curve.columns) == [*given[1].columns, "efficient"]
    for table, before in zip(tables, given, strict=True):
        pd.testing.assert_frame_equal(table, before)


@pytest.mark.parametrize("position", [0, 1])
@pytest.mark.parametrize(
    "change",
    [lambda table: table.iloc[:0], lambda table: table.drop(columns="note"), lambda table: table.assign(other=1.0)],
    ids=["no rows", "a column less", "a column more"],
)
def test_efficient_curve_refuses_tables_that_do_not_match(change, position):
    tables = [table.assign(note="x") for table in restricted_curves(small())]
    tables[position] = change(tables[position])

    with pytest.raises(ValueError, match="must have a row, and the same columns as the first"):
        efficient_curve(tables)


def test_backorders_far_down_the_curve_keep_their_relative_precision():
    # the recursions and the running total in doubles gave negative rows from about 1e-15 down
    params = small(cost_cap=45.0)

    table = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert 0 < table["expected_backorders"].iloc[-1] < 1e-20
    assert table["expected_backorders"].tolist() == pytest.approx(raised["expected_backorders"].tolist(), rel=1e-12, abs=0)
    assert [check.level for check in postcheck(params, table)] == ["info"]


@pytest.mark.parametrize("to_site", [0.0, 0.5, 20.0])
def test_the_bounds_work_counts_with_hold_for_every_site_at_every_depot_stock(to_site):
    for rate in (0.01, 0.8, 30.0, 400.0):
        params = small(cost_cap=3000.0).model_copy(
            update={
                "sites": [Site(site_name="a", demand_rate=rate), Site(site_name="b", demand_rate=rate / 4)],
                "transit_time_depot_to_site": to_site,
            }
        )
        depot, bounds = depot_table(params), compute.site_pipeline_bounds(params)
        for depot_stock in range(0, 3000, 1 if rate < 1 else 37):
            if depot.loc[depot_stock, "expected_backorders"] < 1e-250:
                break
            moments = pipeline_moments(params, *depot.loc[depot_stock, ["expected_backorders", "backorder_variance"]])
            for site in params.sites:
                least, largest, ratio = bounds[site.demand_rate]
                assert least * (1 - 1e-12) <= moments.loc[site.site_name, "mean"] <= largest * (1 + 1e-12)
                assert 1 + moments.loc[site.site_name, "excess"] <= ratio


def test_plots_return_figures():
    table = analytic_efficient_curve(small())

    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_stock_levels_by_location(table).axes[0].get_lines()] == [
        "depot",
        "a",
        "b",
    ]


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> depot and site tables, the
    allocation for every depot stock and the efficient curve -> outputs,
    written to real files for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    table = analytic_efficient_curve(params)
    baskets = basket_for_availability_targets(
        table, availability_targets=[0.80, 0.90, 0.95]
    )
    lowest_depot_stock = int(baskets["stock_level_depot"].iloc[0])

    output_dir = write_end_to_end_outputs(
        "depot_multi_site_single_lru",
        raw_input=pd.DataFrame([site.model_dump() for site in raw_input.sites]).assign(
            **raw_input.items[0].model_dump(), **raw_input.model_dump(exclude={"items", "sites"})
        ),
        sheets={
            "efficient_curve": table,
            "availability_targets": baskets,
            "depot": depot_table(params),
            f"depot_stock_{lowest_depot_stock}": fixed_depot_solutions(params, lowest_depot_stock),
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_location": plot_stock_levels_by_location(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_location.png"):
        assert (output_dir / name).exists()
