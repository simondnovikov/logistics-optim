import itertools
import math
import random
import tracemalloc
import warnings
from decimal import Decimal
from fractions import Fraction
from functools import partial

import numpy as np
import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.models.depot_multi_base_single_lru import (
    EXAMPLE,
    Base,
    BaseRawInput,
    DepotMultiBaseSingleLRUInput,
    DepotMultiBaseSingleLRURawInput,
    ItemRawInput,
    analytic_efficient_curve,
    base_tables,
    basket_for_availability_targets,
    compute,
    depot_table,
    efficient_curve,
    fixed_depot_solutions,
    max_total_stock,
    negative_binomial_table,
    pipeline_moments,
    postcheck,
    precompute,
    resolve,
    restricted_curves,
    systems_down,
    table_rows,
    work,
)
from logistics_optim.models.depot_multi_base_single_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_location,
)
from logistics_optim.models.single_base_single_lru import (
    SingleBaseSingleLRUInput,
    backorder_table,
)
from logistics_optim.pipeline_start import after_start, pay_for_start
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError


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


def small(approximation: str = "vari-metric", cost_cap: float = 7.0) -> DepotMultiBaseSingleLRUInput:
    return DepotMultiBaseSingleLRUInput(
        unit_price=1.0,
        mean_repair_time=3.0,
        transport_time_base_to_depot=1.0,
        transport_time_depot_to_base=1.0,
        bases=[Base(base_name="a", arrival_rate=0.5), Base(base_name="b", arrival_rate=0.3)],
        cost_cap=cost_cap,
        approximation=approximation,
    )


def direct_base_pmf(params: DepotMultiBaseSingleLRUInput, depot_stock: int, base: Base):
    """The base's pipeline distribution from the source's definitions, by
    direct summation: the depot's backorders, the binomial split of them to
    the base (3.3)-(3.6), and the distribution the approximation takes."""
    lam_0 = sum(b.arrival_rate for b in params.bases)
    depot_mean = lam_0 * (params.transport_time_base_to_depot + params.mean_repair_time)
    _, ebo_0, vbo_0 = tail_moments(lambda k: poisson_pmf(depot_mean, k), depot_stock)
    share = base.arrival_rate / lam_0
    in_transit = base.arrival_rate * params.transport_time_depot_to_base
    mean = in_transit + share * ebo_0
    variance = in_transit + share * (1 - share) * ebo_0 + share**2 * vbo_0
    if params.approximation == "metric" or depot_stock == 0:
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_base_ebo(params: DepotMultiBaseSingleLRUInput, depot_stock: int, base: Base, stock: int) -> float:
    """EBO_j(s_0, s_j) by direct summation over `direct_base_pmf`."""
    return tail_moments(direct_base_pmf(params, depot_stock, base), stock)[1]


def direct_systems_down(pmfs: list, stocks: list[int], fleet: int, terms: int = 80) -> float:
    """E[min(B, N)], B = sum_j (X_j - s_j)+ over independent X_j, by direct
    summation over every combination of the X_j up to `terms`."""
    total = 0.0
    for xs in itertools.product(range(terms), repeat=len(pmfs)):
        backorders = sum(max(x - s, 0) for x, s in zip(xs, stocks, strict=True))
        total += min(backorders, fleet) * math.prod(pmf(x) for pmf, x in zip(pmfs, xs, strict=True))
    return total


def test_depot_table_is_the_poisson_pipeline_of_all_bases():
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
    for base in params.bases:
        share = base.arrival_rate / 0.8
        mean = base.arrival_rate * 1.0 + share * ebo_0
        variance = base.arrival_rate * 1.0 + share * (1 - share) * ebo_0 + share**2 * vbo_0
        assert moments.loc[base.base_name, "mean"] == pytest.approx(mean, rel=1e-12)
        assert moments.loc[base.base_name, "variance"] == pytest.approx(variance, rel=1e-9)
    if depot_stock == 0:
        # (3.13): with no stock at the depot, variance and mean are both lambda_j (T_db + T_bd + T_rep)
        expected = [base.arrival_rate * 5.0 for base in params.bases]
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
        SingleBaseSingleLRUInput(arrival_rate=4.0, mean_repair_time=1.0, unit_price=1.0, max_stock_level=20)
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
    tables = base_tables(params, 2, 0.4, 0.4)

    for base in params.bases:
        poisson = backorder_table(
            SingleBaseSingleLRUInput(
                arrival_rate=base.arrival_rate,
                mean_repair_time=1.0 + 0.4 / 0.8,
                unit_price=1.0,
                max_stock_level=5,
                item_name=base.base_name,
            )
        )
        pd.testing.assert_frame_equal(tables[base.base_name], poisson)


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_each_row_is_the_sum_of_its_bases_expected_backorders(approximation):
    params = small(approximation)
    for restricted in restricted_curves(params):
        depot_stock = int(restricted["stock_level_depot"].iloc[0])
        for total, row in restricted.iterrows():
            assert row["cumulative_cost"] == total * params.unit_price
            assert sum(row[f"stock_level_{b.base_name}"] for b in params.bases) == total - depot_stock
            direct = sum(
                direct_base_ebo(params, depot_stock, b, row[f"stock_level_{b.base_name}"]) for b in params.bases
            )
            assert row["expected_backorders"] == pytest.approx(direct, rel=1e-9)


def brute_force(params: DepotMultiBaseSingleLRUInput) -> dict[int, float]:
    """The fewest expected backorders over every split of each total stock."""
    ebo = {
        (s_0, b.base_name, s): direct_base_ebo(params, s_0, b, s)
        for s_0 in range(max_total_stock(params) + 1)
        for b in params.bases
        for s in range(max_total_stock(params) + 1 - s_0)
    }
    best: dict[int, float] = {}
    for split in itertools.product(range(max_total_stock(params) + 1), repeat=len(params.bases) + 1):
        total = sum(split)
        if total <= max_total_stock(params):
            value = sum(ebo[split[0], b.base_name, s] for b, s in zip(params.bases, split[1:], strict=True))
            best[total] = min(best.get(total, math.inf), value)
    return best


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


def test_example_needs_stock_at_the_depot_and_every_base_for_the_lowest_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    lowest = basket_for_availability_targets(table, [0.80]).iloc[0]

    assert lowest["stock_level_depot"] > 0
    assert all(lowest[f"stock_level_{base.base_name}"] > 0 for base in params.bases)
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
        pmfs = [direct_base_pmf(params, depot_stock, base) for base in params.bases]
        stocks = [int(row[f"stock_level_{base.base_name}"]) for base in params.bases]
        down = direct_systems_down(pmfs, stocks, 3)
        assert row["availability"] == pytest.approx(1 - down / 3, rel=1e-9, abs=1e-12), total
    assert table["availability"].between(0, 1).all()
    # fewer systems down than backorders where the pipelines can hold more units than the fleet
    assert table.loc[0, "availability"] > 1 - table.loc[0, "expected_backorders"] / 3 + 0.05
    assert "availability" not in analytic_efficient_curve(small(approximation)).columns


@pytest.mark.parametrize("approximation", ["metric", "vari-metric"])
@pytest.mark.parametrize("fleet", [1, 4, 30])
def test_availability_with_one_base_is_its_expected_share_of_systems_up(approximation, fleet):
    model = small(approximation, cost_cap=12.0)
    params = model.model_copy(update={"bases": model.bases[:1], "number_of_systems": fleet})

    table = analytic_efficient_curve(params)

    for total, row in table.iterrows():
        pmf = direct_base_pmf(params, int(row["stock_level_depot"]), params.bases[0])
        down = direct_systems_down([pmf], [int(row["stock_level_a"])], fleet)
        assert row["availability"] == pytest.approx(1 - down / fleet, rel=1e-9, abs=1e-12), total


def test_systems_down_with_one_base_holds_no_table_as_long_as_the_fleet():
    model = small(cost_cap=3.0)
    params = model.model_copy(update={"bases": model.bases[:1], "number_of_systems": 200_000})
    table = analytic_efficient_curve(params.model_copy(update={"number_of_systems": None}))

    tracemalloc.start()
    try:
        down = systems_down(params, table)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # a base table 200,000 rows longer takes tens of megabytes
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


def test_precompute_records_double_precision_and_the_approximation():
    checks = precompute(None, small())

    assert [(check.item, check.level) for check in checks] == [("all", "info"), ("all bases", "info")]
    assert checks[0].decision == "The computation is run in double precision."
    assert "VARI-METRIC" in checks[1].decision
    assert "METRIC" in precompute(None, small("metric"))[1].decision


def test_precompute_records_raised_precision_on_request():
    (check, _) = precompute(None, small(), raised_precision=True)

    assert (check.finding, check.level) == ("Raised precision was requested.", "info")


def test_a_large_pipeline_is_computed_in_doubles_as_at_raised_precision():
    # exp(-mean) is below the range of a double here: depot 750.3 * 4, base a 750 * 5 with no stock at the depot
    params = small(cost_cap=40.0).model_copy(
        update={
            "bases": [Base(base_name="a", arrival_rate=750.0), Base(base_name="b", arrival_rate=0.3)],
            "number_of_systems": 5,
        }
    )

    assert not compute.raised_precision_needed(params)
    assert all(check.level == "info" for check in precompute(None, params))
    table = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert table.loc[0, "expected_backorders"] == pytest.approx(750.3 * 5.0, rel=1e-15)
    assert (table["expected_backorders"].diff().dropna() < 0).all()
    for column in ("expected_backorders", "availability", "depot_backorder_variance"):
        assert table[column].tolist() == pytest.approx(raised[column].tolist(), rel=1e-13), column


@pytest.mark.parametrize("function", [analytic_efficient_curve, partial(precompute, None)])
def test_a_pipeline_beyond_the_decimals_is_refused_by_name_only_at_raised_precision(monkeypatch, function):
    params = small(cost_cap=2.0).model_copy(
        update={"bases": [Base(base_name="a", arrival_rate=0.5), Base(base_name="b", arrival_rate=1e50)]}
    )
    function(params)

    def computed(*args, **kwargs):
        raise AssertionError("a table was computed")

    monkeypatch.setattr(compute, "backorder_columns", computed)
    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, .* compute it without raised"):
        function(params, raised_precision=True)
    infinite = params.model_copy(update={"mean_repair_time": 1e300})
    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, inf, is not a finite number"):
        function(infinite)


def test_a_base_whose_mean_is_beyond_a_double_is_refused_by_name_where_only_its_table_shows_it():
    params = small("metric").model_copy(
        update={"bases": [Base(base_name="a", arrival_rate=0.5), Base(base_name="b", arrival_rate=5.0)], "transport_time_depot_to_base": 1e308}
    )
    refusal = "^b: arrival_rate \\* mean_repair_time = inf is not a finite number"

    with pytest.raises(ValueError, match=refusal):
        base_tables(params, 0, 1.0, 1.0)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match=refusal):
        list(compute._base_backorders(params, (np.ones(8), np.ones(8)), [0], raised_precision=False))


def test_bases_with_the_same_arrival_rate_share_a_table_computed_once(monkeypatch):
    params = small().model_copy(
        update={"bases": [Base(base_name=name, arrival_rate=rate) for name, rate in [("a", 0.5), ("b", 0.3), ("c", 0.5)]]}
    )
    depot = depot_table(params).loc[2]
    computed = []
    original = compute.negative_binomial_columns
    monkeypatch.setattr(
        compute, "negative_binomial_columns", lambda mean, *values: (computed.append(mean), original(mean, *values))[1]
    )

    tables = base_tables(params, 2, depot["expected_backorders"], depot["backorder_variance"])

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
        restricted(1, 1, [5, 4, 3], base_purchased=[None, "a", "a"], marginal_value=[math.nan, 1.0, 1.0]),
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


@pytest.mark.parametrize("to_base", [0.0, 0.5, 20.0])
def test_the_bounds_work_counts_with_hold_for_every_base_at_every_depot_stock(to_base):
    for rate in (0.01, 0.8, 30.0, 400.0):
        params = small(cost_cap=3000.0).model_copy(
            update={
                "bases": [Base(base_name="a", arrival_rate=rate), Base(base_name="b", arrival_rate=rate / 4)],
                "transport_time_depot_to_base": to_base,
            }
        )
        depot, bounds = depot_table(params), compute.base_pipeline_bounds(params)
        for depot_stock in range(0, 3000, 1 if rate < 1 else 37):
            if depot.loc[depot_stock, "expected_backorders"] < 1e-250:
                break
            moments = pipeline_moments(params, *depot.loc[depot_stock, ["expected_backorders", "backorder_variance"]])
            for base in params.bases:
                least, largest, ratio = bounds[base.arrival_rate]
                assert least * (1 - 1e-12) <= moments.loc[base.base_name, "mean"] <= largest * (1 + 1e-12)
                assert 1 + moments.loc[base.base_name, "excess"] <= ratio


def test_postcheck_flags_a_negative_total_and_suggests_raised_precision():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[table.index[-1], "expected_backorders"] = -1e-15

    (check,) = postcheck(params, table)

    assert check.level == "warning" and check.suggests_raised_precision
    assert check.finding.startswith("expected_backorders is outside its valid range (at least 0) in 1 of 8 rows")
    (raised,) = postcheck(params, table, raised_precision=True)
    assert raised.level == "warning" and not raised.suggests_raised_precision


def test_postcheck_flags_rows_where_the_depot_variance_is_below_its_mean():
    params = small()
    table = analytic_efficient_curve(params)
    # equal to its mean up to rounding: the Poisson limit is then the negative binomial itself
    table.loc[5, "depot_backorder_variance"] = table.loc[5, "depot_expected_backorders"]
    assert [check.level for check in postcheck(params, table)] == ["info"]
    table.loc[5, "depot_backorder_variance"] *= 0.99

    (check,) = postcheck(params, table)

    assert check.finding.startswith("depot_backorder_variance is below depot_expected_backorders in 1 of 8 rows")
    assert postcheck(params.model_copy(update={"approximation": "metric"}), table)[0].level == "info"


def test_postcheck_flags_a_total_that_goes_up():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[4, "expected_backorders"] = table.loc[2, "expected_backorders"]

    (check,) = postcheck(params, table)

    assert check.finding == "expected_backorders goes up at 1 of 7 total stock levels, the first at 4."


@pytest.mark.parametrize(("cost_cap", "unit_price", "total"), [(0.3, 0.1, 3), (3.3, 1.1, 3), (0.75, 0.25, 3), (0.7, 0.25, 2), (0.2999, 0.1, 2), (5.0, 7.0, 0), (7.0, 1.0, 7)])
def test_max_total_stock_is_the_most_spares_the_cost_cap_pays_for(cost_cap, unit_price, total):
    params = small(cost_cap=cost_cap).model_copy(update={"unit_price": unit_price})

    assert max_total_stock(params) == total
    assert table_rows(params) == total + 1
    assert len(analytic_efficient_curve(params)) == total + 1


@pytest.mark.parametrize(("cost_cap", "total"), [(2e9 - 0.5, 1_999_999_999), (3e9 - 2.5, 2_999_999_997)])
def test_the_cost_cap_tolerance_is_in_spares_not_a_share_of_the_cap(cost_cap, total):
    params = small(cost_cap=cost_cap).model_copy(update={"unit_price": 1.0})

    assert max_total_stock(params) == total


def test_max_total_stock_of_a_huge_cost_cap_is_computed_at_once():
    params = small(cost_cap=1e30)

    assert abs(table_rows(params) - 1e30) <= 2


def test_with_no_transport_time_from_the_depot_a_base_holds_only_depot_backorders():
    params = small(cost_cap=12.0).model_copy(update={"transport_time_depot_to_base": 0.0})

    table = analytic_efficient_curve(params)

    for total, row in table.iterrows():
        depot_stock = int(row["stock_level_depot"])
        direct = sum(direct_base_ebo(params, depot_stock, b, row[f"stock_level_{b.base_name}"]) for b in params.bases)
        assert row["expected_backorders"] == pytest.approx(direct, rel=1e-9, abs=1e-15), total
    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_a_base_pipeline_with_no_depot_backorders_is_empty():
    params = small().model_copy(update={"transport_time_depot_to_base": 0.0})

    tables = base_tables(params, 3, 0.0, 0.0)

    for table in tables.values():
        assert table["p"].tolist() == [1.0] + [0.0] * 4
        assert (table["expected_backorders"] == 0).all() and (table["backorder_prob"] == 0).all()


def test_postcheck_records_pipelines_below_the_smallest_double_and_flags_those_the_decimals_lost():
    params = small().model_copy(update={"transport_time_depot_to_base": 0.0})
    table = analytic_efficient_curve(params)
    table.loc[6, "depot_expected_backorders"] = 0.0

    (in_range, check) = postcheck(params, table)
    (raised,) = postcheck(params, table, raised_precision=True)

    # raised precision would not resolve it: its recursions lose those digits first
    assert (in_range.level, check.level, check.suggests_raised_precision) == ("info", "info", False)
    assert check.finding.startswith("depot_expected_backorders is not above zero in 1 of 8 rows")
    assert "below the smallest positive double" in check.decision
    assert (raised.finding, raised.level) == (check.finding, "warning")
    assert "Computed without raised precision" in raised.decision


def test_a_depot_stock_far_past_its_pipeline_leaves_no_warning():
    # the depot's backorders fall below the smallest double; with numpy's warnings as errors
    params = small(cost_cap=170.0).model_copy(
        update={
            "bases": [Base(base_name="a", arrival_rate=0.1), Base(base_name="b", arrival_rate=0.05)],
            "mean_repair_time": 1.0,
            "transport_time_base_to_depot": 0.0,
            "transport_time_depot_to_base": 0.0,
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = analytic_efficient_curve(params)

    assert (table["depot_expected_backorders"] == 0).any()
    assert all(check.level == "info" for check in postcheck(params, table))


def test_a_small_pipeline_keeps_its_relative_precision_where_the_ratio_is_next_to_one():
    # V - 1 recovered from V = variance / mean had lost its digits: 2e-10 of the last row
    params = small(cost_cap=13.0).model_copy(
        update={
            "bases": [Base(base_name=f"b{i}", arrival_rate=rate) for i, rate in enumerate([0.336, 0.0151, 0.0764])],
            "mean_repair_time": 0.2587,
            "transport_time_base_to_depot": 0.0,
            "transport_time_depot_to_base": 6.2e-6,
        }
    )

    doubles = analytic_efficient_curve(params)["expected_backorders"].tolist()
    raised = analytic_efficient_curve(params, raised_precision=True)["expected_backorders"].tolist()

    assert doubles == pytest.approx(raised, rel=1e-13, abs=0)


def test_raised_precision_agrees_with_doubles_at_a_deep_depot_stock():
    # V - 1 falls to about 1e-60 there, where 1 + (V - 1) holds none of it
    params = small(cost_cap=50.0).model_copy(
        update={
            "bases": [Base(base_name="a", arrival_rate=1.0)],
            "mean_repair_time": 1.0,
            "transport_time_base_to_depot": 0.0,
            "transport_time_depot_to_base": 2.0,
        }
    )

    for depot_stock in (3, 25, 39):
        doubles = fixed_depot_solutions(params, depot_stock)["expected_backorders"].to_numpy()
        raised = fixed_depot_solutions(params, depot_stock, raised_precision=True)["expected_backorders"].to_numpy()
        # beyond about 1e-30 the decimals' recursions lose their digits
        assert raised == pytest.approx(doubles, rel=1e-12, abs=1e-40)


def test_rates_whose_sum_is_beyond_a_double_are_refused_by_name_and_never_run():
    params = small(cost_cap=4.0).model_copy(
        update={"bases": [Base(base_name=name, arrival_rate=1.7e308) for name in ("a", "b")], "mean_repair_time": 1e-300}
    )

    assert table_rows(params) == 5 and work(params) == math.inf
    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, inf"):
        precompute(None, params)
    # one base's own mean still finite
    rates = [1.7e308, 8.5e307, 5.67e307]
    mixed = small(cost_cap=4.0).model_copy(
        update={"bases": [Base(base_name=f"b{i}", arrival_rate=rate) for i, rate in enumerate(rates)], "number_of_systems": 5}
    )
    assert work(mixed) == math.inf


def test_work_of_a_few_spares_far_below_a_large_pipeline_is_the_tables_rows():
    # no row reads the right tail there: counted, it was 200 to 10,000 times the run
    params = small(cost_cap=3.0).model_copy(update={"bases": [Base(base_name="a", arrival_rate=1.0)], "number_of_systems": 10})

    assert work(params.model_copy(update={"mean_repair_time": 1e8})) < 1.5 * work(params)


def raw(**settings) -> DepotMultiBaseSingleLRURawInput:
    return DepotMultiBaseSingleLRURawInput(
        items=[ItemRawInput(item_name="pump", unit_price=100.0, mean_repair_time=240.0, mean_repair_time_unit="hour")],
        bases=[
            BaseRawInput(base_name="north", arrival_rate=7.0, arrival_rate_time_unit="week"),
            BaseRawInput(base_name="south", number_of_systems=10, operating_hours_per_system=6.0, mtbr_hours=120.0),
        ],
        **{"transport_time_base_to_depot": 1.0, "transport_time_depot_to_base": 36.0}
        | {"transport_time_depot_to_base_unit": "hour"}
        | settings,
    )


def test_resolve_converts_every_time_to_days_and_derives_the_defaults():
    params = resolve(raw())

    assert [base.arrival_rate for base in params.bases] == pytest.approx([1.0, 0.5])
    assert params.mean_repair_time == pytest.approx(10.0)
    assert params.transport_time_base_to_depot == 1.0
    assert params.transport_time_depot_to_base == pytest.approx(1.5)
    assert params.approximation == "vari-metric"
    # 1.5 units a day over 12.5 days of transport and repair
    assert params.cost_cap == pytest.approx(100.0 * math.ceil(18.75 + 10 * math.sqrt(18.75) + 10))
    # north gives no fleet size
    assert params.number_of_systems is None
    assert resolve(raw(number_of_systems=20)).number_of_systems == 20


def test_number_of_systems_defaults_to_the_bases_fleets_added_up():
    given = raw()
    given.bases[0] = BaseRawInput(base_name="north", number_of_systems=30, mtbr_calendar_time=30.0)

    assert resolve(given).number_of_systems == 40


def test_approximation_is_read_in_any_letter_case():
    assert resolve(raw(approximation=" METRIC ")).approximation == "metric"
    assert resolve(raw(approximation="Vari-Metric")).approximation == "vari-metric"
    with pytest.raises(ValidationError):
        raw(approximation="poisson")


@pytest.mark.parametrize(("names", "kind"), [(["north", "north"], "repeated_base_name"), (["depot"], "reserved_base_name")])
def test_base_names_must_differ_and_not_be_the_depots(names, kind):
    with pytest.raises(ValidationError) as caught:
        DepotMultiBaseSingleLRURawInput(
            items=raw().items,
            bases=[BaseRawInput(base_name=name, arrival_rate=1.0) for name in names],
            transport_time_base_to_depot=1.0,
            transport_time_depot_to_base=1.0,
        )

    assert [error["type"] for error in caught.value.errors()] == [kind]


def test_a_base_rate_that_rounds_to_zero_is_refused_at_the_base():
    given = raw()
    given.bases[1] = BaseRawInput(
        base_name="south", number_of_systems=10, operating_hours_per_system=1e-300, mtbr_hours=1e308
    )

    with pytest.raises(ValidationError) as caught:
        resolve(given)

    (error,) = caught.value.errors()
    assert error["loc"] == ("bases", 1, "arrival_rate")


def test_the_items_sheet_holds_exactly_one_item():
    layout = get_model("depot_multi_base_single_lru").tabular
    frames = layout.to_frames(EXAMPLE)
    frames["items"] = pd.concat([frames["items"], frames["items"].assign(item_name="valve")])

    with pytest.raises(TabularInputError) as caught:
        layout.from_frames(frames)

    assert [str(problem) for problem in caught.value.problems] == ["items: expected at most 1 rows, found 2"]


# --- least stocks ---


# a and c share a pipeline, and not their least stock
LEAST = {"depot": 2, "a": 3, "c": 1}


def three_bases(approximation: str = "vari-metric", **update) -> DepotMultiBaseSingleLRUInput:
    params = small(approximation, cost_cap=5.0)
    return params.model_copy(update={"unit_price": 2.0, "cost_cap": 10.0, "bases": [*params.bases, Base(base_name="c", arrival_rate=0.5)]} | update)


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_from_least_stocks_the_curve_is_the_best_split_of_what_is_bought_above_them(approximation, raised_precision):
    params = three_bases(approximation)
    names = ["depot", *(base.base_name for base in params.bases)]
    least = [LEAST.get(name, 0) for name in names]
    ebo = {
        (depot, base.base_name, s): direct_base_ebo(params, depot, base, s)
        for depot in range(2, 8)
        for base in params.bases
        for s in range(LEAST.get(base.base_name, 0), LEAST.get(base.base_name, 0) + 6)
    }
    best: dict[int, float] = {}
    for bought in itertools.product(range(6), repeat=4):
        if sum(bought) <= 5:
            depot, *stocks = (held + more for held, more in zip(least, bought, strict=True))
            value = sum(ebo[depot, base.base_name, s] for base, s in zip(params.bases, stocks, strict=True))
            best[sum(bought)] = min(best.get(sum(bought), math.inf), value)

    table = analytic_efficient_curve(params, raised_precision=raised_precision, least_stocks=LEAST)

    assert table.index.tolist() == [6 + bought for bought in range(6)]
    stocks = table[[f"stock_level_{name}" for name in names]]
    assert stocks.iloc[0].tolist() == least and (stocks >= least).all(axis=None)
    assert stocks.sum(axis=1).tolist() == table.index.tolist()
    assert table["cumulative_cost"].tolist() == [2.0 * bought for bought in range(6)]
    assert table["expected_backorders"].tolist() == pytest.approx([best[bought] for bought in range(6)], rel=1e-9)
    assert table["efficient"].tolist() == southwest_boundary([best[bought] for bought in range(6)])
    for _, row in table.iterrows():
        assert row["expected_backorders"] == pytest.approx(
            sum(ebo[int(row["stock_level_depot"]), name, int(row[f"stock_level_{name}"])] for name in names[1:]), rel=1e-9
        )


def test_the_floor_binds_where_the_curve_from_no_stock_holds_less():
    params = three_bases(cost_cap=30.0)
    least = {"b": 4}

    free = analytic_efficient_curve(params)
    held = analytic_efficient_curve(params.model_copy(update={"cost_cap": 22.0}), least_stocks=least)

    assert (free.loc[4:, "stock_level_b"] < 4).any()
    assert (held["stock_level_b"] >= 4).all()


@pytest.mark.parametrize("raised_precision", [False, True])
def test_availability_from_least_stocks_is_that_of_the_rows_stocks(raised_precision):
    params = small(cost_cap=4.0).model_copy(update={"number_of_systems": 3})
    # more at the depot than the cap buys
    least = {"depot": 6, "b": 1}

    table = analytic_efficient_curve(params, raised_precision=raised_precision, least_stocks=least)

    for _, row in table.iterrows():
        pmfs = [direct_base_pmf(params, int(row["stock_level_depot"]), base) for base in params.bases]
        down = direct_systems_down(pmfs, [int(row[f"stock_level_{base.base_name}"]) for base in params.bases], 3)
        assert row["availability"] == pytest.approx(1 - down / 3, rel=1e-9)
    given = systems_down(params, table, raised_precision=raised_precision)
    assert [1 - float(down) / 3 for down in given] == pytest.approx(table["availability"].tolist(), rel=1e-12)


def test_least_stocks_of_none_change_nothing_and_one_restricted_curve_starts_at_its_depots():
    params = small().model_copy(update={"number_of_systems": 3})
    zeros = {"depot": 0, "a": 0, "b": 0}
    pd.testing.assert_frame_equal(
        analytic_efficient_curve(params, least_stocks=zeros), analytic_efficient_curve(params), check_exact=True
    )
    assert work(params, least_stocks=zeros) == work(params) < work(params, least_stocks={"a": 50})

    least = {"depot": 2, "a": 1}
    curves = list(restricted_curves(params, least_stocks=least))
    assert [int(curve["stock_level_depot"].iloc[0]) for curve in curves] == list(range(2, 10))
    for depot_stock, curve in enumerate(curves, 2):
        pd.testing.assert_frame_equal(fixed_depot_solutions(params, depot_stock, least_stocks=least), curve, check_exact=True)
        assert curve["cumulative_cost"].tolist() == [float(depot_stock - 2 + k) for k in range(len(curve))]
    with pytest.raises(ValueError, match="depot_stock must be between 2 and 9"):
        fixed_depot_solutions(params, 1, least_stocks=least)
    with pytest.raises(ValueError, match="least_stocks names south"):
        analytic_efficient_curve(params, least_stocks={"south": 1})


def every_curves_table(params: DepotMultiBaseSingleLRUInput, least_stocks: dict[str, int] | None = None) -> pd.DataFrame:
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


KINDS = ["metric", "vari-metric", "no transport", "far below the mean", "least stocks", "from the means", "a few spares"]


def random_case(kind: str, rng: random.Random) -> tuple[DepotMultiBaseSingleLRUInput, dict[str, int] | None]:
    """An input of this kind, and the least stocks to start it from."""
    rates = [rng.choice([0.05, 0.3, 1.0, 10 ** rng.uniform(-2, 0.5)]) for _ in range(rng.randint(1, 6))]
    if kind == "far below the mean":
        # every spare lowers the backorders by one wherever it is, and depot stocks tie but for their rounding
        rates = [1e4 * rate for rate in rates]
    spares = rng.randint(1, 4) if kind == "a few spares" else rng.randint(15, 70)
    params = DepotMultiBaseSingleLRUInput(
        item_name="pump",
        unit_price=rng.choice([0.1, 7.0, 8500.0]),
        mean_repair_time=rng.uniform(0.5, 10),
        transport_time_base_to_depot=rng.choice([0.0, 2.0]),
        transport_time_depot_to_base=0.0 if kind == "no transport" else rng.choice([0.01, 1.0, rng.uniform(0.1, 8)]),
        bases=[Base(base_name=f"b{j}", arrival_rate=rate) for j, rate in enumerate(rates)],
        cost_cap=1.0,
        approximation=kind if kind == "metric" else "vari-metric",
        start_at_pipeline_mean=kind == "from the means",
    )
    if kind == "from the means":
        start = compute.pipeline_start(params.model_copy(update={"cost_cap": 1e9}))
        spares += sum(start.stocks["pump"].values())
    least = {name: rng.randint(0, 9) for name in ["depot", *(base.base_name for base in params.bases)]}
    return params.model_copy(update={"cost_cap": params.unit_price * spares}), least if kind == "least stocks" else None


@pytest.mark.parametrize("kind", KINDS)
def test_the_depot_stocks_left_out_change_nothing(monkeypatch, kind):
    rng = random.Random(kind)
    curves = counted(monkeypatch, "_fixed_depot_curve")
    left_out = 0
    for _ in range(12):
        params, least = random_case(kind, rng)
        curves[0] = 0
        table = analytic_efficient_curve(params, least_stocks=least)
        made, curves[0] = curves[0], 0

        pd.testing.assert_frame_equal(table, every_curves_table(params, least), check_exact=True)
        left_out += curves[0] - made
    # with no transport time from the depot the most stock there is the best, up to the last spare
    if kind != "a few spares":
        assert (left_out > 0) == (kind not in ("no transport", "far below the mean"))


def test_the_loop_over_depot_stocks_stops_early_on_the_example_and_never_far_below_the_mean(monkeypatch):
    example = resolve(EXAMPLE).model_copy(update={"number_of_systems": None})
    short = example.model_copy(
        update={
            "bases": [base.model_copy(update={"arrival_rate": 100 * base.arrival_rate}) for base in example.bases],
            "cost_cap": 40 * example.unit_price,
        }
    )
    curves = counted(monkeypatch, "_fixed_depot_curve")

    analytic_efficient_curve(example)
    assert curves[0] < 0.5 * (max_total_stock(example) + 1)

    curves[0] = 0
    analytic_efficient_curve(short)
    assert curves[0] == max_total_stock(short) + 1 == 41

    curves[0] = 0
    analytic_efficient_curve(example, raised_precision=True)
    assert curves[0] == max_total_stock(example) + 1


def test_a_loop_over_depot_stocks_that_stops_too_early_changes_the_table(monkeypatch):
    params = resolve(EXAMPLE).model_copy(update={"number_of_systems": None})
    curves = counted(monkeypatch, "_fixed_depot_curve")
    analytic_efficient_curve(params)
    sooner = curves[0] * 2 // 3
    monkeypatch.setattr(compute.FewestBackorders, "add", lambda self, *arguments: False)
    monkeypatch.setattr(compute.FewestBackorders, "settled", lambda self, depot_stock, at_least: depot_stock >= sooner)

    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(analytic_efficient_curve(params), every_curves_table(params), check_exact=True)


@pytest.mark.parametrize("kind", KINDS)
def test_no_restricted_curve_has_fewer_backorders_than_the_bases_with_the_least_wait_at_the_depot(kind):
    rng = random.Random(kind)
    for _ in range(4):
        params, least = random_case(kind, rng)
        params, least, _ = after_start(params, compute.pipeline_start(params, least))
        depot = compute._depot_backorders(params, least["depot"], raised_precision=False)
        at_least = compute._least_backorders(params, depot, least)
        assert len(at_least) == max_total_stock(params) + 1
        for curve in restricted_curves(params, least_stocks=least):
            assert (curve["expected_backorders"].to_numpy() >= at_least[: len(curve)]).all()


def test_plots_return_figures():
    table = analytic_efficient_curve(small())

    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_stock_levels_by_location(table).axes[0].get_lines()] == [
        "depot",
        "a",
        "b",
    ]


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_from_the_pipelines_means_the_curve_is_the_best_split_with_no_less_anywhere(approximation, raised_precision):
    # 3.2 units on their way to the depot or in repair, 2 and 1.2 on their way to the bases
    params = small(approximation, cost_cap=11.0).model_copy(update={"transport_time_depot_to_base": 4.0})
    ebo = {
        (depot, base.base_name, s): direct_base_ebo(params, depot, base, s)
        for depot in range(3, 9)
        for base in params.bases
        for s in range(1, 9)
    }
    best = [
        min(
            ebo[depot, "a", s] + ebo[depot, "b", total - depot - s]
            for depot in range(3, total - 2)
            for s in range(2, total - depot)
        )
        for total in range(6, 12)
    ]

    table = analytic_efficient_curve(
        params.model_copy(update={"start_at_pipeline_mean": True}), raised_precision=raised_precision
    )

    assert table.index.tolist() == list(range(6, 12)) == table["cumulative_cost"].tolist()
    assert table[["stock_level_depot", "stock_level_a", "stock_level_b"]].iloc[0].tolist() == [3, 2, 1]
    assert table["expected_backorders"].tolist() == pytest.approx(best, rel=1e-9)
    for _, row in table.iterrows():
        depot, s_a, s_b = (int(row[f"stock_level_{place}"]) for place in ("depot", "a", "b"))
        assert row["expected_backorders"] == pytest.approx(ebo[depot, "a", s_a] + ebo[depot, "b", s_b], rel=1e-9)


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> depot and base tables, the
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
        "depot_multi_base_single_lru",
        raw_input=pd.DataFrame([base.model_dump() for base in raw_input.bases]).assign(
            **raw_input.items[0].model_dump(), **raw_input.model_dump(exclude={"items", "bases"})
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
