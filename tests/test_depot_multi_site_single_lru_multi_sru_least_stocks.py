"""Model 5: the steps from least stocks or the pipelines' means, and the depot stocks left out."""

import math
import random

import pandas as pd
import pytest
from depot_multi_site_single_lru_multi_sru_cases import (
    Stock,
    all_points,
    cost_of,
    direct_depot_ebo,
    direct_ebo,
    direct_systems_down,
    on_southwest_boundary,
    small,
    stock_of,
)

from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    EXAMPLE,
    DepotMultiSiteSingleLRUMultiSRUInput,
    Site,
    analytic_efficient_curve,
    compute,
    depot_solutions,
    efficient_curve,
    postcheck,
    resolve,
    restricted_curves,
    site_curve,
    table_rows,
)
from logistics_optim.models.single_site_single_lru_multi_sru import SRU
from logistics_optim.pipeline_start import after_start, pay_for_start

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
