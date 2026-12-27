"""Model 3: the curve from least stocks or the pipelines' means, and the depot stocks it leaves out."""

import itertools
import math
import random

import pandas as pd
import pytest
from depot_multi_site_single_lru_cases import (
    direct_site_ebo,
    direct_site_pmf,
    direct_systems_down,
    small,
    southwest_boundary,
)

from logistics_optim.models.depot_multi_site_single_lru import (
    EXAMPLE,
    DepotMultiSiteSingleLRUInput,
    Site,
    analytic_efficient_curve,
    compute,
    efficient_curve,
    fixed_depot_solutions,
    max_total_stock,
    resolve,
    restricted_curves,
    systems_down,
    work,
)
from logistics_optim.pipeline_start import after_start, pay_for_start

# --- least stocks ---


# a and c share a pipeline, and not their least stock
LEAST = {"depot": 2, "a": 3, "c": 1}


def three_sites(approximation: str = "vari-metric", **update) -> DepotMultiSiteSingleLRUInput:
    params = small(approximation, cost_cap=5.0)
    return params.model_copy(update={"unit_price": 2.0, "cost_cap": 10.0, "sites": [*params.sites, Site(site_name="c", demand_rate=0.5)]} | update)


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_from_least_stocks_the_curve_is_the_best_split_of_what_is_bought_above_them(approximation, raised_precision):
    params = three_sites(approximation)
    names = ["depot", *(site.site_name for site in params.sites)]
    least = [LEAST.get(name, 0) for name in names]
    ebo = {
        (depot, site.site_name, s): direct_site_ebo(params, depot, site, s)
        for depot in range(2, 8)
        for site in params.sites
        for s in range(LEAST.get(site.site_name, 0), LEAST.get(site.site_name, 0) + 6)
    }
    best: dict[int, float] = {}
    for bought in itertools.product(range(6), repeat=4):
        if sum(bought) <= 5:
            depot, *stocks = (held + more for held, more in zip(least, bought, strict=True))
            value = sum(ebo[depot, site.site_name, s] for site, s in zip(params.sites, stocks, strict=True))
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
    params = three_sites(cost_cap=30.0)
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
        pmfs = [direct_site_pmf(params, int(row["stock_level_depot"]), site) for site in params.sites]
        down = direct_systems_down(pmfs, [int(row[f"stock_level_{site.site_name}"]) for site in params.sites], 3)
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


def every_curves_table(params: DepotMultiSiteSingleLRUInput, least_stocks: dict[str, int] | None = None) -> pd.DataFrame:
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


KINDS = ["metric", "vari-metric", "no transit", "far below the mean", "least stocks", "from the means", "a few spares"]


def random_case(kind: str, rng: random.Random) -> tuple[DepotMultiSiteSingleLRUInput, dict[str, int] | None]:
    """An input of this kind, and the least stocks to start it from."""
    rates = [rng.choice([0.05, 0.3, 1.0, 10 ** rng.uniform(-2, 0.5)]) for _ in range(rng.randint(1, 6))]
    if kind == "far below the mean":
        # every spare lowers the backorders by one wherever it is, and depot stocks tie but for their rounding
        rates = [1e4 * rate for rate in rates]
    spares = rng.randint(1, 4) if kind == "a few spares" else rng.randint(15, 70)
    params = DepotMultiSiteSingleLRUInput(
        item_name="pump",
        unit_price=rng.choice([0.1, 7.0, 8500.0]),
        repair_turnaround_time=rng.uniform(0.5, 10),
        transit_time_site_to_depot=rng.choice([0.0, 2.0]),
        transit_time_depot_to_site=0.0 if kind == "no transit" else rng.choice([0.01, 1.0, rng.uniform(0.1, 8)]),
        sites=[Site(site_name=f"b{j}", demand_rate=rate) for j, rate in enumerate(rates)],
        cost_cap=1.0,
        approximation=kind if kind == "metric" else "vari-metric",
        start_at_pipeline_mean=kind == "from the means",
    )
    if kind == "from the means":
        start = compute.pipeline_start(params.model_copy(update={"cost_cap": 1e9}))
        spares += sum(start.stocks["pump"].values())
    least = {name: rng.randint(0, 9) for name in ["depot", *(site.site_name for site in params.sites)]}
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
    # with no transit time from the depot the most stock there is the best, up to the last spare
    if kind != "a few spares":
        assert (left_out > 0) == (kind not in ("no transit", "far below the mean"))


def test_the_loop_over_depot_stocks_stops_early_on_the_example_and_never_far_below_the_mean(monkeypatch):
    example = resolve(EXAMPLE).model_copy(update={"number_of_systems": None})
    short = example.model_copy(
        update={
            "sites": [site.model_copy(update={"demand_rate": 100 * site.demand_rate}) for site in example.sites],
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
def test_no_restricted_curve_has_fewer_backorders_than_the_sites_with_the_least_wait_at_the_depot(kind):
    rng = random.Random(kind)
    for _ in range(4):
        params, least = random_case(kind, rng)
        params, least, _ = after_start(params, compute.pipeline_start(params, least))
        depot = compute._depot_backorders(params, least["depot"], raised_precision=False)
        at_least = compute._least_backorders(params, depot, least)
        assert len(at_least) == max_total_stock(params) + 1
        for curve in restricted_curves(params, least_stocks=least):
            assert (curve["expected_backorders"].to_numpy() >= at_least[: len(curve)]).all()


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_from_the_pipelines_means_the_curve_is_the_best_split_with_no_less_anywhere(approximation, raised_precision):
    # 3.2 units on their way to the depot or in repair, 2 and 1.2 on their way to the sites
    params = small(approximation, cost_cap=11.0).model_copy(update={"transit_time_depot_to_site": 4.0})
    ebo = {
        (depot, site.site_name, s): direct_site_ebo(params, depot, site, s)
        for depot in range(3, 9)
        for site in params.sites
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
