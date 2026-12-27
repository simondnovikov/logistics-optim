"""Model 5: the raw input, precision, and the checks made before and after the computation."""

import math
from decimal import Decimal
from functools import partial

import pandas as pd
import pytest
from depot_multi_site_single_lru_multi_sru_cases import direct_ebo, small, stock_of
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
    compute,
    depot_curves,
    depot_lru_table,
    depot_solutions,
    lru_cost,
    postcheck,
    precompute,
    resolve,
    restricted_curves,
    site_curve,
    site_tables,
    sru_solutions,
    table_rows,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    bounds as model_5_bounds,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    depot as model_5_depot,
)
from logistics_optim.models.single_site_single_lru_multi_sru import SRU
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError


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
