import math

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.models import depot_multi_site_single_lru as model_3
from logistics_optim.models.depot_multi_site_single_lru import (
    ItemRawInput,
    Site,
    SiteRawInput,
    southwest_boundary,
)
from logistics_optim.models.depot_multi_site_single_lru_lateral import (
    EXAMPLE,
    DepotMultiSiteSingleLRULateralInput,
    DepotMultiSiteSingleLRULateralRawInput,
    analytic_lateral_curve,
    basket_for_availability_targets,
    compute,
    interpolation_parameter,
    interpolation_value,
    lateral_curve,
    pooled_table,
    postcheck,
    precompute,
    resolve,
    split_expected_backorders,
    table_rows,
)
from logistics_optim.models.depot_multi_site_single_lru_lateral.plots import (
    plot_efficient_curve,
    plot_lateral_bounds,
    plot_stock_levels_by_location,
)


def poisson_ebo(mean: float, stock: int, terms: int = 400) -> float:
    return sum((k - stock) * math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1)) for k in range(stock + 1, stock + terms))


def small(lateral_transit_time: float = 2.0, cost_cap: float = 12.0) -> DepotMultiSiteSingleLRULateralInput:
    return DepotMultiSiteSingleLRULateralInput(
        unit_price=1.0,
        repair_turnaround_time=3.0,
        transit_time_site_to_depot=1.0,
        transit_time_depot_to_site=1.0,
        lateral_transit_time=lateral_transit_time,
        sites=[Site(site_name="a", demand_rate=0.5), Site(site_name="b", demand_rate=0.3)],
        cost_cap=cost_cap,
        number_of_systems=10,
    )


def test_pooled_table_is_one_site_with_the_whole_pipeline():
    params = small()

    table = pooled_table(params)

    # 0.8 a day over 1 + 3 + 1 days
    assert table["expected_backorders"].tolist() == pytest.approx([poisson_ebo(4.0, s) for s in range(13)], abs=1e-12)


def test_each_row_interpolates_between_model_3s_curve_and_the_pooled_system():
    params = small()
    upper = model_3.analytic_efficient_curve(params.as_model_3())
    lower = pooled_table(params)["expected_backorders"]
    share = 1 - math.exp(-interpolation_parameter(params) * 2.0)

    table = analytic_lateral_curve(params)

    assert table.filter(like="stock_level_").equals(upper.filter(like="stock_level_"))
    assert table["expected_backorders_without_laterals"].tolist() == upper["expected_backorders"].tolist()
    assert table["expected_backorders_pooled"].tolist() == lower.tolist()
    expected = [lo + share * (up - lo) for lo, up in zip(lower, upper["expected_backorders"], strict=True)]
    assert table["expected_backorders"].tolist() == pytest.approx(expected, rel=1e-14)
    assert table["efficient"].tolist() == southwest_boundary(
        table["cumulative_cost"].tolist(), table["expected_backorders"].tolist()
    )
    assert table["availability"].tolist() == pytest.approx((1 - table["expected_backorders"] / 10).tolist())
    assert table.columns[table.columns.get_loc("expected_backorders") + 1] == "availability"


def test_a_split_of_the_table_gives_its_row():
    params = small()
    table = analytic_lateral_curve(params)
    row = table.loc[7]

    result = split_expected_backorders(params, int(row["stock_level_depot"]), {"a": int(row["stock_level_a"]), "b": int(row["stock_level_b"])})

    assert result["expected_backorders"] == pytest.approx(row["expected_backorders"], rel=1e-12)
    assert result["expected_backorders_pooled"] == pytest.approx(row["expected_backorders_pooled"], rel=1e-12)


def test_no_lateral_transit_time_is_the_pooled_system_and_a_long_one_model_3():
    instant = analytic_lateral_curve(small(lateral_transit_time=0.0))
    long = analytic_lateral_curve(small(lateral_transit_time=1e6))

    assert interpolation_value(small(lateral_transit_time=0.0)) == 0.0
    assert instant["expected_backorders"].tolist() == instant["expected_backorders_pooled"].tolist()
    assert long["expected_backorders"].tolist() == pytest.approx(long["expected_backorders_without_laterals"].tolist())


def test_expected_backorders_rise_with_the_lateral_transit_time():
    tables = [analytic_lateral_curve(small(lateral_transit_time=t))["expected_backorders"] for t in (1.0, 2.0, 4.0)]

    assert ((tables[0] <= tables[1]) & (tables[1] <= tables[2])).all()
    assert (tables[0] < tables[2]).any()


def test_the_example_needs_stock_everywhere_for_the_lowest_target_and_is_within_the_fitted_range():
    params = resolve(EXAMPLE)
    table = analytic_lateral_curve(params)

    lowest = basket_for_availability_targets(table, [0.8]).iloc[0]
    checks = precompute(EXAMPLE, params)

    assert (lowest.filter(like="stock_level_") > 0).all()
    assert [check for check in checks if check.level == "warning"] == []
    assert checks[-1].finding == "Every input is within the range the source's interpolation was fitted on."


def test_availability_baskets_are_the_cheapest_rows_meeting_each_target():
    table = analytic_lateral_curve(small())

    baskets = basket_for_availability_targets(table, [0.8, 0.95])

    for target, basket in baskets.iterrows():
        meeting = table.index[table["availability"] >= target]
        assert basket["total_stock"] == meeting[0]
        assert basket["achieved_availability"] >= target


def test_postcheck_warns_where_availability_is_below_zero():
    # 4 units expected in the pipelines at no stock, against 2 systems
    params = small().model_copy(update={"number_of_systems": 2})
    table = analytic_lateral_curve(params)

    checks = postcheck(params, table)

    assert [check.level for check in checks] == ["info", "warning"]
    assert checks[0].finding == "Every value but availability is within its valid range."
    assert checks[1].finding.startswith("availability is below 0 in ")


def test_without_a_fleet_size_there_is_no_availability_column():
    assert "availability" not in analytic_lateral_curve(small().model_copy(update={"number_of_systems": None}))


def test_raised_precision_agrees_with_doubles():
    params = small()

    doubles = analytic_lateral_curve(params)
    raised = analytic_lateral_curve(params, raised_precision=True)

    assert raised["expected_backorders"].dtype == float
    assert raised["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-13)
    assert [check.level for check in postcheck(params, raised, raised_precision=True)] == ["info"]


def test_a_large_pooled_pipeline_is_computed_in_doubles_as_at_raised_precision():
    # 1,300 a day over 1 + 3 + 1 days: a pooled mean of 6,500, where exp(-mean) is below the range of a double
    params = small(cost_cap=3.0).model_copy(
        update={"sites": [Site(site_name="a", demand_rate=812.5), Site(site_name="b", demand_rate=487.5)]}
    )

    checks = [check for check in precompute(None, params) if check.item != "interpolation"]
    table = analytic_lateral_curve(params)
    raised = analytic_lateral_curve(params, raised_precision=True)

    assert all(check.level == "info" for check in checks)
    assert table.loc[0, "expected_backorders"] == pytest.approx(6500.0)
    assert table["expected_backorders"].tolist() == pytest.approx(raised["expected_backorders"].tolist(), rel=1e-14)


def test_inputs_outside_the_fitted_range_are_warned_about_one_by_one():
    params = small(lateral_transit_time=12.0)

    warnings = [check for check in precompute(None, params) if check.level == "warning"]

    findings = [check.finding for check in warnings]
    assert all(check.item == "interpolation" for check in warnings)
    assert [finding.split(",")[0] for finding in findings] == [
        "The order and shipping time S (transit_time_depot_to_site)",
        "The depot repair and transit time R (transit_time_site_to_depot + repair_turnaround_time)",
        "The lateral transit time T",
        "The lateral transit time T",
    ]
    assert "longer than the order and shipping time S" in findings[-1]


def within_fitted_range(**update) -> DepotMultiSiteSingleLRULateralInput:
    """Ten like sites, every input within the range the interpolation was fitted on."""
    return DepotMultiSiteSingleLRULateralInput(
        unit_price=1.0,
        repair_turnaround_time=40.0,
        transit_time_site_to_depot=2.0,
        transit_time_depot_to_site=10.0,
        lateral_transit_time=3.0,
        sites=[Site(site_name=f"b{i}", demand_rate=0.2) for i in range(10)],
        cost_cap=1.0,
    ).model_copy(update=update)


def test_an_input_within_the_fitted_range_is_recorded_so():
    checks = [check for check in precompute(None, within_fitted_range()) if check.item == "interpolation"]

    assert [(check.level, check.finding) for check in checks] == [
        ("info", "Every input is within the range the source's interpolation was fitted on.")
    ]


def test_with_no_lateral_transit_time_the_fit_does_not_enter_and_nothing_is_warned():
    params = small(lateral_transit_time=0.0)

    checks = precompute(None, params)

    assert [check for check in checks if check.level == "warning"] == []
    assert "F = 0" in checks[-2].finding


@pytest.mark.parametrize(("update", "kind"), [({"sites": 25}, "number of sites"), ({"rates": (0.1, 0.5)}, "largest site")])
def test_many_sites_or_unlike_ones_are_outside_the_fitted_range(update, kind):
    if "sites" in update:
        params = within_fitted_range(sites=[Site(site_name=f"b{i}", demand_rate=0.2) for i in range(update["sites"])])
    else:
        params = within_fitted_range(sites=[Site(site_name=f"b{i}", demand_rate=r) for i, r in enumerate(update["rates"])])

    (warning,) = [check for check in precompute(None, params) if check.level == "warning"]

    assert warning.finding.startswith(f"The {kind}")


@pytest.mark.parametrize("function", [analytic_lateral_curve, lambda params: precompute(None, params)])
def test_no_order_and_shipping_time_is_refused_before_anything_is_computed(monkeypatch, function):
    def computed(*args, **kwargs):
        raise AssertionError("a table was computed")

    monkeypatch.setattr(compute, "backorder_table", computed)
    monkeypatch.setattr(model_3.compute, "backorder_columns", computed)

    with pytest.raises(ValueError, match="interpolation is not defined at an order and shipping time"):
        function(small().model_copy(update={"transit_time_depot_to_site": 0.0}))


def test_no_order_and_shipping_time_with_no_lateral_transit_time_is_the_pooled_system():
    params = small(lateral_transit_time=0.0).model_copy(update={"transit_time_depot_to_site": 0.0})

    table = analytic_lateral_curve(params)

    assert table["expected_backorders"].tolist() == table["expected_backorders_pooled"].tolist()


def test_interpolation_parameter_is_the_regression_computed_directly():
    params = within_fitted_range()
    values = {"order_and_shipping_time": 10.0, "depot_repair_and_transit_time": 42.0, "site_demand": 0.2}

    direct = compute.REGRESSION_CONSTANT
    for name, (scale, power) in compute.REGRESSION_TERMS.items():
        direct *= (values[name] / scale) ** power

    assert interpolation_parameter(params) == pytest.approx(direct, rel=1e-13)
    assert interpolation_value(params) == pytest.approx(1 - math.exp(-direct * 3.0), rel=1e-13)


def test_a_tiny_order_and_shipping_time_leaves_the_whole_gap():
    params = small().model_copy(update={"transit_time_depot_to_site": 1e-320})

    assert interpolation_parameter(params) > 1e150
    assert interpolation_value(params) == 1.0


def test_a_pooled_pipeline_beyond_the_decimals_is_refused_by_name_only_at_raised_precision():
    # beyond 1e49: the pooled system's 0.8 * 1.5e49, with site a's 0.5 * 1.5e49 still within
    params = small().model_copy(update={"repair_turnaround_time": 1.0, "transit_time_site_to_depot": 0.0})
    at_the_depot = params.model_copy(update={"repair_turnaround_time": 1e50})
    pooled = params.model_copy(update={"transit_time_depot_to_site": 1.5e49})
    precompute(None, at_the_depot)
    precompute(None, pooled)

    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline"):
        precompute(None, at_the_depot, raised_precision=True)
    with pytest.raises(ValueError, match="pooled system: the mean number of units in its pipeline"):
        precompute(None, pooled, raised_precision=True)


@pytest.mark.parametrize("bounds_reversed", [False, True])
def test_postcheck_records_the_rows_whose_pipelines_were_taken_as_empty(bounds_reversed):
    params = small(lateral_transit_time=0.0).model_copy(update={"transit_time_depot_to_site": 0.0})
    table = analytic_lateral_curve(params)
    table.loc[8, "depot_expected_backorders"] = 0.0
    if bounds_reversed:
        table.loc[3, "expected_backorders_pooled"] = table.loc[3, "expected_backorders_without_laterals"] * 1.01

    checks = postcheck(params, table)

    (empty,) = [check for check in checks if "taken as empty" in check.finding]
    assert empty.level == "info" and not empty.suggests_raised_precision
    in_range = [check for check in checks if check.finding.startswith("Every value")]
    assert len(in_range) == (0 if bounds_reversed else 1)


def test_postcheck_flags_a_lower_bound_above_the_upper_one():
    params = small()
    table = analytic_lateral_curve(params)
    table.loc[3, "expected_backorders_pooled"] = table.loc[3, "expected_backorders_without_laterals"] + 0.01

    (check,) = postcheck(params, table)

    assert check.level == "warning"
    assert check.finding.startswith(
        "expected_backorders_pooled is above expected_backorders_without_laterals in 1 of 13 rows, the first at total stock 3"
    )
    assert not check.suggests_raised_precision


def test_at_no_lateral_transit_time_a_reversal_keeps_the_pooled_answer():
    # a short order and shipping time, where VARI-METRIC comes out below the pooled system
    params = DepotMultiSiteSingleLRULateralInput(
        unit_price=1.0,
        repair_turnaround_time=20.0,
        transit_time_site_to_depot=0.0,
        transit_time_depot_to_site=0.01,
        lateral_transit_time=0.0,
        sites=[Site(site_name="a", demand_rate=0.5), Site(site_name="b", demand_rate=0.5)],
        cost_cap=40.0,
    )
    table = analytic_lateral_curve(params)

    (reversal,) = [check for check in postcheck(params, table) if "above expected_backorders_without" in check.finding]

    assert "expected_backorders_pooled, the model's answer" in reversal.decision
    assert "read expected_backorders_without_laterals" not in reversal.decision
    assert "read expected_backorders_without_laterals" in postcheck(
        params.model_copy(update={"lateral_transit_time": 0.005}), table
    )[-1].decision


def test_postcheck_takes_the_bounds_equal_at_no_stock_up_to_rounding():
    params = small()
    table = analytic_lateral_curve(params)
    table.loc[0, "expected_backorders_pooled"] = math.nextafter(table.loc[0, "expected_backorders_without_laterals"], 99)

    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_postcheck_flags_model_3s_findings_on_the_upper_bound_and_suggests_raised_precision():
    params = small()
    table = analytic_lateral_curve(params)
    table.loc[12, ["expected_backorders_without_laterals", "expected_backorders", "expected_backorders_pooled"]] = -1e-15

    checks = postcheck(params, table)

    assert [check.finding.split(" is outside its valid range (at least 0) in 1 of 13")[0] for check in checks] == [
        "expected_backorders_without_laterals",
        "expected_backorders",
        "expected_backorders_pooled",
    ]
    assert all(check.suggests_raised_precision for check in checks)


def test_lateral_curve_takes_tables_not_the_schema():
    curve = pd.DataFrame(
        {"cumulative_cost": [0.0, 1.0, 2.0], "expected_backorders": [3.0, 2.0, 1.5], "efficient": True},
        index=pd.RangeIndex(3, name="total_stock"),
    )
    pooled = pd.DataFrame({"expected_backorders": [3.0, 1.0, 0.5]}, index=pd.RangeIndex(3, name="stock_level"))

    table = lateral_curve(curve, pooled, 0.5)

    assert table["expected_backorders"].tolist() == [3.0, 1.5, 1.0]
    assert table.columns.tolist() == [
        "cumulative_cost",
        "expected_backorders",
        "expected_backorders_without_laterals",
        "expected_backorders_pooled",
        "efficient",
    ]


def test_one_site_is_refused_since_nothing_can_be_sent_between_sites():
    with pytest.raises(ValidationError):
        small().model_validate(small().model_dump() | {"sites": [{"site_name": "a", "demand_rate": 0.5}]})
    with pytest.raises(ValidationError):
        raw(sites=raw().sites[:1])


@pytest.mark.parametrize("name", ["depot", "pooled system"])
def test_a_site_may_not_take_a_reserved_name(name):
    sites = [{"site_name": name, "demand_rate": 0.5}, {"site_name": "b", "demand_rate": 0.3}]
    with pytest.raises(ValidationError):
        small().model_validate(small().model_dump() | {"sites": sites})
    with pytest.raises(ValidationError) as caught:
        raw(sites=[SiteRawInput(site_name=name, demand_rate=1.0), *raw().sites[1:]])

    assert [error["type"] for error in caught.value.errors()] == ["reserved_site_name"]


def raw(**settings) -> DepotMultiSiteSingleLRULateralRawInput:
    return DepotMultiSiteSingleLRULateralRawInput(
        **{
            "items": [ItemRawInput(item_name="pump", unit_price=100.0, repair_turnaround_time=240.0, repair_turnaround_time_unit="hour")],
            "sites": [
                SiteRawInput(site_name="north", demand_rate=7.0, demand_rate_time_unit="week"),
                SiteRawInput(site_name="south", number_of_systems=10, operating_hours_per_system=6.0, mtbr_hours=120.0),
            ],
            "transit_time_site_to_depot": 1.0,
            "transit_time_depot_to_site": 36.0,
            "transit_time_depot_to_site_unit": "hour",
            "lateral_transit_time": 12.0,
            "lateral_transit_time_unit": "hour",
        }
        | settings
    )


def test_resolve_is_model_3s_with_the_lateral_transit_time_in_days():
    params = resolve(raw())

    assert params.as_model_3() == model_3.resolve(raw().as_model_3())
    assert params.lateral_transit_time == pytest.approx(0.5)
    assert params.as_model_3().approximation == "vari-metric"


def test_table_rows_are_model_3s():
    params = small()

    assert table_rows(params) == len(analytic_lateral_curve(params)) == 13


def test_plots_return_figures():
    table = analytic_lateral_curve(small())

    assert [line.get_label() for line in plot_lateral_bounds(table).axes[0].get_lines()] == [
        "without laterals (upper bound)",
        "with lateral supply",
        "pooled system (lower bound)",
    ]
    assert plot_efficient_curve(table).axes
    assert plot_stock_levels_by_location(table).axes


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_no_split_with_no_less_anywhere_has_fewer_backorders(raised_precision):
    # 3.2 units on their way to the depot or in repair, 2 and 1.2 on their way to the sites
    params = small(cost_cap=11.0).model_copy(update={"transit_time_depot_to_site": 4.0})

    table = analytic_lateral_curve(
        params.model_copy(update={"start_at_pipeline_mean": True}), raised_precision=raised_precision
    )

    assert table.index.tolist() == list(range(6, 12)) == table["cumulative_cost"].tolist()
    assert table[["stock_level_depot", "stock_level_a", "stock_level_b"]].iloc[0].tolist() == [3, 2, 1]
    for total, row in table.iterrows():
        splits = {
            (depot, s): split_expected_backorders(params, depot, {"a": s, "b": total - depot - s})
            for depot in range(3, total - 2)
            for s in range(2, total - depot)
        }
        own = splits[int(row["stock_level_depot"]), int(row["stock_level_a"])]
        for column in ("expected_backorders", "expected_backorders_without_laterals", "expected_backorders_pooled"):
            assert row[column] == pytest.approx(own[column], rel=1e-9)
        assert row["expected_backorders"] <= min(split["expected_backorders"] for split in splits.values()) * (1 + 1e-9)


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> Model 3's curve, the pooled
    system and the interpolation -> outputs, written to real files for hand
    inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    table = analytic_lateral_curve(params)
    baskets = basket_for_availability_targets(
        table, availability_targets=[0.80, 0.90, 0.95]
    )
    checks = pd.DataFrame([vars(check) for check in [*precompute(raw_input, params), *postcheck(params, table)]])

    output_dir = write_end_to_end_outputs(
        "depot_multi_site_single_lru_lateral",
        raw_input=pd.DataFrame([site.model_dump() for site in raw_input.sites]).assign(
            **raw_input.items[0].model_dump(), **raw_input.model_dump(exclude={"items", "sites"})
        ),
        sheets={
            "lateral_curve": table,
            "availability_targets": baskets,
            "pooled": pooled_table(params),
            "checks": checks,
        },
        figures={
            "lateral_bounds": plot_lateral_bounds(table),
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_location": plot_stock_levels_by_location(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "lateral_bounds.png", "efficient_curve.png", "stock_levels_by_location.png"):
        assert (output_dir / name).exists()
