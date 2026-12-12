import math

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.models import depot_multi_base_single_lru as model_3
from logistics_optim.models.depot_multi_base_single_lru import (
    Base,
    BaseRawInput,
    ItemRawInput,
    southwest_boundary,
)
from logistics_optim.models.depot_multi_base_single_lru_lateral import (
    EXAMPLE,
    DepotMultiBaseSingleLRULateralInput,
    DepotMultiBaseSingleLRULateralRawInput,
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
from logistics_optim.models.depot_multi_base_single_lru_lateral.plots import (
    plot_efficient_curve,
    plot_lateral_bounds,
    plot_stock_levels_by_location,
)

# Sherbrooke 1988, Table 4-2 (pp. 9-16): the 40 depot-reparable cases.
# Scenario: the bases as (count, daily demand rate), the order and ship time
# S and the depot repair time R in days, and the value of A the table gives.
SCENARIOS = {
    1: ([(5, 0.88)], 8, 30, 0.457),
    2: ([(20, 0.22)], 8, 30, 0.279),
    3: ([(10, 0.22)], 8, 30, 0.279),
    4: ([(5, 0.22)], 30, 120, 0.123),
    5: ([(10, 0.22)], 16, 30, 0.199),
    6: ([(10, 0.22)], 8, 60, 0.255),
    7: ([(2, 0.22)], 8, 30, 0.279),
    8: ([(5, 0.22)], 8, 30, 0.279),
    9: ([(5, 0.22)], 16, 120, 0.167),
    10: ([(5, 0.055)], 8, 30, 0.170),
    11: ([(5, 0.22), (5, 0.11)], 8, 30, 0.252),
    12: ([(5, 0.055)], 16, 60, 0.111),
    13: ([(2, 0.44), (2, 0.11)], 8, 30, 0.302),
    14: ([(5, 0.44), (10, 0.11)], 16, 120, 0.167),
}
# Case: depot stock, base stock per kind of base, lateral supply time T,
# then the table's minimum, maximum and estimated EBO, and the simulated
# mean with its 95% confidence limits. Case 6.3's simulated mean is printed
# as 0.114, outside its own confidence limits; its interpolation value F,
# "true" A, percent and absolute error all give 0.104.
CASES = {
    "1.1": (120, (8,), 2, 9.504, 11.659, 10.795, 10.824, 10.464, 11.184),
    "1.2": (125, (11,), 2, 1.137, 2.931, 2.211, 2.217, 2.077, 2.357),
    "1.3": (135, (13,), 2, 0.031, 0.377, 0.238, 0.237, 0.210, 0.264),
    "1.4": (135, (13,), 4, 0.031, 0.377, 0.321, 0.306, 0.283, 0.329),
    "2.1": (120, (4,), 2, 0.031, 3.427, 1.483, 1.404, 1.364, 1.444),
    "3.1": (60, (4,), 1, 0.156, 2.013, 0.608, 0.598, 0.554, 0.642),
    "3.2": (60, (4,), 2, 0.156, 2.013, 0.950, 0.934, 0.894, 0.974),
    "3.3": (60, (4,), 4, 0.156, 2.013, 1.404, 1.421, 1.355, 1.487),
    "3.4": (70, (5,), 2, 0.001, 0.234, 0.100, 0.100, 0.095, 0.105),
    "4.1": (125, (11,), 4, 0.808, 2.342, 1.404, 1.423, 1.243, 1.603),
    "5.1": (64, (4,), 2, 2.782, 7.798, 4.431, 4.560, 4.358, 4.762),
    "5.2": (64, (4,), 4, 2.782, 7.798, 5.537, 5.746, 5.535, 5.955),
    "5.3": (60, (5,), 4, 1.095, 5.341, 3.427, 3.460, 3.350, 3.570),
    "5.4": (60, (6,), 2, 0.142, 2.781, 1.009, 0.926, 0.887, 0.965),
    "5.5": (60, (6,), 4, 0.142, 2.781, 1.591, 1.570, 1.500, 1.640),
    "5.6": (70, (7,), 2, 0.001, 0.595, 0.196, 0.168, 0.159, 0.177),
    "5.7": (70, (7,), 4, 0.001, 0.595, 0.327, 0.311, 0.291, 0.331),
    "6.1": (120, (2,), 2, 11.069, 13.461, 12.026, 12.020, 11.670, 12.370),
    "6.2": (130, (4,), 4, 0.269, 1.820, 1.262, 1.240, 1.165, 1.315),
    "6.3": (140, (5,), 2, 0.002, 0.258, 0.105, 0.104, 0.091, 0.117),
    "6.4": (140, (5,), 4, 0.002, 0.258, 0.166, 0.159, 0.140, 0.178),
    "7.1": (12, (4,), 2, 0.521, 0.758, 0.623, 0.624, 0.589, 0.659),
    "8.1": (25, (1,), 2, 11.863, 12.218, 12.015, 12.066, 11.888, 12.244),
    "8.2": (30, (2,), 2, 3.556, 4.893, 4.128, 4.160, 4.060, 4.260),
    "8.3": (30, (2,), 8, 3.556, 4.893, 4.750, 4.760, 4.600, 4.860),
    "8.4": (30, (3,), 2, 1.313, 2.599, 1.863, 1.838, 1.708, 1.968),
    "8.5": (30, (3,), 8, 1.313, 2.599, 2.461, 2.360, 2.230, 2.490),
    "8.6": (30, (4,), 2, 0.349, 1.267, 0.742, 0.724, 0.684, 0.764),
    "9.1": (130, (6,), 4, 1.381, 2.648, 1.999, 2.050, 1.858, 2.242),
    "9.2": (135, (9,), 2, 0.033, 0.216, 0.085, 0.090, 0.061, 0.119),
    "10.1": (10, (1,), 2, 0.147, 0.668, 0.297, 0.291, 0.265, 0.317),
    "11.1": (45, (2, 1), 2, 4.665, 7.351, 5.728, 5.800, 5.660, 5.940),
    "11.2": (50, (4, 2), 2, 0.054, 1.213, 0.513, 0.507, 0.487, 0.527),
    "11.3": (50, (5, 3), 2, 0.001, 0.375, 0.149, 0.155, 0.149, 0.161),
    "12.1": (15, (2,), 2, 0.496, 1.341, 0.665, 0.651, 0.578, 0.724),
    "13.1": (24, (5, 1), 2, 6.408, 7.089, 6.717, 6.690, 6.550, 6.830),
    "13.2": (30, (6, 1), 2, 1.644, 2.656, 2.103, 2.080, 2.000, 2.160),
    "13.3": (34, (7, 2), 2, 0.187, 0.654, 0.399, 0.398, 0.370, 0.426),
    "13.4": (34, (7, 2), 4, 0.187, 0.654, 0.515, 0.526, 0.497, 0.555),
    "14.1": (395, (11, 3), 4, 0.696, 4.504, 2.552, 2.740, 2.416, 3.064),
}


def scenario_input(scenario: int, lateral_supply_time: float = 2.0) -> DepotMultiBaseSingleLRULateralInput:
    """The source's scenario: its depot repair time R is all repair (no
    transport to the depot), its order and ship time S the depot to a base."""
    kinds, order_and_ship, repair, _ = SCENARIOS[scenario]
    rates = [rate for count, rate in kinds for _ in range(count)]
    return DepotMultiBaseSingleLRULateralInput(
        unit_cost=1.0,
        mean_repair_time=repair,
        transport_time_base_to_depot=0.0,
        transport_time_depot_to_base=order_and_ship,
        lateral_supply_time=lateral_supply_time,
        bases=[Base(base_name=f"b{i}", arrival_rate=rate) for i, rate in enumerate(rates)],
        cost_cap=1.0,
    )


def case_split(name: str) -> tuple[DepotMultiBaseSingleLRULateralInput, int, dict[str, int]]:
    depot_stock, stocks, lateral, *_ = CASES[name]
    kinds = SCENARIOS[int(name.split(".")[0])][0]
    per_base = [stock for (count, _), stock in zip(kinds, stocks, strict=True) for _ in range(count)]
    return scenario_input(int(name.split(".")[0]), lateral), depot_stock, {f"b{i}": s for i, s in enumerate(per_base)}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_interpolation_parameter_is_the_sources_for_every_scenario(scenario):
    # Table 4-2, the heading of each scenario: "Value of A from regression", to 3 decimals
    assert interpolation_parameter(scenario_input(scenario)) == pytest.approx(SCENARIOS[scenario][3], abs=5e-4)


def test_interpolation_parameter_is_0279_at_the_regressions_centre():
    # p. 6: S = 8, R = 30 and D = 0.22 give A = 0.279
    assert interpolation_parameter(scenario_input(3)) == pytest.approx(0.279, rel=1e-12)


@pytest.mark.parametrize("name", list(CASES))
def test_bounds_and_estimate_are_the_sources_for_every_case(name):
    params, depot_stock, base_stocks = case_split(name)
    lowest, highest, estimated = CASES[name][3:6]

    result = split_expected_backorders(params, depot_stock, base_stocks)

    # Table 4-2's "Maximum EBO" (VARI-METRIC) to its 3 decimals
    assert result["expected_backorders_without_laterals"] == pytest.approx(highest, abs=5e-4)
    # its "Minimum EBO" within 0.0035: below it by up to that in 1.3-1.4, 2.1, 4.1 and 14.1
    assert result["expected_backorders_pooled"] == pytest.approx(lowest, abs=3.5e-3)
    # and its "Estimated EBO", off by 0.001 only in 14.1, through the minimum
    assert result["expected_backorders"] == pytest.approx(estimated, abs=1.5e-3)


def test_the_estimates_error_against_the_simulation_is_the_sources():
    errors, outside = [], 0
    for name, (*_, simulated, lower, upper) in CASES.items():
        estimate = split_expected_backorders(*case_split(name))["expected_backorders"]
        errors.append(abs(estimate - simulated) / simulated)
        outside += not lower <= estimate <= upper

    # p. 7: an average absolute error of 2.6 percent, 3 of the 40 estimates outside the 95% limits
    assert round(100 * sum(errors) / len(errors), 1) == 2.6
    assert outside == 3


def poisson_ebo(mean: float, stock: int, terms: int = 400) -> float:
    return sum((k - stock) * math.exp(-mean + k * math.log(mean) - math.lgamma(k + 1)) for k in range(stock + 1, stock + terms))


def small(lateral_supply_time: float = 2.0, cost_cap: float = 12.0) -> DepotMultiBaseSingleLRULateralInput:
    return DepotMultiBaseSingleLRULateralInput(
        unit_cost=1.0,
        mean_repair_time=3.0,
        transport_time_base_to_depot=1.0,
        transport_time_depot_to_base=1.0,
        lateral_supply_time=lateral_supply_time,
        bases=[Base(base_name="a", arrival_rate=0.5), Base(base_name="b", arrival_rate=0.3)],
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


def test_a_split_of_the_table_gives_its_row():
    params = small()
    table = analytic_lateral_curve(params)
    row = table.loc[7]

    result = split_expected_backorders(params, int(row["stock_level_depot"]), {"a": int(row["stock_level_a"]), "b": int(row["stock_level_b"])})

    assert result["expected_backorders"] == pytest.approx(row["expected_backorders"], rel=1e-12)
    assert result["expected_backorders_pooled"] == pytest.approx(row["expected_backorders_pooled"], rel=1e-12)


def test_no_lateral_supply_time_is_the_pooled_system_and_a_long_one_model_3():
    instant = analytic_lateral_curve(small(lateral_supply_time=0.0))
    long = analytic_lateral_curve(small(lateral_supply_time=1e6))

    assert interpolation_value(small(lateral_supply_time=0.0)) == 0.0
    assert instant["expected_backorders"].tolist() == instant["expected_backorders_pooled"].tolist()
    assert long["expected_backorders"].tolist() == pytest.approx(long["expected_backorders_without_laterals"].tolist())


def test_expected_backorders_rise_with_the_lateral_supply_time():
    tables = [analytic_lateral_curve(small(lateral_supply_time=t))["expected_backorders"] for t in (1.0, 2.0, 4.0)]

    assert ((tables[0] <= tables[1]) & (tables[1] <= tables[2])).all()
    assert (tables[0] < tables[2]).any()


def test_the_example_needs_stock_everywhere_for_the_lowest_target_and_is_within_the_fitted_range():
    params = resolve(EXAMPLE)
    table = analytic_lateral_curve(params)

    lowest = basket_for_availability_targets(table, EXAMPLE.number_of_systems, [0.8]).iloc[0]
    checks = precompute(EXAMPLE, params)

    assert (lowest.filter(like="stock_level_") > 0).all()
    assert [check for check in checks if check.level == "warning"] == []
    assert checks[-1].finding == "Every input is within the range the source's interpolation was fitted on."


def test_availability_baskets_are_the_cheapest_rows_meeting_each_target():
    table = analytic_lateral_curve(small())

    baskets = basket_for_availability_targets(table, 10, [0.8, 0.95])

    for target, basket in baskets.iterrows():
        meeting = table.index[table["availability"] >= target]
        assert basket["total_stock"] == meeting[0]
        assert basket["achieved_availability"] >= target
    without = table.drop(columns="availability")
    assert basket_for_availability_targets(without, 10, [0.8, 0.95]).equals(baskets)


def test_without_a_fleet_size_there_is_no_availability_column():
    assert "availability" not in analytic_lateral_curve(small().model_copy(update={"number_of_systems": None}))


def test_raised_precision_agrees_with_doubles():
    params = small()

    doubles = analytic_lateral_curve(params)
    raised = analytic_lateral_curve(params, raised_precision=True)

    assert raised["expected_backorders"].dtype == float
    assert raised["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-13)
    assert [check.level for check in postcheck(params, raised, raised_precision=True)] == ["info"]


def test_a_pooled_pipeline_above_the_threshold_computes_both_bounds_in_decimals():
    # 130 a day over 1 + 3 + 1 days: a pooled mean of 650, the depot's 520, base a's 406.25
    params = small(cost_cap=3.0).model_copy(
        update={"bases": [Base(base_name="a", arrival_rate=81.25), Base(base_name="b", arrival_rate=48.75)]}
    )

    warnings = [check for check in precompute(None, params) if check.level == "warning" and check.stage == "precompute"]

    assert [check.item for check in warnings if check.item != "interpolation"] == ["depot", "pooled system"]
    assert compute.raised_precision_needed(params)
    assert analytic_lateral_curve(params).loc[0, "expected_backorders"] == pytest.approx(650.0)


def test_inputs_outside_the_fitted_range_are_warned_about_one_by_one():
    params = small(lateral_supply_time=12.0)

    warnings = [check for check in precompute(None, params) if check.level == "warning"]

    findings = [check.finding for check in warnings]
    assert all(check.item == "interpolation" for check in warnings)
    assert [finding.split(",")[0] for finding in findings] == [
        "The order and ship time S (transport_time_depot_to_base)",
        "The depot repair time R (transport_time_base_to_depot + mean_repair_time)",
        "The lateral supply time T",
        "The lateral supply time T",
    ]
    assert "longer than the order and ship time S" in findings[-1]


def test_no_lateral_supply_time_is_not_outside_the_fitted_range():
    params = scenario_input(3, lateral_supply_time=0.0)

    assert [check.level for check in precompute(None, params) if check.item == "interpolation"] == ["info"]


@pytest.mark.parametrize(("update", "kind"), [({"bases": 25}, "number of bases"), ({"rates": (0.1, 0.5)}, "largest base")])
def test_many_bases_or_unlike_ones_are_outside_the_fitted_range(update, kind):
    params = scenario_input(3)
    if "bases" in update:
        params = params.model_copy(update={"bases": [Base(base_name=f"b{i}", arrival_rate=0.22) for i in range(update["bases"])]})
    else:
        params = params.model_copy(update={"bases": [Base(base_name=f"b{i}", arrival_rate=r) for i, r in enumerate(update["rates"])]})

    (warning,) = [check for check in precompute(None, params) if check.level == "warning"]

    assert warning.finding.startswith(f"The {kind}")


@pytest.mark.parametrize("function", [analytic_lateral_curve, lambda params: precompute(None, params)])
def test_no_order_and_ship_time_is_refused_before_anything_is_computed(monkeypatch, function):
    def computed(*args, **kwargs):
        raise AssertionError("a table was computed")

    monkeypatch.setattr(compute, "backorder_table", computed)
    monkeypatch.setattr(model_3.compute, "backorder_table", computed)

    with pytest.raises(ValueError, match=r"eq\. 3-2\) is not defined at an order and ship time"):
        function(small().model_copy(update={"transport_time_depot_to_base": 0.0}))


def test_a_tiny_order_and_ship_time_leaves_the_whole_gap():
    params = small().model_copy(update={"transport_time_depot_to_base": 1e-320})

    assert interpolation_parameter(params) > 1e150
    assert interpolation_value(params) == 1.0


def test_a_pooled_pipeline_beyond_any_arithmetic_is_refused_by_name():
    # beyond about 2.3e18: the pooled system's 0.8 * 4e18, with base a's 0.5 * 4e18 still within
    params = small().model_copy(update={"mean_repair_time": 1.0, "transport_time_base_to_depot": 0.0})

    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline"):
        precompute(None, params.model_copy(update={"mean_repair_time": 1e19}))
    with pytest.raises(ValueError, match="pooled system: the mean number of units in its pipeline"):
        precompute(None, params.model_copy(update={"transport_time_depot_to_base": 4e18}))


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


def test_one_base_is_refused_since_nothing_can_be_sent_between_bases():
    with pytest.raises(ValidationError):
        small().model_validate(small().model_dump() | {"bases": [{"base_name": "a", "arrival_rate": 0.5}]})
    with pytest.raises(ValidationError):
        raw(bases=raw().bases[:1])


def raw(**settings) -> DepotMultiBaseSingleLRULateralRawInput:
    return DepotMultiBaseSingleLRULateralRawInput(
        **{
            "items": [ItemRawInput(item_name="pump", unit_cost=100.0, mean_repair_time=240.0, mean_repair_time_unit="hour")],
            "bases": [
                BaseRawInput(base_name="north", arrival_rate=7.0, arrival_rate_time_unit="week"),
                BaseRawInput(base_name="south", number_of_systems=10, utilization_per_system=6.0, mtbr_hours=120.0),
            ],
            "transport_time_base_to_depot": 1.0,
            "transport_time_depot_to_base": 36.0,
            "transport_time_depot_to_base_unit": "hour",
            "lateral_supply_time": 12.0,
            "lateral_supply_time_unit": "hour",
        }
        | settings
    )


def test_resolve_is_model_3s_with_the_lateral_supply_time_in_days():
    params = resolve(raw())

    assert params.as_model_3() == model_3.resolve(raw().as_model_3())
    assert params.lateral_supply_time == pytest.approx(0.5)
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


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> Model 3's curve, the pooled
    system and the interpolation -> outputs, written to real files for hand
    inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    table = analytic_lateral_curve(params)
    baskets = basket_for_availability_targets(
        table, number_of_systems=raw_input.number_of_systems, availability_targets=[0.80, 0.90, 0.95]
    )
    checks = pd.DataFrame([vars(check) for check in [*precompute(raw_input, params), *postcheck(params, table)]])

    output_dir = write_end_to_end_outputs(
        "depot_multi_base_single_lru_lateral",
        raw_input=pd.DataFrame([base.model_dump() for base in raw_input.bases]).assign(
            **raw_input.items[0].model_dump(), **raw_input.model_dump(exclude={"items", "bases"})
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
