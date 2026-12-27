"""Model 1: the raw input, what is refused, and the checks made before and after the computation."""

import pandas as pd
import pytest
import single_site_single_lru_cases as cases
from single_site_single_lru_cases import beyond_doubles, paper_recursion

from logistics_optim.models.single_site_single_lru import (
    SingleSiteSingleLRUInput,
    SingleSiteSingleLRURawInput,
    backorder_table,
    check_computable,
    default_max_stock_level,
    postcheck,
    precompute,
    raised_precision_needed,
    resolve,
    table_rows,
)

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params


@pytest.mark.parametrize(
    "function",
    [
        lambda params: backorder_table(params, raised_precision=True),
        lambda params: check_computable(params, raised_precision=True),
        lambda params: precompute(None, params, raised_precision=True),
    ],
)
@pytest.mark.parametrize(("rate", "time"), [(1.01e49, 1.0), (1e201, 1.0), (1e308, 1.0)])
def test_raised_precision_is_refused_above_what_decimals_resolve(function, rate, time):
    params = beyond_doubles(1.0, 3).model_copy(update={"demand_rate": rate, "repair_turnaround_time": time})

    with pytest.raises(
        ValueError, match="pump: demand_rate \\* repair_turnaround_time = .* is above 1e\\+49, where 50-digit arithmetic .* without raised"
    ):
        function(params)


@pytest.mark.parametrize("function", [backorder_table, check_computable, lambda params: precompute(None, params)])
@pytest.mark.parametrize(("rate", "time"), [(1e200, 1e200), (1e308, 10.0)])
def test_a_product_that_is_not_finite_is_refused(function, rate, time):
    params = beyond_doubles(1.0, 3).model_copy(update={"demand_rate": rate, "repair_turnaround_time": time})

    with pytest.raises(ValueError, match="pump: demand_rate \\* repair_turnaround_time = inf is not a finite number"):
        function(params)


@pytest.mark.parametrize("lam_t", [0.001, 20.0, 500.0, 709.0, 2400.0, 1e15, 2.0**53, 1e300])
def test_precompute_records_double_precision_at_any_product(lam_t):
    (check,) = precompute(None, beyond_doubles(lam_t, 10))

    assert (check.stage, check.item, check.level) == ("precompute", "pump", "info")
    assert check.finding.startswith(f"demand_rate * repair_turnaround_time is {lam_t:g}; every row's backorder probability")
    assert check.decision == "The table is computed in double precision."


def test_precompute_records_raised_precision_on_request():
    (check,) = precompute(None, beyond_doubles(20.0), raised_precision=True)

    assert check.level == "info"
    assert check.finding == "Raised precision was requested."
    assert check.decision == "The recursion is run in 50-digit decimal arithmetic and its results rounded to doubles."


def test_precompute_says_whether_decimal_values_are_kept():
    (rounded,) = precompute(None, beyond_doubles(1000.0), raised_precision=True)
    (kept,) = precompute(None, beyond_doubles(1000.0), raised_precision=True, decimal_values=True)

    assert rounded.decision == "The recursion is run in 50-digit decimal arithmetic and its results rounded to doubles."
    assert kept.decision == "The recursion is run in 50-digit decimal arithmetic and its results kept in it."


@pytest.mark.parametrize("lam_t", [20.0, 500.1, 1e6, 2.0**53, 1e300])
def test_precision_is_raised_only_on_request(lam_t):
    assert raised_precision_needed(beyond_doubles(lam_t)) is False
    assert raised_precision_needed(beyond_doubles(lam_t), raised_precision=True)


@pytest.mark.parametrize(
    ("lam_t", "s_max", "fleet"),
    [(2.0, None, None), (20.0, None, 40), (20.0, 400, 3), (300.0, None, 1), (2400.0, 6000, 1000), (1e5, None, 7)],
)
def test_doubles_leave_no_residue_at_any_horizon(lam_t, s_max, fleet):
    params = beyond_doubles(lam_t, s_max).model_copy(update={"number_of_systems": fleet})

    (check,) = postcheck(params, backorder_table(params))

    assert (check.level, check.finding) == ("info", "Every value is within its valid range.")


def with_value(table: pd.DataFrame, column: str, row: int, value: float) -> pd.DataFrame:
    """The table with one entry replaced, as rounding would leave it."""
    table = table.copy()
    table.loc[row, column] = value
    return table


@pytest.mark.parametrize("column", ["backorder_prob", "backorder_variance", "expected_backorders"])
def test_postcheck_takes_a_value_below_its_bound_in_doubles_for_residue_raised_precision_removes(column):
    params = beyond_doubles(20.0)
    table = with_value(backorder_table(params), column, 70, -1e-17)

    checks = postcheck(params, table)

    assert checks and all(check.level == "warning" and check.suggests_raised_precision for check in checks)
    assert any(check.finding.startswith(f"{column} is outside its valid range") for check in checks)


@pytest.mark.parametrize("lam_t", [2.0, 20.0, 300.0, 2400.0])
def test_raised_precision_removes_what_the_postcheck_found(lam_t):
    params = beyond_doubles(lam_t)
    table = backorder_table(params, raised_precision=True)

    (check,) = postcheck(params, table, raised_precision=True)

    assert (check.level, check.finding) == ("info", "Every value is within its valid range.")
    expected = paper_recursion(lam_t, params.max_stock_level)
    for column in expected.columns:
        assert table[column].to_numpy() == pytest.approx(expected[column].to_numpy(), rel=1e-12, abs=1e-30), column


def test_postcheck_beyond_the_default_horizon_promises_only_what_raised_precision_does():
    params = beyond_doubles(20.0, 400)
    doubles = postcheck(params, with_value(backorder_table(params), "backorder_variance", 300, -1e-300))
    raised = postcheck(params, backorder_table(params, raised_precision=True), raised_precision=True)

    assert doubles and all(check.suggests_raised_precision for check in doubles)
    assert all(f"Up to stock level {default_max_stock_level(20.0)}, computing" in check.decision for check in doubles)
    assert all("beyond it, doubles are the more precise of the two" in check.decision for check in doubles)
    # the recursion's residue far beyond the mean, which the definitions in doubles resolve
    assert raised and all(check.level == "warning" and not check.suggests_raised_precision for check in raised)
    assert all("Computed without raised precision, every row is summed" in check.decision for check in raised)


def test_postcheck_shows_a_value_just_above_its_bound_as_it_is():
    params = beyond_doubles(5.0)
    table = with_value(backorder_table(params), "no_backorder_prob", 12, 1.0000000000000002)
    finding = next(check.finding for check in postcheck(params, table) if "no_backorder_prob" in check.finding)

    assert "the most extreme 1.0000000000000" in finding


def test_postcheck_does_not_suggest_what_was_already_done():
    params = beyond_doubles(709.0, 1500)
    table = backorder_table(params, raised_precision=True)

    checks = postcheck(params, table, raised_precision=True)

    assert checks and not any(check.suggests_raised_precision for check in checks)
    assert all("lower max_stock_level" in check.decision for check in checks)


def test_table_rows_is_known_without_the_table(params):
    assert table_rows(params) == len(backorder_table(params)) == 21


def test_resolve_refuses_a_rate_that_is_not_finite_in_the_common_time_unit():
    raw = SingleSiteSingleLRURawInput(
        item_name="pump", demand_rate=1e308, demand_rate_time_unit="hour", repair_turnaround_time=1.0, unit_price=1.0
    )

    with pytest.raises(ValueError, match="pump: .* not a finite number"):
        resolve(raw)


@pytest.mark.parametrize("field", ["demand_rate", "repair_turnaround_time", "unit_price"])
def test_final_input_rejects_non_finite_numbers(field):
    values = {"demand_rate": 2.0, "repair_turnaround_time": 1.5, "unit_price": 100.0, "max_stock_level": 5}

    with pytest.raises(ValueError, match="finite"):
        SingleSiteSingleLRUInput(**values | {field: float("inf")})


def test_postcheck_finds_every_value_in_range_with_more_backorders_than_systems(params):
    fleet = params.model_copy(update={"number_of_systems": 2})
    table = backorder_table(fleet)

    assert table.loc[0, "expected_backorders"] > 2
    assert [check.finding for check in postcheck(fleet, table)] == ["Every value is within its valid range."]


def test_postcheck_warns_where_availability_breaks_its_bounds(params):
    fleet = params.model_copy(update={"number_of_systems": 2})
    table = backorder_table(fleet)
    table.loc[3, "availability"] = 1.2
    table.loc[5, "availability"] = 1 - table.loc[5, "expected_backorders"] / 2 - 1e-6

    checks = postcheck(fleet, table)

    assert [check.level for check in checks] == ["warning", "warning"]
    assert checks[0].finding.startswith("availability is outside its valid range ([0, 1]) in 1 of 21 rows")
    assert checks[1].finding.startswith(
        "availability is below 1 - expected_backorders / number_of_systems in 1 of 21 rows, the first at stock_level 5"
    )
    assert all(check.suggests_raised_precision for check in checks)


def test_raw_input_rejects_a_missing_demand_rate_path():
    common = {"repair_turnaround_time": 10.0, "unit_price": 8500.0}
    with pytest.raises(ValueError):
        SingleSiteSingleLRURawInput(**common)  # neither path given
    with pytest.raises(ValueError):
        SingleSiteSingleLRURawInput(  # derived path without number_of_systems
            **common,
            operating_hours_per_system=6.0,
            mtbr_hours=1200.0,
        )


@pytest.mark.parametrize(
    ("mtbr_hours", "warned"), [(1200.0, False), (1205.0, False), (1300.0, True)], ids=["equal", "within 1%", "apart"]
)
def test_several_complete_paths_use_the_first_and_compare_the_others(mtbr_hours, warned):
    # 40 systems * 6 h/day / 1200 h = 0.2 per day, the direct rate
    raw = SingleSiteSingleLRURawInput(
        demand_rate=0.2,
        operating_hours_per_system=6.0,
        mtbr_hours=mtbr_hours,
        number_of_systems=40,
        repair_turnaround_time=10.0,
        unit_price=8500.0,
        item_name="pump",
    )
    params = resolve(raw)

    checks = precompute(raw, params)

    assert params.demand_rate == pytest.approx(0.2)
    assert "direct, derived" in checks[0].finding
    assert "direct path" in checks[0].decision
    warnings = [c for c in checks if c.level == "warning"]
    assert len(warnings) == warned
    if warned:
        assert "derived path" in warnings[0].finding and "0.2" in warnings[0].finding


@pytest.mark.parametrize(
    "other",
    [
        {"mtbr_calendar_time": 1e-323, "mtbr_calendar_time_unit": "hour", "number_of_systems": 40},
        {"operating_hours_per_system": 6.0, "mtbr_hours": 1200.0, "number_of_systems": 10**400},
        {"operating_hours_per_system": 1e308, "operating_hours_time_unit": "hour", "mtbr_hours": 1.0, "number_of_systems": 40},
        {"mtbr_calendar_time": 1e308, "mtbr_calendar_time_unit": "year", "number_of_systems": 40},
    ],
    ids=["calendar zero", "fleet beyond floats", "overflows to inf", "underflows to 0"],
)
def test_a_path_not_used_that_cannot_be_computed_is_a_warning(other):
    raw = SingleSiteSingleLRURawInput(demand_rate=0.2, repair_turnaround_time=10.0, unit_price=8500.0, **other)

    checks = precompute(raw, resolve(raw))

    (warning,) = [c for c in checks if c.level == "warning"]
    assert "cannot be computed" in warning.finding


def test_paths_are_compared_relative_to_the_used_value():
    # the derived 40 * 30 / 1200 = 1.0 is just over 1% of the used 0.9900001 away, but under 1% of 1.0
    raw = SingleSiteSingleLRURawInput(
        demand_rate=0.9900001,
        operating_hours_per_system=30.0,
        mtbr_hours=1200.0,
        number_of_systems=40,
        repair_turnaround_time=10.0,
        unit_price=8500.0,
    )

    assert any(c.level == "warning" for c in precompute(raw, resolve(raw)))


def test_one_complete_path_is_recorded():
    raw = SingleSiteSingleLRURawInput(demand_rate=0.2, repair_turnaround_time=10.0, unit_price=8500.0)

    checks = precompute(raw, resolve(raw))

    assert checks[0].finding == "The demand rate can be computed from: direct."
    assert checks[0].level == "info"


def test_resolve_direct_demand_rate_converts_units():
    raw = SingleSiteSingleLRURawInput(
        demand_rate=7.0,
        demand_rate_time_unit="week",
        repair_turnaround_time=240.0,
        repair_turnaround_time_unit="hour",
        unit_price=8500.0,
        max_stock_level=15,
    )
    resolved = resolve(raw)
    assert resolved.demand_rate == pytest.approx(1.0)  # 7/week == 1/day
    assert resolved.repair_turnaround_time == pytest.approx(10.0)  # 240h == 10 days
    assert resolved.max_stock_level == 15


def test_resolve_derived_demand_rate_matches_formula():
    raw = SingleSiteSingleLRURawInput(
        number_of_systems=40,
        operating_hours_per_system=6.0,
        operating_hours_time_unit="day",
        mtbr_hours=1200.0,
        repair_turnaround_time=10.0,
        repair_turnaround_time_unit="day",
        unit_price=8500.0,
    )
    resolved = resolve(raw)
    expected = 40 * 6.0 / 1200.0  # number_of_systems * operating hours / MTBR, per day
    assert resolved.demand_rate == pytest.approx(expected)
    assert resolved.number_of_systems == 40


@pytest.mark.parametrize(
    "path",
    [
        {"operating_hours_per_system": 6.0, "mtbr_hours": 1200.0},
        # one removal every 200 days on each system: 1200 operating hours at 6 a day
        {"mtbr_calendar_time": 200.0},
        {"mtbr_calendar_time": 4800.0, "mtbr_calendar_time_unit": "hour"},
        {"operating_hours_per_system": 42.0, "operating_hours_time_unit": "week", "removals_per_1000_hours": 1000 / 1200},
    ],
    ids=["operating hours", "calendar days", "calendar hours", "removals per 1000 hours"],
)
def test_every_demand_rate_path_gives_the_same_rate_for_the_same_fleet(path):
    raw = SingleSiteSingleLRURawInput(number_of_systems=40, repair_turnaround_time=10.0, unit_price=8500.0, **path)

    resolved = resolve(raw)

    assert resolved.demand_rate == pytest.approx(40 * 6.0 / 1200.0)
    assert resolved.number_of_systems == 40


def test_calendar_mtbr_needs_the_fleet_size_and_ignores_operating_hours():
    common = {"repair_turnaround_time": 10.0, "unit_price": 8500.0, "mtbr_calendar_time": 200.0}
    with pytest.raises(ValueError):
        SingleSiteSingleLRURawInput(**common)

    resolved = resolve(SingleSiteSingleLRURawInput(**common, number_of_systems=40, operating_hours_per_system=6.0))

    assert resolved.demand_rate == pytest.approx(40 / 200.0)


def test_calendar_mtbr_that_rounds_to_zero_is_refused_by_name():
    raw = SingleSiteSingleLRURawInput(
        number_of_systems=40, repair_turnaround_time=10.0, unit_price=1.0, mtbr_calendar_time=5e-324, mtbr_calendar_time_unit="hour"
    )

    with pytest.raises(ValueError, match="mtbr_calendar_time is zero"):
        resolve(raw)


def test_resolve_auto_computes_max_stock_level_when_omitted():
    raw = SingleSiteSingleLRURawInput(
        demand_rate=2.0, repair_turnaround_time=1.5, unit_price=100.0
    )
    resolved = resolve(raw)
    lam_t = resolved.demand_rate * resolved.repair_turnaround_time
    table = backorder_table(resolved)
    # horizon should be generous enough that the tail is negligible
    assert table["backorder_prob"].iloc[-1] < 1e-6
    assert resolved.max_stock_level > lam_t
