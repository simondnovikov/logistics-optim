import decimal
import math
from decimal import Decimal, localcontext

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs

from logistics_optim.models.single_base_single_lru import (
    SingleBaseSingleLRUInput,
    SingleBaseSingleLRURawInput,
    backorder_table,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    default_max_stock_level,
    optimal_stock_level,
    postcheck,
    precompute,
    raised_precision_needed,
    resolve,
    table_rows,
)
from logistics_optim.models.single_base_single_lru.compute import decimal_context
from logistics_optim.models.single_base_single_lru.plots import (
    plot_efficient_curve,
    plot_metrics_vs_stock,
)


def direct_pmf(lam_t: float, k: int) -> float:
    return math.exp(k * math.log(lam_t) - lam_t - math.lgamma(k + 1))


def direct_tail(lam_t: float, s: int) -> tuple[float, float]:
    """P(X > s) and E[(X - s)+] for X ~ Poisson(lam_t), summed term by term
    over a tail long enough for any lam_t."""
    ks = range(s + 1, s + 60 + int(14 * math.sqrt(lam_t)))
    return sum(direct_pmf(lam_t, k) for k in ks), sum((k - s) * direct_pmf(lam_t, k) for k in ks)


def direct_ebo(lam_t: float, s: int, n_terms: int = 60) -> float:
    return sum((k - s) * direct_pmf(lam_t, k) for k in range(s + 1, s + n_terms))


def direct_backorder_prob(lam_t: float, s: int, n_terms: int = 60) -> float:
    return sum(direct_pmf(lam_t, k) for k in range(s + 1, s + n_terms))


@pytest.fixture
def params() -> SingleBaseSingleLRUInput:
    return SingleBaseSingleLRUInput(
        demand_rate=2.0,
        repair_turnaround_time=1.5,
        unit_price=100.0,
        max_stock_level=20,
        item_name="engine",
    )


def test_table_matches_direct_computation(params):
    table = backorder_table(params)
    lam_t = params.demand_rate * params.repair_turnaround_time
    for s in table.index:
        assert table.loc[s, "expected_backorders"] == pytest.approx(
            direct_ebo(lam_t, s), abs=1e-9
        )
        assert table.loc[s, "backorder_prob"] == pytest.approx(
            direct_backorder_prob(lam_t, s), abs=1e-9
        )
        at_most_s = sum(math.exp(-lam_t) * lam_t**k / math.factorial(k) for k in range(s + 1))
        assert table.loc[s, "no_backorder_prob"] == pytest.approx(at_most_s, abs=1e-9)


def paper_recursion(lam_t: float, s_max: int) -> pd.DataFrame:
    """Recursions (1.5), (1.7), (1.11) and (1.18) as printed, in 80-digit arithmetic so that
    neither exp(-lambda*T) nor the repeated subtractions lose anything."""
    with localcontext() as context:
        context.prec = 80
        lam = Decimal(lam_t)
        p = [(-lam).exp()]
        r = [1 - p[0]]
        ebo = [lam]
        vbo = [lam]
        for s in range(s_max):
            p.append(lam * p[s] / (s + 1))
            r.append(r[s] - p[s + 1])
            ebo.append(ebo[s] - r[s])
            vbo.append(vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s]))
        columns = {"p": p, "backorder_prob": r, "expected_backorders": ebo, "backorder_variance": vbo}
        return pd.DataFrame({name: [float(v) for v in values] for name, values in columns.items()})


@pytest.mark.parametrize(
    ("lam_t", "s_max"),
    [(0.001, 15), (3.0, 40), (20.0, 80), (300.0, 600), (500.0, 800), (709.0, 1100), (2400.0, 3000), (50000.0, 53000)],
)
def test_table_in_doubles_matches_the_recursion_in_high_precision(lam_t, s_max):
    table = backorder_table(
        SingleBaseSingleLRUInput(demand_rate=lam_t, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=s_max)
    )
    expected = paper_recursion(lam_t, s_max)

    for column in expected.columns:
        # every row within its own size, however far past the mean; entries below 1e-300 lose digits to
        # the double's own range
        assert table[column].to_numpy() == pytest.approx(expected[column].to_numpy(), rel=1e-12, abs=1e-300), column


def beyond_doubles(lam_t: float, max_stock_level: int | None = None) -> SingleBaseSingleLRUInput:
    if max_stock_level is None:
        max_stock_level = math.ceil(lam_t + 10 * math.sqrt(lam_t) + 10)
    return SingleBaseSingleLRUInput(
        demand_rate=lam_t, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=max_stock_level, item_name="pump"
    )


@pytest.mark.parametrize("lam_t", [708.0, 709.0, 746.0, 2400.0, 50000.0])
def test_table_matches_direct_computation_on_both_sides_of_the_double_range(lam_t):
    table = backorder_table(beyond_doubles(lam_t))
    sd = math.sqrt(lam_t)

    assert table.loc[0, ["backorder_prob", "expected_backorders", "backorder_variance"]].tolist() == [1.0, lam_t, lam_t]
    for s in [int(lam_t - 3 * sd), int(lam_t), int(lam_t + 3 * sd)]:
        backorder_prob, ebo = direct_tail(lam_t, s)
        assert table.loc[s, "backorder_prob"] == pytest.approx(backorder_prob, rel=1e-8)
        assert table.loc[s, "expected_backorders"] == pytest.approx(ebo, rel=1e-8)
    assert (table["backorder_prob"].diff().dropna() <= 0).all()
    assert table["backorder_variance"].iloc[-1] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("lam_t", [708.0, 746.0, 2400.0])
def test_decimal_path_leaves_no_residue_at_the_default_horizon(lam_t):
    table = backorder_table(beyond_doubles(lam_t), raised_precision=True)

    assert (table[["backorder_prob", "expected_backorders", "backorder_variance"]] > 0).all().all()


@pytest.mark.parametrize(("lam_t", "s_max"), [(709.0, 1100), (2400.0, 3000)])
def test_recursion_beyond_the_double_range_matches_it_in_more_digits(lam_t, s_max):
    table = backorder_table(beyond_doubles(lam_t, s_max), raised_precision=True)
    expected = paper_recursion(lam_t, s_max)

    for column in expected.columns:
        assert table[column].to_numpy() == pytest.approx(expected[column].to_numpy(), rel=1e-12, abs=1e-30), column


@pytest.mark.parametrize(
    ("lam_t", "raised"), [*((lam_t, raised) for lam_t in [1e7, 1e15, 1e16, 1e18, 1e19, 1e35, 1e49] for raised in [False, True]),
                          (1e100, False), (1e308, False)]
)
def test_table_starts_at_any_product_its_arithmetic_resolves(lam_t, raised):
    check_computable(beyond_doubles(lam_t, 3), raised_precision=raised)
    table = backorder_table(beyond_doubles(lam_t, 3), raised_precision=raised)

    assert table["p"].tolist() == [0.0] * 4
    assert table["backorder_prob"].tolist() == [1.0] * 4
    assert table["expected_backorders"].iloc[0] == lam_t
    # beyond 2^53 a double cannot tell these apart
    assert table["expected_backorders"].tolist() == [lam_t, lam_t - 1, lam_t - 2, lam_t - 3]
    assert table["backorder_variance"].tolist() == [lam_t] * 4


@pytest.mark.parametrize("lam_t", [20.0, 2400.0])
def test_table_beyond_any_address_space_fails_at_once(lam_t):
    with pytest.raises(MemoryError):
        backorder_table(beyond_doubles(lam_t, 10**15))


@pytest.mark.parametrize(
    ("setting", "value"),
    [("traps", {**dict.fromkeys(decimal.DefaultContext.traps, False), decimal.Inexact: True}), ("rounding", decimal.ROUND_DOWN)],
)
def test_decimal_path_does_not_depend_on_the_host_applications_decimal_settings(monkeypatch, setting, value):
    # ROUND_DOWN changes thousands of entries of this table when it leaks into the recursion
    params = beyond_doubles(709.0, 3000)
    expected = backorder_table(params, raised_precision=True)
    monkeypatch.setattr(decimal.DefaultContext, setting, value)

    pd.testing.assert_frame_equal(backorder_table(params, raised_precision=True), expected, check_exact=True)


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


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("lam_t", [2.0**53, 1e16, 1e35, 1e49, 1e300])
def test_a_product_beyond_2_to_the_53_keeps_every_system_waiting(lam_t, raised):
    if raised and lam_t > 1e49:
        return
    params = beyond_doubles(lam_t, 4).model_copy(update={"number_of_systems": 3})

    (check,) = precompute(None, params, raised_precision=raised)
    table = backorder_table(params, raised_precision=raised)

    assert check.level == "info"
    # every system waits: neither arithmetic leaves the backorders at the same value from row to row
    assert table["availability"].tolist() == [0.0] * 5
    assert table["backorder_prob"].tolist() == [1.0] * 5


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
    raw = SingleBaseSingleLRURawInput(
        item_name="pump", demand_rate=1e308, demand_rate_time_unit="hour", repair_turnaround_time=1.0, unit_price=1.0
    )

    with pytest.raises(ValueError, match="pump: .* not a finite number"):
        resolve(raw)


@pytest.mark.parametrize("field", ["demand_rate", "repair_turnaround_time", "unit_price"])
def test_final_input_rejects_non_finite_numbers(field):
    values = {"demand_rate": 2.0, "repair_turnaround_time": 1.5, "unit_price": 100.0, "max_stock_level": 5}

    with pytest.raises(ValueError, match="finite"):
        SingleBaseSingleLRUInput(**values | {field: float("inf")})


def test_ebo_is_decreasing_and_nonnegative(params):
    table = backorder_table(params)
    ebo = table["expected_backorders"]
    assert (ebo >= 0).all()
    assert (ebo.diff().dropna() <= 0).all()


def test_cumulative_cost_and_columns(params):
    table = backorder_table(params)
    assert list(table["cumulative_cost"]) == [params.unit_price * s for s in table.index]
    assert (table["item"] == "engine").all()
    assert table.loc[0, "expected_backorders"] == pytest.approx(
        params.demand_rate * params.repair_turnaround_time
    )


def test_optimal_stock_level_matches_proposition_1_1(params):
    table = backorder_table(params)
    q = 50.0  # cost per grounded aircraft
    s_hat = optimal_stock_level(table, backorder_cost=q)
    threshold = params.unit_price / q
    assert table.loc[s_hat, "backorder_prob"] <= threshold
    if s_hat > 0:
        assert table.loc[s_hat - 1, "backorder_prob"] >= threshold


def test_optimal_stock_level_rejects_out_of_range(params):
    table = backorder_table(params)
    with pytest.raises(ValueError):
        optimal_stock_level(table, backorder_cost=1e20)


def test_basket_for_target_ebo(params):
    table = backorder_table(params)
    target = 0.05
    row = basket_for_target(table, target_ebo=target)
    assert row["expected_backorders"] <= target
    s = int(row.name)
    if s > 0:
        assert table.loc[s - 1, "expected_backorders"] > target


def test_basket_for_target_budget(params):
    table = backorder_table(params)
    budget = 350.0
    row = basket_for_target(table, budget=budget)
    assert row["cumulative_cost"] <= budget


def test_basket_for_target_requires_a_target(params):
    table = backorder_table(params)
    with pytest.raises(ValueError):
        basket_for_target(table)


def test_basket_for_availability_targets(params):
    table = backorder_table(params.model_copy(update={"number_of_systems": 40}))
    targets = [0.80, 0.90, 0.95]
    baskets = basket_for_availability_targets(table, availability_targets=targets)

    assert list(baskets.index) == targets
    for availability in targets:
        row = baskets.loc[availability]
        assert row["achieved_availability"] == row["availability"] >= availability
        cheaper = table[table["cumulative_cost"] < row["cumulative_cost"]]
        assert (cheaper["availability"] < availability).all()
    # higher availability targets should never be cheaper
    assert baskets["cumulative_cost"].is_monotonic_increasing


def test_basket_for_availability_targets_rejects_bad_input(params):
    with pytest.raises(ValueError, match="no availability column"):
        basket_for_availability_targets(backorder_table(params), availability_targets=[0.9])
    table = backorder_table(params.model_copy(update={"number_of_systems": 40}))
    with pytest.raises(ValueError):
        basket_for_availability_targets(table, availability_targets=[])
    with pytest.raises(ValueError):
        basket_for_availability_targets(table, availability_targets=[1.5])
    short = backorder_table(params.model_copy(update={"number_of_systems": 4, "max_stock_level": 1}))
    with pytest.raises(ValueError, match="reaches an availability of 0.99"):
        basket_for_availability_targets(short, availability_targets=[0.99])


def direct_systems_down(lam_t: float, s: int, fleet: int) -> float:
    """E[min((X - s)+, N)] for X ~ Poisson(lam_t), summed term by term over the pmf."""
    ks = range(s + 1, s + fleet + 60 + int(14 * math.sqrt(lam_t)))
    return sum(min(k - s, fleet) * direct_pmf(lam_t, k) for k in ks)


@pytest.mark.parametrize("number_of_systems", [1, 2, 4, 40])
def test_availability_is_the_expected_share_of_systems_up(params, number_of_systems):
    table = backorder_table(params.model_copy(update={"number_of_systems": number_of_systems}))
    lam_t = params.demand_rate * params.repair_turnaround_time

    assert list(table.columns).index("availability") == list(table.columns).index("expected_backorders") + 1
    for s in table.index:
        direct = 1 - direct_systems_down(lam_t, s, number_of_systems) / number_of_systems
        assert table.loc[s, "availability"] == pytest.approx(direct, abs=1e-12)
    # one system: down whenever anything is backordered
    if number_of_systems == 1:
        assert table["availability"].tolist() == pytest.approx((1 - table["backorder_prob"]).tolist(), abs=1e-12)
    # with lambda*T = 3 above two systems, more expected backorders than systems, but never more systems down
    assert table["availability"].between(0, 1).all()
    assert (table["availability"] >= 1 - table["expected_backorders"] / number_of_systems - 1e-15).all()
    assert (table.loc[0, "availability"] > 1 - table.loc[0, "expected_backorders"] / number_of_systems + 0.1) == (
        number_of_systems <= 2
    )


def test_availability_at_the_table_end_needs_the_recursion_beyond_it(params):
    short = params.model_copy(update={"number_of_systems": 2, "max_stock_level": 1})
    lam_t = params.demand_rate * params.repair_turnaround_time

    table = backorder_table(short)

    assert len(table) == 2
    assert table.loc[1, "availability"] == pytest.approx(1 - direct_systems_down(lam_t, 1, 2) / 2, abs=1e-12)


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


def test_availability_is_left_out_without_a_fleet_size(params):
    assert "availability" not in backorder_table(params).columns


def test_availability_at_raised_precision_is_kept_in_decimal(params):
    params = params.model_copy(update={"number_of_systems": 4})
    doubles = backorder_table(params)

    kept = backorder_table(params, raised_precision=True, decimal_values=True)

    assert all(isinstance(value, Decimal) for value in kept["availability"])
    longer = backorder_table(params.model_copy(update={"max_stock_level": 24}), raised_precision=True, decimal_values=True)
    with localcontext(decimal_context()):
        down = longer["expected_backorders"].to_numpy()[:21] - longer["expected_backorders"].to_numpy()[4:]
        assert (kept["availability"].to_numpy() == 1 - down / 4).all()
    assert kept["availability"].astype(float).tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-14)


def test_plots_return_figures(params):
    table = backorder_table(params)
    fig1 = plot_efficient_curve(table)
    fig2 = plot_metrics_vs_stock(table)
    assert fig1 is not None
    assert fig2 is not None


def test_raw_input_rejects_a_missing_demand_rate_path():
    common = {"repair_turnaround_time": 10.0, "unit_price": 8500.0}
    with pytest.raises(ValueError):
        SingleBaseSingleLRURawInput(**common)  # neither path given
    with pytest.raises(ValueError):
        SingleBaseSingleLRURawInput(  # derived path without number_of_systems
            **common,
            operating_hours_per_system=6.0,
            mtbr_hours=1200.0,
        )


@pytest.mark.parametrize(
    ("mtbr_hours", "warned"), [(1200.0, False), (1205.0, False), (1300.0, True)], ids=["equal", "within 1%", "apart"]
)
def test_several_complete_paths_use_the_first_and_compare_the_others(mtbr_hours, warned):
    # 40 systems * 6 h/day / 1200 h = 0.2 per day, the direct rate
    raw = SingleBaseSingleLRURawInput(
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
    raw = SingleBaseSingleLRURawInput(demand_rate=0.2, repair_turnaround_time=10.0, unit_price=8500.0, **other)

    checks = precompute(raw, resolve(raw))

    (warning,) = [c for c in checks if c.level == "warning"]
    assert "cannot be computed" in warning.finding


def test_paths_are_compared_relative_to_the_used_value():
    # the derived 40 * 30 / 1200 = 1.0 is just over 1% of the used 0.9900001 away, but under 1% of 1.0
    raw = SingleBaseSingleLRURawInput(
        demand_rate=0.9900001,
        operating_hours_per_system=30.0,
        mtbr_hours=1200.0,
        number_of_systems=40,
        repair_turnaround_time=10.0,
        unit_price=8500.0,
    )

    assert any(c.level == "warning" for c in precompute(raw, resolve(raw)))


def test_one_complete_path_is_recorded():
    raw = SingleBaseSingleLRURawInput(demand_rate=0.2, repair_turnaround_time=10.0, unit_price=8500.0)

    checks = precompute(raw, resolve(raw))

    assert checks[0].finding == "The demand rate can be computed from: direct."
    assert checks[0].level == "info"


def test_resolve_direct_demand_rate_converts_units():
    raw = SingleBaseSingleLRURawInput(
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
    raw = SingleBaseSingleLRURawInput(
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
    raw = SingleBaseSingleLRURawInput(number_of_systems=40, repair_turnaround_time=10.0, unit_price=8500.0, **path)

    resolved = resolve(raw)

    assert resolved.demand_rate == pytest.approx(40 * 6.0 / 1200.0)
    assert resolved.number_of_systems == 40


def test_calendar_mtbr_needs_the_fleet_size_and_ignores_operating_hours():
    common = {"repair_turnaround_time": 10.0, "unit_price": 8500.0, "mtbr_calendar_time": 200.0}
    with pytest.raises(ValueError):
        SingleBaseSingleLRURawInput(**common)

    resolved = resolve(SingleBaseSingleLRURawInput(**common, number_of_systems=40, operating_hours_per_system=6.0))

    assert resolved.demand_rate == pytest.approx(40 / 200.0)


def test_calendar_mtbr_that_rounds_to_zero_is_refused_by_name():
    raw = SingleBaseSingleLRURawInput(
        number_of_systems=40, repair_turnaround_time=10.0, unit_price=1.0, mtbr_calendar_time=5e-324, mtbr_calendar_time_unit="hour"
    )

    with pytest.raises(ValueError, match="mtbr_calendar_time is zero"):
        resolve(raw)


def test_resolve_auto_computes_max_stock_level_when_omitted():
    raw = SingleBaseSingleLRURawInput(
        demand_rate=2.0, repair_turnaround_time=1.5, unit_price=100.0
    )
    resolved = resolve(raw)
    lam_t = resolved.demand_rate * resolved.repair_turnaround_time
    table = backorder_table(resolved)
    # horizon should be generous enough that the tail is negligible
    assert table["backorder_prob"].iloc[-1] < 1e-6
    assert resolved.max_stock_level > lam_t


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("fleet", [None, 4, 60])
@pytest.mark.parametrize("demand_rate", [0.09, 0.9, 1.25, 1.299, 12.0])
def test_from_the_pipelines_mean_on_the_rows_are_those_without_the_option(demand_rate, fleet, raised_precision):
    off = SingleBaseSingleLRUInput(
        demand_rate=demand_rate, repair_turnaround_time=10.0, unit_price=3.7, max_stock_level=140, number_of_systems=fleet
    )
    on = off.model_copy(update={"start_at_pipeline_mean": True})
    first = math.floor(demand_rate * 10.0)

    table = backorder_table(on, raised_precision=raised_precision)

    assert table.index[0] == first and table.index[-1] == 140
    pd.testing.assert_frame_equal(
        table, backorder_table(off, raised_precision=raised_precision).loc[first:], check_exact=True
    )
    assert table_rows(on) == len(table)


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: run the full raw -> resolve -> compute -> output
    pipeline and write real files under tests/e2e_output/ for hand
    inspection (input.csv, outputs.xlsx with one sheet per table, and PNG
    charts)."""
    raw = SingleBaseSingleLRURawInput(
        number_of_systems=40,
        operating_hours_per_system=6.0,
        operating_hours_time_unit="day",
        mtbr_hours=120.0,  # low enough that lambda*T=20 fails even the 80% target at s=0
        repair_turnaround_time=10.0,
        repair_turnaround_time_unit="day",
        unit_price=8500.0,
        item_name="hydraulic_pump",
    )
    params = resolve(raw)
    table = backorder_table(params)
    baskets = basket_for_availability_targets(
        table, availability_targets=[0.80, 0.90, 0.95]
    )

    output_dir = write_end_to_end_outputs(
        "single_base_single_lru",
        raw_input=pd.DataFrame([raw.model_dump()]),
        sheets={"backorder_table": table, "availability_targets": baskets},
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "metrics_vs_stock": plot_metrics_vs_stock(table),
        },
    )

    assert (output_dir / "input.csv").exists()
    assert (output_dir / "outputs.xlsx").exists()
    assert (output_dir / "efficient_curve.png").exists()
    assert (output_dir / "metrics_vs_stock.png").exists()
