import decimal
import math
from decimal import Decimal, localcontext

import pandas as pd
import pytest
import single_site_single_lru_cases as cases
from e2e_helpers import write_end_to_end_outputs
from single_site_single_lru_cases import beyond_doubles, paper_recursion

from logistics_optim.models.single_site_single_lru import (
    SingleSiteSingleLRUInput,
    SingleSiteSingleLRURawInput,
    backorder_table,
    basket_for_availability_targets,
    basket_for_target,
    check_computable,
    optimal_stock_level,
    precompute,
    resolve,
    table_rows,
)
from logistics_optim.models.single_site_single_lru.compute import decimal_context
from logistics_optim.models.single_site_single_lru.plots import (
    plot_efficient_curve,
    plot_metrics_vs_stock,
)

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params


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


@pytest.mark.parametrize(
    ("lam_t", "s_max"),
    [(0.001, 15), (3.0, 40), (20.0, 80), (300.0, 600), (500.0, 800), (709.0, 1100), (2400.0, 3000), (50000.0, 53000)],
)
def test_table_in_doubles_matches_the_recursion_in_high_precision(lam_t, s_max):
    table = backorder_table(
        SingleSiteSingleLRUInput(demand_rate=lam_t, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=s_max)
    )
    expected = paper_recursion(lam_t, s_max)

    for column in expected.columns:
        # every row within its own size, however far past the mean; entries below 1e-300 lose digits to
        # the double's own range
        assert table[column].to_numpy() == pytest.approx(expected[column].to_numpy(), rel=1e-12, abs=1e-300), column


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


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("fleet", [None, 4, 60])
@pytest.mark.parametrize("demand_rate", [0.09, 0.9, 1.25, 1.299, 12.0])
def test_from_the_pipelines_mean_on_the_rows_are_those_without_the_option(demand_rate, fleet, raised_precision):
    off = SingleSiteSingleLRUInput(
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
    raw = SingleSiteSingleLRURawInput(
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
        "single_site_single_lru",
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
