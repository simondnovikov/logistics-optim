import math
import subprocess
import sys
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.models.finite_fleet_repair_channels import (
    EXAMPLE,
    FiniteFleetRepairChannelsInput,
    FiniteFleetRepairChannelsRawInput,
    analytic_efficient_designs,
    basket_for_availability_targets,
    box,
    cheapest_designs,
    check_computable,
    compute,
    design_table,
    efficient_designs,
    expectations,
    log_relative_utilizations,
    postcheck,
    precompute,
    resolve,
    table_rows,
    work,
)
from logistics_optim.models.finite_fleet_repair_channels.plots import (
    plot_availability,
    plot_designs,
    plot_efficient_curve,
)
from logistics_optim.poisson import decimal_log_integers
from logistics_optim.registry import get_model


def symmetric(systems: int, **update) -> FiniteFleetRepairChannelsInput:
    """Half the failures to each workshop and half the base's on to the
    depot, repairs five times as fast as failures, every bound 2M."""
    values = {
        "number_of_systems": systems,
        "failure_rate": 1.0,
        "share_to_base_repair": 0.5,
        "share_base_repair_to_depot": 0.5,
        "base_mean_repair_time": 0.2,
        "depot_mean_repair_time": 0.2,
        "unit_cost": 20.0,
        "base_channel_cost": 8.0,
        "depot_channel_cost": 10.0,
        "max_stock_level": 2 * systems,
        "max_base_channels": 2 * systems,
        "max_depot_channels": 2 * systems,
    }
    return FiniteFleetRepairChannelsInput(**(values | update))


def small(**update) -> FiniteFleetRepairChannelsInput:
    values = {
        "number_of_systems": 3,
        "failure_rate": 0.7,
        "share_to_base_repair": 0.6,
        "share_base_repair_to_depot": 0.25,
        "base_mean_repair_time": 0.8,
        "depot_mean_repair_time": 1.9,
        "unit_cost": 5.0,
        "base_channel_cost": 2.0,
        "depot_channel_cost": 3.0,
        "max_stock_level": 3,
        "max_base_channels": 4,
        "max_depot_channels": 5,
    }
    return FiniteFleetRepairChannelsInput(**(values | update))


def balance_equations(params: FiniteFleetRepairChannelsInput, stock: int, base: int, depot: int) -> dict:
    """The network's continuous-time Markov chain solved directly, without
    the product form: states (n_U, n_B, n_D) summing to M + y, failures at
    mu_U min(n_U, M) routed alpha to B and 1 - alpha to D, base repairs at
    mu_B min(n_B, c_B) routed 1 - beta to U and beta to D, depot repairs at
    mu_D min(n_D, c_D) back to U. Returns n_U's distribution."""
    systems = params.number_of_systems
    total = systems + stock
    states = [(u, b, total - u - b) for u in range(total + 1) for b in range(total + 1 - u)]
    index = {state: i for i, state in enumerate(states)}
    alpha, beta = params.share_to_base_repair, params.share_base_repair_to_depot
    mu_b, mu_d = 1 / params.base_mean_repair_time, 1 / params.depot_mean_repair_time
    generator = np.zeros((len(states), len(states)))

    def move(state, to, rate):
        if rate > 0:
            generator[index[state], index[to]] += rate
            generator[index[state], index[state]] -= rate

    for u, b, d in states:
        failures = params.failure_rate * min(u, systems)
        if u:
            move((u, b, d), (u - 1, b + 1, d), failures * alpha)
            move((u, b, d), (u - 1, b, d + 1), failures * (1 - alpha))
        if b:
            move((u, b, d), (u + 1, b - 1, d), mu_b * min(b, base) * (1 - beta))
            move((u, b, d), (u, b - 1, d + 1), mu_b * min(b, base) * beta)
        if d:
            move((u, b, d), (u + 1, b, d - 1), mu_d * min(d, depot))
    # pi Q = 0 with the probabilities summing to 1
    system = np.vstack([generator.T, np.ones(len(states))])
    rhs = np.zeros(len(states) + 1)
    rhs[-1] = 1
    pi = np.linalg.lstsq(system, rhs, rcond=None)[0]
    up = np.zeros(total + 1)
    for (u, _, _), p in zip(states, pi, strict=True):
        up[u] += p
    return {
        "expected_backorders": sum((systems - u) * up[u] for u in range(systems)),
        "prob_all_operating": up[systems:].sum(),
        "up": up,
    }


@pytest.mark.parametrize(
    "params",
    [
        small(),
        small(share_to_base_repair=1.0, share_base_repair_to_depot=0.0),
        small(share_to_base_repair=0.15, share_base_repair_to_depot=1.0, failure_rate=3.0),
        small(number_of_systems=1, max_stock_level=2),
        small(share_to_base_repair=0.0),
        small(share_to_base_repair=0.0, share_base_repair_to_depot=1.0, max_stock_level=2),
    ],
)
def test_every_design_matches_the_balance_equations_of_the_network(params):
    table = design_table(params)

    for row in table.itertuples():
        direct = balance_equations(params, row.stock_level, row.base_channels, row.depot_channels)
        assert row.expected_backorders == pytest.approx(direct["expected_backorders"], rel=1e-9, abs=1e-12)
        assert row.prob_all_operating == pytest.approx(direct["prob_all_operating"], rel=1e-9, abs=1e-12)
        assert row.availability == pytest.approx(1 - direct["expected_backorders"] / params.number_of_systems)


def test_relative_utilizations_solve_the_traffic_equations():
    params = small()
    x = {node: math.exp(value) for node, value in log_relative_utilizations(params).items()}
    alpha, beta = params.share_to_base_repair, params.share_base_repair_to_depot
    mu = {"U": params.failure_rate, "B": 1 / params.base_mean_repair_time, "D": 1 / params.depot_mean_repair_time}

    # the traffic equations (6)
    assert mu["U"] * x["U"] == pytest.approx(mu["B"] * x["B"] * (1 - beta) + mu["D"] * x["D"])
    assert mu["B"] * x["B"] == pytest.approx(mu["U"] * x["U"] * alpha)
    assert mu["D"] * x["D"] == pytest.approx(mu["U"] * x["U"] * (1 - alpha) + mu["B"] * x["B"] * beta)
    assert x["B"] == 1


def test_raised_precision_agrees_with_doubles():
    params = symmetric(5)

    doubles = design_table(params)
    decimals = design_table(params, raised_precision=True)

    for column in ("expected_backorders", "availability", "prob_all_operating"):
        np.testing.assert_allclose(decimals[column], doubles[column], rtol=1e-12, atol=1e-15)


@pytest.mark.parametrize("x", ["0", "1", "3.7", "1e-30", "1e200"])
@pytest.mark.parametrize("channels", [1, 4, 40])
def test_the_decimal_factors_are_the_logarithms_of_equation_5(x, channels):
    with localcontext() as context:
        context.prec = 80
        a = [math.prod(min(i, channels) for i in range(1, n + 1)) for n in range(31)]
        expected = [Decimal(x) ** n / a[n] if n else Decimal(1) for n in range(31)]
        with localcontext() as fifty:
            fifty.prec = 50
            factors = [log.exp() for log in compute._decimal_log_factors(Decimal(x), channels, decimal_log_integers(31))]
        assert all(abs(f - e) <= e * Decimal("1e-44") for f, e in zip(factors, expected, strict=True))


def test_factors_kept_or_computed_again_give_the_same_designs(monkeypatch):
    params = resolve(EXAMPLE).model_copy(update={"max_stock_level": 5, "max_base_channels": 4, "max_depot_channels": 3})
    kept, kept_work = design_table(params, raised_precision=True), compute.work(params, raised_precision=True)

    monkeypatch.setattr(compute, "KEPT_FACTORS", 0)

    pd.testing.assert_frame_equal(design_table(params, raised_precision=True), kept, check_exact=True)
    assert compute.work(params, raised_precision=True) > kept_work


def test_a_large_reliable_fleet_whose_factors_leave_the_range_of_a_double():
    example = resolve(EXAMPLE)
    update = {"number_of_systems": 1000, "max_stock_level": 1, "max_base_channels": 1, "max_depot_channels": 2}
    params = example.model_copy(update=update | {"failure_rate": example.failure_rate / 50})

    doubles, decimals = design_table(params), design_table(params, raised_precision=True)

    for column in ("expected_backorders", "prob_all_operating"):
        assert doubles[column].tolist() == pytest.approx(decimals[column].tolist(), rel=1e-11, abs=0)


def test_a_large_fleet_is_computed_without_overflow_and_agrees_with_decimals():
    params = small(
        number_of_systems=400,
        failure_rate=0.2,
        base_mean_repair_time=1.0,
        max_stock_level=2,
        max_base_channels=3,
        max_depot_channels=2,
    )
    # the state with every system operating weighs x_U^M / M!, far below the smallest double
    assert 400 * log_relative_utilizations(params)["U"] - math.lgamma(401) < -1000

    doubles = design_table(params)
    decimals = design_table(params, raised_precision=True)

    assert doubles[["expected_backorders", "prob_all_operating"]].notna().all().all()
    np.testing.assert_allclose(decimals["expected_backorders"], doubles["expected_backorders"], rtol=1e-9)
    np.testing.assert_allclose(decimals["prob_all_operating"], doubles["prob_all_operating"], rtol=1e-9, atol=1e-300)


def test_more_spares_or_channels_never_leave_fewer_systems_operating():
    """Section 5's monotonicity theorem: expected backorders fall and
    P(n_U >= M) rises with y, c_B and c_D."""
    table = design_table(symmetric(5)).set_index(["stock_level", "base_channels", "depot_channels"])

    for (stock, base, depot), row in table.iterrows():
        for step in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            more = (stock + step[0], base + step[1], depot + step[2])
            if more in table.index:
                assert table.loc[more, "expected_backorders"] <= row["expected_backorders"] * (1 + 1e-12)
                assert table.loc[more, "prob_all_operating"] >= row["prob_all_operating"] * (1 - 1e-12)


def test_design_table_holds_the_box_without_more_channels_than_lrus():
    params = small(number_of_systems=2, max_stock_level=2, max_base_channels=5, max_depot_channels=3)

    table = design_table(params)

    expected = [
        (y, b, d)
        for y in range(3)
        for b in range(1, 6)
        for d in range(1, 4)
        if b <= 2 + y and d <= 2 + y
    ]
    assert list(zip(table.stock_level, table.base_channels, table.depot_channels)) == expected
    assert len(table) == table_rows(params)
    np.testing.assert_allclose(
        table.cumulative_cost, 5.0 * table.stock_level + 2.0 * table.base_channels + 3.0 * table.depot_channels
    )


@pytest.mark.parametrize(
    ("systems", "stock", "base", "depot"),
    [(1, 0, 1, 1), (3, 4, 2, 9), (3, 4, 9, 2), (5, 0, 7, 7), (2, 10, 1, 30), (40, 3, 50, 41), (4, 6, 5, 5)],
)
def test_table_rows_counts_the_designs_in_closed_form(systems, stock, base, depot):
    params = small(number_of_systems=systems, max_stock_level=stock, max_base_channels=base, max_depot_channels=depot)

    counted = sum(min(base, systems + y) * min(depot, systems + y) for y in range(stock + 1))

    assert table_rows(params) == counted


def test_table_rows_of_huge_bounds_is_exact_at_once():
    params = small(max_stock_level=10**200, max_base_channels=10**100, max_depot_channels=10**150)

    rows = table_rows(params)

    assert rows > 10**449 and isinstance(rows, int)


def test_efficient_designs_are_those_no_cheaper_design_beats():
    designs = design_table(symmetric(5))

    efficient = efficient_designs(designs)

    kept = set(zip(efficient.stock_level, efficient.base_channels, efficient.depot_channels))
    keys = list(zip(designs.cumulative_cost, designs.expected_backorders, designs.stock_level, designs.base_channels))
    for row, key in zip(designs.itertuples(), keys, strict=True):
        # another design costing no more, with no more backorders, and first in that order
        beaten = any(
            other[0] <= key[0] and other[1] <= key[1] and other < key for other in keys
        )
        assert ((row.stock_level, row.base_channels, row.depot_channels) in kept) == (not beaten)
    assert efficient["cumulative_cost"].is_monotonic_increasing
    assert (efficient["expected_backorders"].diff().iloc[1:] < 0).all()
    assert list(efficient.index) == list(range(len(efficient))) and efficient.index.name == "design"


def test_efficient_designs_keep_the_fewest_spares_among_equal_designs():
    designs = pd.DataFrame(
        {
            "item": "x",
            "stock_level": [1, 0, 0],
            "base_channels": [1, 2, 1],
            "depot_channels": [1, 1, 2],
            "cumulative_cost": [10.0, 10.0, 10.0],
            "expected_backorders": [0.5, 0.5, 0.5],
            "availability": [0.9, 0.9, 0.9],
            "prob_all_operating": [0.6, 0.6, 0.6],
        }
    )

    efficient = efficient_designs(designs)

    assert efficient[["stock_level", "base_channels", "depot_channels"]].values.tolist() == [[0, 1, 2]]


def test_efficient_designs_keep_a_design_whose_backorders_are_nan_and_every_dearer_one():
    designs = pd.DataFrame(
        {
            "item": "x",
            "stock_level": [0, 1, 2, 3],
            "base_channels": 1,
            "depot_channels": 1,
            "cumulative_cost": [1.0, 2.0, 3.0, 4.0],
            "expected_backorders": [2.0, np.nan, 1.0, 0.5],
            "availability": [1 / 3, np.nan, 2 / 3, 5 / 6],
            "prob_all_operating": [0.1, np.nan, 0.2, 0.3],
        }
    )

    efficient = efficient_designs(designs)

    assert efficient["stock_level"].tolist() == [0, 1, 2, 3]
    checks = postcheck(small(), efficient)
    assert "expected_backorders is NaN in 1 of 4 rows, the first at design 1." in [check.finding for check in checks]


def test_cheapest_designs_are_the_cheapest_feasible_by_brute_force():
    params = small(max_stock_level=4)
    table = design_table(params)
    targets = [0.3, 0.6, 0.8]

    result = cheapest_designs(params, targets)

    for target in targets:
        feasible = table[table.prob_all_operating >= target]
        assert result.loc[target, "cumulative_cost"] == feasible.cumulative_cost.min()
        best = feasible[feasible.cumulative_cost == feasible.cumulative_cost.min()].prob_all_operating.max()
        assert result.loc[target, "prob_at_least_3_operating"] == pytest.approx(best)


def test_cheapest_designs_take_other_numbers_of_systems_operating():
    params = small(max_stock_level=4)
    table = design_table(params)
    up = {
        row.Index: balance_equations(params, row.stock_level, row.base_channels, row.depot_channels)["up"]
        for row in table.itertuples()
    }
    at_least_two = np.array([up[i][2:].sum() for i in table.index])
    at_least_one = np.array([up[i][1:].sum() for i in table.index])

    result = cheapest_designs(params, [0.7, 0.9], systems_operating=2, also_required={1: 0.97})

    for target in (0.7, 0.9):
        feasible = table[(at_least_two >= target) & (at_least_one >= 0.97)]
        assert result.loc[target, "cumulative_cost"] == feasible.cumulative_cost.min()
        assert result.loc[target, "prob_at_least_2_operating"] >= target
        assert result.loc[target, "prob_at_least_1_operating"] >= 0.97
    with pytest.raises(ValueError, match="between 1 and number_of_systems"):
        cheapest_designs(params, [0.7], systems_operating=4)


def test_cheapest_designs_refuse_a_second_requirement_on_the_targets_own_systems():
    params = small(max_stock_level=4)

    with pytest.raises(ValueError, match="also_required names 3 systems operating"):
        cheapest_designs(params, [0.5], also_required={3: 0.9})
    with pytest.raises(ValueError, match="also_required names 2 systems operating"):
        cheapest_designs(params, [0.5], systems_operating=2, also_required={2: 0.9, 1: 0.9})


def test_cheapest_designs_refuse_a_target_no_design_in_the_box_meets():
    with pytest.raises(ValueError, match="raise the bounds"):
        cheapest_designs(small(max_stock_level=0, max_base_channels=1, max_depot_channels=1), [0.99])


def test_availability_baskets_are_the_cheapest_efficient_designs_reaching_each_target():
    table = analytic_efficient_designs(resolve(EXAMPLE))

    baskets = basket_for_availability_targets(table, [0.8, 0.9, 0.95])

    for target, basket in baskets.iterrows():
        reaching = table[table.availability >= target]
        assert basket["design"] == reaching.index[0]
        assert basket["cumulative_cost"] == reaching.cumulative_cost.min()
        assert basket["achieved_availability"] >= target
    with pytest.raises(ValueError, match="raise the bounds"):
        basket_for_availability_targets(table.iloc[:3], [0.95])


def test_example_needs_spares_and_channels_for_the_lowest_target():
    table = analytic_efficient_designs(resolve(EXAMPLE))

    lowest = basket_for_availability_targets(table, [0.8]).iloc[0]

    assert lowest["stock_level"] > 0
    assert table.loc[0, "availability"] < 0.8


@pytest.mark.parametrize("raised_precision", [False, True])
def test_no_failures_sent_to_base_repair_is_the_limit_of_few(raised_precision):
    none, few = small(share_to_base_repair=0.0), small(share_to_base_repair=1e-12)

    at_none = design_table(none, raised_precision=raised_precision)
    at_few = design_table(few, raised_precision=raised_precision)

    for column in ("expected_backorders", "prob_all_operating"):
        np.testing.assert_allclose(at_none[column], at_few[column], rtol=1e-9)
    assert (analytic_efficient_designs(none)["base_channels"] == 1).all()
    assert log_relative_utilizations(none)["B"] == -math.inf
    checks = precompute(None, none)
    assert [check.level for check in checks] == ["info"] * len(checks)
    assert any("x_B = 0" in check.finding and "base's channels change nothing" in check.decision for check in checks)


def test_with_no_lru_reaching_the_depot_every_efficient_design_has_one_depot_channel():
    params = small(share_to_base_repair=1.0, share_base_repair_to_depot=0.0)

    efficient = analytic_efficient_designs(params)

    assert (efficient["depot_channels"] == 1).all()
    assert any("none reaches the depot" in check.finding for check in precompute(None, params))


def test_precompute_records_the_paths_defaults_utilizations_and_arithmetic():
    params = resolve(EXAMPLE)

    checks = precompute(EXAMPLE, params)

    assert [check.level for check in checks] == ["info"] * len(checks)
    findings = " ".join(check.finding for check in checks)
    assert "derived path" in " ".join(check.decision for check in checks)
    for bound in ("max_stock_level", "max_base_channels", "max_depot_channels"):
        assert f"{bound} was not given." in findings
    assert "x_U = 20.8333, x_B = 1, x_D = 4.83333" in findings
    assert "carried as its logarithm" in checks[-1].decision
    assert "decimal arithmetic" in precompute(EXAMPLE, params, raised_precision=True)[-1].decision


def test_precompute_records_no_default_for_a_bound_given():
    raw = EXAMPLE.model_copy(update={"max_stock_level": 5, "max_base_channels": 3, "max_depot_channels": 4})

    checks = precompute(raw, resolve(raw))

    assert not any("was not given" in check.finding for check in checks)
    assert not any("exceed number_of_systems" in check.finding for check in checks)


def test_postcheck_flags_values_outside_their_range_and_suggests_raised_precision():
    params = small()
    table = analytic_efficient_designs(params)
    table.loc[0, "availability"] = -2e-16
    table.loc[1, "prob_all_operating"] = 1 + 2e-16

    checks = postcheck(params, table)
    raised = postcheck(params, table, raised_precision=True)

    # the second also puts prob_all_operating above availability
    assert [check.level for check in checks] == ["warning"] * 3
    assert all(check.suggests_raised_precision for check in checks)
    assert not any(check.suggests_raised_precision for check in raised)
    assert [check.level for check in postcheck(params, analytic_efficient_designs(params))] == ["info"]


def test_postcheck_warns_of_missing_values_and_of_all_operating_above_availability():
    params = small()
    table = analytic_efficient_designs(params)
    table.loc[2, "expected_backorders"] = np.nan
    table.loc[1, "prob_all_operating"] = table.loc[1, "availability"] + 1e-9

    checks = postcheck(params, table)

    assert [check.level for check in checks] == ["warning", "warning"]
    assert "expected_backorders is NaN in 1 of" in checks[0].finding and not checks[0].suggests_raised_precision
    assert "prob_all_operating is above availability" in checks[1].finding and checks[1].suggests_raised_precision
    table.loc[1, "prob_all_operating"] = table.loc[1, "availability"] + 1e-13
    assert len(postcheck(params, table)) == 1
    table.loc[1, "prob_all_operating"] = table.loc[1, "availability"] + 1e-9
    raised = postcheck(params, table, raised_precision=True)
    assert "prob_all_operating is above availability" in raised[1].finding
    assert "Report the input" in raised[1].decision and not raised[1].suggests_raised_precision


def test_channel_bounds_above_every_lru_cost_no_work_and_are_recorded():
    params = small(max_stock_level=2)
    ceiling = params.number_of_systems + params.max_stock_level
    clamped = params.model_copy(update={"max_base_channels": ceiling, "max_depot_channels": ceiling})
    huge = params.model_copy(update={"max_base_channels": 10**9, "max_depot_channels": 10**9})

    assert box(huge) == (2, ceiling, ceiling)
    assert work(huge) == work(clamped)
    assert table_rows(huge) == table_rows(clamped)
    pd.testing.assert_frame_equal(design_table(huge), design_table(clamped))
    assert any("are lowered to it" in check.decision for check in precompute(None, huge))


# peak memory of a run growing with the square of M + y was 394 MB here, and grows to
# gigabytes; summed in blocks it stays within this
LARGE_RUN_GROWTH_MB = 150


def test_a_large_run_stays_within_bounded_memory():
    script = """
import resource
from logistics_optim.models.finite_fleet_repair_channels import EXAMPLE, analytic_efficient_designs, resolve
params = resolve(EXAMPLE).model_copy(update={"max_stock_level": 2500, "max_base_channels": 1, "max_depot_channels": 1})
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
analytic_efficient_designs(params)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024)
"""

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert int(result.stdout) < LARGE_RUN_GROWTH_MB


# holding every base channel's 50-digit factors at once grew by 117 MB here
RAISED_RUN_GROWTH_MB = 30


def test_a_wide_raised_precision_run_stays_within_bounded_memory():
    script = """
import resource
from logistics_optim.models.finite_fleet_repair_channels import EXAMPLE, analytic_efficient_designs, resolve
update = {"number_of_systems": 1000, "max_stock_level": 0, "max_base_channels": 1000, "max_depot_channels": 1}
params = resolve(EXAMPLE).model_copy(update=update)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
analytic_efficient_designs(params, raised_precision=True)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024)
"""

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert int(result.stdout) < RAISED_RUN_GROWTH_MB


def test_resolve_converts_every_time_to_days_and_derives_the_failure_rate():
    raw = FiniteFleetRepairChannelsRawInput(
        number_of_systems=10,
        arrival_rate=3.0,
        arrival_rate_time_unit="week",
        share_to_base_repair=0.4,
        share_base_repair_to_depot=0.1,
        base_mean_repair_time=36.0,
        base_mean_repair_time_unit="hour",
        depot_mean_repair_time=2.0,
        depot_mean_repair_time_unit="week",
        unit_cost=1.0,
        base_channel_cost=2.0,
        depot_channel_cost=3.0,
        max_stock_level=7,
        max_base_channels=4,
        max_depot_channels=6,
    )

    params = resolve(raw)

    assert params.failure_rate == pytest.approx(3.0 / 7 / 10)
    assert params.base_mean_repair_time == pytest.approx(1.5)
    assert params.depot_mean_repair_time == pytest.approx(14.0)
    assert (params.max_stock_level, params.max_base_channels, params.max_depot_channels) == (7, 4, 6)


def test_default_bounds_are_model_1s_horizon_on_the_pipeline_and_loads():
    params = resolve(EXAMPLE)
    rate = 24 * 3.0 / 150.0
    base_load, depot_load = rate * 0.6 * 4.0, rate * (0.4 + 0.6 * 0.3) * 20.0

    def horizon(load: float) -> int:
        return math.ceil(load + 10 * math.sqrt(load) + 10)

    assert params.max_stock_level == horizon(base_load + depot_load)
    assert params.max_base_channels == horizon(base_load)
    assert params.max_depot_channels == min(horizon(depot_load), 24 + params.max_stock_level)


def test_a_workshop_no_lru_reaches_defaults_to_one_channel():
    raw = EXAMPLE.model_copy(update={"share_to_base_repair": 1.0, "share_base_repair_to_depot": 0.0})

    params = resolve(raw)

    assert params.max_depot_channels == 1 and params.max_base_channels > 1
    assert any("no failed LRU reaches the depot" in check.decision for check in precompute(raw, params))


def test_a_channel_default_is_capped_at_the_most_lrus_in_repair():
    raw = EXAMPLE.model_copy(update={"max_stock_level": 0, "number_of_systems": 2, "utilization_per_system": 36.0})

    params = resolve(raw)

    assert params.max_base_channels == params.max_depot_channels == 2


def huge_load(**update) -> FiniteFleetRepairChannelsRawInput:
    """Three systems whose base load, failure rate times repair time, is
    1e200 * 1e200 / 2: infinite in doubles, though each input is finite."""
    values = {
        "item_name": "pump",
        "number_of_systems": 3,
        "arrival_rate": 1e200,
        "share_to_base_repair": 0.5,
        "share_base_repair_to_depot": 0.2,
        "base_mean_repair_time": 1e200,
        "depot_mean_repair_time": 2.0,
        "unit_cost": 1.0,
        "base_channel_cost": 1.0,
        "depot_channel_cost": 1.0,
    }
    return FiniteFleetRepairChannelsRawInput(**(values | update))


def test_an_infinite_load_needs_no_default_when_every_bound_is_given():
    raw = huge_load(max_stock_level=3, max_base_channels=2, max_depot_channels=2)

    params = resolve(raw)

    assert (params.max_stock_level, params.max_base_channels, params.max_depot_channels) == (3, 2, 2)
    assert not analytic_efficient_designs(params).empty
    assert not any("was not given" in check.finding for check in precompute(raw, params))


def test_an_infinite_load_sets_its_channels_to_every_lru_in_repair():
    raw = huge_load(max_stock_level=3)

    params = resolve(raw)

    assert params.max_base_channels == params.max_depot_channels == 3 + 3
    decisions = [check.decision for check in precompute(raw, params) if "channels was not given" in check.finding]
    assert "It is set to 6: the base's load" in decisions[0] and "not finite in doubles" in decisions[0]
    assert "Model 1's horizon on the depot's load" in decisions[1]


def test_an_infinite_pipeline_cannot_set_the_stock_bound():
    with pytest.raises(ValueError, match="pump: .* so max_stock_level cannot be set from it; give it"):
        resolve(huge_load(max_base_channels=2, max_depot_channels=2))


@pytest.mark.parametrize(
    "update, name",
    [
        ({"share_to_base_repair": 0.0, "base_mean_repair_time": 1e308, "base_mean_repair_time_unit": "year"},
         "base_mean_repair_time"),
        ({"depot_mean_repair_time": 5e-324, "depot_mean_repair_time_unit": "hour"}, "depot_mean_repair_time"),
    ],
)
@pytest.mark.parametrize("bounds", [{}, {"max_stock_level": 2, "max_base_channels": 1, "max_depot_channels": 2}])
def test_a_rate_or_time_out_of_range_in_days_is_refused_naming_it(update, name, bounds):
    raw = huge_load(**({"arrival_rate": 1.0, "base_mean_repair_time": 1.0} | update | bounds))

    with pytest.raises(ValueError, match=f"pump: {name} is not a positive finite number once converted to days"):
        resolve(raw)
    with pytest.raises(ValueError, match=f"pump: {name} is not a positive finite number"):
        raw.precompute_checks()


@pytest.mark.parametrize(
    "update, columns",
    [
        ({"arrival_rate": 1e308, "arrival_rate_time_unit": "hour"}, "arrival_rate \\(the direct path\\)"),
        ({"arrival_rate": 5e-324}, "arrival_rate \\(the direct path\\)"),
        (
            {"arrival_rate": None, "mtbr_calendar_time": 1e308, "mtbr_calendar_time_unit": "year"},
            "mtbr_calendar_time, number_of_systems \\(the calendar path\\)",
        ),
        (
            {"arrival_rate": None, "utilization_per_system": 1e308, "mtbr_hours": 1e-300},
            "utilization_per_system, mtbr_hours, number_of_systems \\(the derived path\\)",
        ),
    ],
)
@pytest.mark.parametrize("bounds", [{}, {"max_stock_level": 2, "max_base_channels": 1, "max_depot_channels": 2}])
def test_a_failure_rate_out_of_range_is_refused_naming_its_columns(update, columns, bounds):
    raw = huge_load(**({"base_mean_repair_time": 1.0} | update | bounds))

    with pytest.raises(ValueError, match=f"pump: the failure rate of one system per day, from {columns}, is not a"):
        resolve(raw)


def test_a_load_that_underflows_is_not_taken_for_a_workshop_no_lru_reaches():
    raw = huge_load(arrival_rate=1e-200, base_mean_repair_time=1e-200, depot_mean_repair_time=1e-200)

    params = resolve(raw)

    # Model 1's horizon on a load of 0, not the 1 channel of a workshop no LRU is routed to
    assert params.max_base_channels == params.max_depot_channels == 10
    decisions = " ".join(check.decision for check in raw.precompute_checks())
    assert "no failed LRU reaches" not in decisions
    assert "base repair under the same assumptions (0)" in decisions and "the depot's load (0)" in decisions


def test_no_failure_sent_to_base_repair_is_a_valid_raw_input():
    raw = EXAMPLE.model_copy(update={"share_to_base_repair": 0.0})
    field = FiniteFleetRepairChannelsRawInput.model_fields["share_to_base_repair"]

    assert not analytic_efficient_designs(resolve(raw)).empty
    assert "above 0" not in field.description


def test_a_box_no_array_can_hold_is_refused_naming_the_item():
    # a workshop load of about 1e300, finite, sets max_stock_level to about that
    raw = huge_load(arrival_rate=1e150, base_mean_repair_time=1e150)
    params = resolve(raw)

    assert params.max_stock_level > 10**299 and work(params) == math.inf
    for run in (
        lambda: precompute(raw, params),
        lambda: analytic_efficient_designs(params),
        lambda: cheapest_designs(params, [0.9]),
        lambda: expectations(params, {}),
    ):
        with pytest.raises(ValueError, match="pump: the network's 5e\\+299 states .* and the box's over"):
            run()


def test_a_box_is_refused_for_its_designs_or_its_states_alone():
    designs = small(max_stock_level=2 * 10**6, max_base_channels=10**9, max_depot_channels=10**9)
    states = small(max_stock_level=2**62, max_base_channels=1, max_depot_channels=1)
    fleet = small(number_of_systems=2**62)

    with pytest.raises(ValueError, match="item: the box's 8e\\+18 designs .* are more than"):
        check_computable(designs)
    with pytest.raises(ValueError, match="item: the network's 4.61e\\+18 states .* are more than"):
        check_computable(states)
    with pytest.raises(ValueError, match="number_of_systems \\(4.61e\\+18\\) is more than"):
        check_computable(fleet)
    # within the limit: refused, if at all, by the machine's memory
    check_computable(small(max_stock_level=10**5, max_base_channels=10**5, max_depot_channels=10**5))


def test_a_box_is_refused_from_half_the_address_space():
    # 3 systems + y + 1 states of 8 bytes; numpy itself refuses from just below the whole of it
    at_limit = 2**59 - 5

    check_computable(small(max_stock_level=at_limit, max_base_channels=1, max_depot_channels=1))
    for stock in (at_limit + 1, 2**60 - 64):
        with pytest.raises(ValueError, match="item: the network's .* states"):
            check_computable(small(max_stock_level=stock, max_base_channels=1, max_depot_channels=1))


@pytest.mark.parametrize("dropped", ["share_to_base_repair", "base_mean_repair_time", "base_channel_cost"])
def test_required_columns_are_required(dropped):
    values = EXAMPLE.model_dump(exclude={dropped})

    with pytest.raises(ValidationError):
        FiniteFleetRepairChannelsRawInput(**values)


def test_a_failure_rate_needs_one_complete_path():
    values = EXAMPLE.model_dump(exclude={"mtbr_hours"})

    with pytest.raises(ValidationError, match="give arrival_rate"):
        FiniteFleetRepairChannelsRawInput(**values)


def test_the_example_reads_back_from_its_sheet():
    layout = get_model("finite_fleet_repair_channels").tabular

    frames = layout.to_frames(EXAMPLE)

    assert list(frames) == ["items"] and len(frames["items"]) == 1
    assert layout.from_frames(frames) == EXAMPLE


def test_plots_return_figures():
    table = analytic_efficient_designs(small())

    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_designs(table).axes[0].get_lines()] == [
        "Spares, y",
        "Base repair channels, c_B",
        "Depot repair channels, c_D",
    ]
    assert len(plot_availability(table).axes[0].get_lines()) == 2


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_mean_the_designs_are_the_efficient_ones_with_no_fewer_spares(raised_precision):
    # 3 x 0.7 failures a day, each 0.48 days at the base and 1.045 at the depot: 3.2 units
    params = small(max_stock_level=6)
    on = params.model_copy(update={"start_at_pipeline_mean": True})
    designs = design_table(params, raised_precision=raised_precision)
    designs = designs[designs["stock_level"] >= 3]

    table = analytic_efficient_designs(on, raised_precision=raised_precision)

    pd.testing.assert_frame_equal(table, efficient_designs(designs), check_exact=True)
    first = table.iloc[0]
    assert (first["stock_level"], first["base_channels"], first["depot_channels"]) == (3, 1, 1)
    assert first["cumulative_cost"] == 3 * 5.0 + 2.0 + 3.0
    assert table_rows(on) == len(designs) < table_rows(params)


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> every design of the box, the
    efficient ones, the availability baskets and the source's cheapest
    designs for P(every system operating) -> outputs, written to real files
    for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    designs = design_table(params)
    table = efficient_designs(designs)
    baskets = basket_for_availability_targets(table, [0.80, 0.90, 0.95])
    cheapest = cheapest_designs(params, [0.5, 0.8, 0.9], also_required={math.ceil(0.9 * params.number_of_systems): 0.98})

    output_dir = write_end_to_end_outputs(
        "finite_fleet_repair_channels",
        raw_input=pd.DataFrame([raw_input.model_dump()]),
        sheets={
            "efficient_designs": table,
            "availability_targets": baskets,
            "cheapest_designs": cheapest,
            "checks": pd.DataFrame([vars(check) for check in [*precompute(raw_input, params), *postcheck(params, table)]]),
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "designs": plot_designs(table),
            "availability": plot_availability(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "designs.png", "availability.png"):
        assert (output_dir / name).exists()
