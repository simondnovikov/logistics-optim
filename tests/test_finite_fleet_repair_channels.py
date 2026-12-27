import math
import subprocess
import sys
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from finite_fleet_repair_channels_cases import small

from logistics_optim.models.finite_fleet_repair_channels import (
    EXAMPLE,
    FiniteFleetRepairChannelsInput,
    analytic_efficient_designs,
    basket_for_availability_targets,
    cheapest_designs,
    compute,
    design_table,
    efficient_designs,
    log_relative_utilizations,
    postcheck,
    precompute,
    resolve,
    table_rows,
)
from logistics_optim.models.finite_fleet_repair_channels.plots import (
    plot_availability,
    plot_designs,
    plot_efficient_curve,
)
from logistics_optim.poisson import decimal_log_integers


def symmetric(systems: int, **update) -> FiniteFleetRepairChannelsInput:
    """Half the removed LRUs to each workshop and half the site's on to the
    depot, repairs five times as fast as removals, every bound 2M."""
    values = {
        "number_of_systems": systems,
        "demand_rate_per_system": 1.0,
        "share_to_site_repair": 0.5,
        "share_site_repair_to_depot": 0.5,
        "site_mean_repair_time": 0.2,
        "depot_mean_repair_time": 0.2,
        "unit_price": 20.0,
        "site_channel_cost": 8.0,
        "depot_channel_cost": 10.0,
        "max_stock_level": 2 * systems,
        "max_site_channels": 2 * systems,
        "max_depot_channels": 2 * systems,
    }
    return FiniteFleetRepairChannelsInput(**(values | update))


def balance_equations(params: FiniteFleetRepairChannelsInput, stock: int, site: int, depot: int) -> dict:
    """The network's continuous-time Markov chain solved directly, without
    the product form: states (n_U, n_B, n_D) summing to M + y, removals at
    mu_U min(n_U, M) routed alpha to B and 1 - alpha to D, site repairs at
    mu_B min(n_B, c_B) routed 1 - beta to U and beta to D, depot repairs at
    mu_D min(n_D, c_D) back to U. Returns n_U's distribution."""
    systems = params.number_of_systems
    total = systems + stock
    states = [(u, b, total - u - b) for u in range(total + 1) for b in range(total + 1 - u)]
    index = {state: i for i, state in enumerate(states)}
    alpha, beta = params.share_to_site_repair, params.share_site_repair_to_depot
    mu_b, mu_d = 1 / params.site_mean_repair_time, 1 / params.depot_mean_repair_time
    generator = np.zeros((len(states), len(states)))

    def move(state, to, rate):
        if rate > 0:
            generator[index[state], index[to]] += rate
            generator[index[state], index[state]] -= rate

    for u, b, d in states:
        removals = params.demand_rate_per_system * min(u, systems)
        if u:
            move((u, b, d), (u - 1, b + 1, d), removals * alpha)
            move((u, b, d), (u - 1, b, d + 1), removals * (1 - alpha))
        if b:
            move((u, b, d), (u + 1, b - 1, d), mu_b * min(b, site) * (1 - beta))
            move((u, b, d), (u, b - 1, d + 1), mu_b * min(b, site) * beta)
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
        small(share_to_site_repair=1.0, share_site_repair_to_depot=0.0),
        small(share_to_site_repair=0.15, share_site_repair_to_depot=1.0, demand_rate_per_system=3.0),
        small(number_of_systems=1, max_stock_level=2),
        small(share_to_site_repair=0.0),
        small(share_to_site_repair=0.0, share_site_repair_to_depot=1.0, max_stock_level=2),
    ],
)
def test_every_design_matches_the_balance_equations_of_the_network(params):
    table = design_table(params)

    for row in table.itertuples():
        direct = balance_equations(params, row.stock_level, row.site_channels, row.depot_channels)
        assert row.expected_backorders == pytest.approx(direct["expected_backorders"], rel=1e-9, abs=1e-12)
        assert row.prob_all_operating == pytest.approx(direct["prob_all_operating"], rel=1e-9, abs=1e-12)
        assert row.availability == pytest.approx(1 - direct["expected_backorders"] / params.number_of_systems)


def test_relative_utilizations_solve_the_traffic_equations():
    params = small()
    x = {node: math.exp(value) for node, value in log_relative_utilizations(params).items()}
    alpha, beta = params.share_to_site_repair, params.share_site_repair_to_depot
    mu = {"U": params.demand_rate_per_system, "B": 1 / params.site_mean_repair_time, "D": 1 / params.depot_mean_repair_time}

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
    params = resolve(EXAMPLE).model_copy(update={"max_stock_level": 5, "max_site_channels": 4, "max_depot_channels": 3})
    kept, kept_work = design_table(params, raised_precision=True), compute.work(params, raised_precision=True)

    monkeypatch.setattr(compute, "KEPT_FACTORS", 0)

    pd.testing.assert_frame_equal(design_table(params, raised_precision=True), kept, check_exact=True)
    assert compute.work(params, raised_precision=True) > kept_work


def test_a_large_reliable_fleet_whose_factors_leave_the_range_of_a_double():
    example = resolve(EXAMPLE)
    update = {"number_of_systems": 1000, "max_stock_level": 1, "max_site_channels": 1, "max_depot_channels": 2}
    params = example.model_copy(update=update | {"demand_rate_per_system": example.demand_rate_per_system / 50})

    doubles, decimals = design_table(params), design_table(params, raised_precision=True)

    for column in ("expected_backorders", "prob_all_operating"):
        assert doubles[column].tolist() == pytest.approx(decimals[column].tolist(), rel=1e-11, abs=0)


def test_a_large_fleet_is_computed_without_overflow_and_agrees_with_decimals():
    params = small(
        number_of_systems=400,
        demand_rate_per_system=0.2,
        site_mean_repair_time=1.0,
        max_stock_level=2,
        max_site_channels=3,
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
    table = design_table(symmetric(5)).set_index(["stock_level", "site_channels", "depot_channels"])

    for (stock, site, depot), row in table.iterrows():
        for step in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]:
            more = (stock + step[0], site + step[1], depot + step[2])
            if more in table.index:
                assert table.loc[more, "expected_backorders"] <= row["expected_backorders"] * (1 + 1e-12)
                assert table.loc[more, "prob_all_operating"] >= row["prob_all_operating"] * (1 - 1e-12)


def test_design_table_holds_the_box_without_more_channels_than_lrus():
    params = small(number_of_systems=2, max_stock_level=2, max_site_channels=5, max_depot_channels=3)

    table = design_table(params)

    expected = [
        (y, b, d)
        for y in range(3)
        for b in range(1, 6)
        for d in range(1, 4)
        if b <= 2 + y and d <= 2 + y
    ]
    assert list(zip(table.stock_level, table.site_channels, table.depot_channels)) == expected
    assert len(table) == table_rows(params)
    np.testing.assert_allclose(
        table.cumulative_cost, 5.0 * table.stock_level + 2.0 * table.site_channels + 3.0 * table.depot_channels
    )


@pytest.mark.parametrize(
    ("systems", "stock", "site", "depot"),
    [(1, 0, 1, 1), (3, 4, 2, 9), (3, 4, 9, 2), (5, 0, 7, 7), (2, 10, 1, 30), (40, 3, 50, 41), (4, 6, 5, 5)],
)
def test_table_rows_counts_the_designs_in_closed_form(systems, stock, site, depot):
    params = small(number_of_systems=systems, max_stock_level=stock, max_site_channels=site, max_depot_channels=depot)

    counted = sum(min(site, systems + y) * min(depot, systems + y) for y in range(stock + 1))

    assert table_rows(params) == counted


def test_table_rows_of_huge_bounds_is_exact_at_once():
    params = small(max_stock_level=10**200, max_site_channels=10**100, max_depot_channels=10**150)

    rows = table_rows(params)

    assert rows > 10**449 and isinstance(rows, int)


def test_efficient_designs_are_those_no_cheaper_design_beats():
    designs = design_table(symmetric(5))

    efficient = efficient_designs(designs)

    kept = set(zip(efficient.stock_level, efficient.site_channels, efficient.depot_channels))
    keys = list(zip(designs.cumulative_cost, designs.expected_backorders, designs.stock_level, designs.site_channels))
    for row, key in zip(designs.itertuples(), keys, strict=True):
        # another design costing no more, with no more backorders, and first in that order
        beaten = any(
            other[0] <= key[0] and other[1] <= key[1] and other < key for other in keys
        )
        assert ((row.stock_level, row.site_channels, row.depot_channels) in kept) == (not beaten)
    assert efficient["cumulative_cost"].is_monotonic_increasing
    assert (efficient["expected_backorders"].diff().iloc[1:] < 0).all()
    assert list(efficient.index) == list(range(len(efficient))) and efficient.index.name == "design"


def test_efficient_designs_keep_the_fewest_spares_among_equal_designs():
    designs = pd.DataFrame(
        {
            "item": "x",
            "stock_level": [1, 0, 0],
            "site_channels": [1, 2, 1],
            "depot_channels": [1, 1, 2],
            "cumulative_cost": [10.0, 10.0, 10.0],
            "expected_backorders": [0.5, 0.5, 0.5],
            "availability": [0.9, 0.9, 0.9],
            "prob_all_operating": [0.6, 0.6, 0.6],
        }
    )

    efficient = efficient_designs(designs)

    assert efficient[["stock_level", "site_channels", "depot_channels"]].values.tolist() == [[0, 1, 2]]


def test_efficient_designs_keep_a_design_whose_backorders_are_nan_and_every_dearer_one():
    designs = pd.DataFrame(
        {
            "item": "x",
            "stock_level": [0, 1, 2, 3],
            "site_channels": 1,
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
        row.Index: balance_equations(params, row.stock_level, row.site_channels, row.depot_channels)["up"]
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
        cheapest_designs(small(max_stock_level=0, max_site_channels=1, max_depot_channels=1), [0.99])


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
def test_no_removals_sent_to_site_repair_is_the_limit_of_few(raised_precision):
    none, few = small(share_to_site_repair=0.0), small(share_to_site_repair=1e-12)

    at_none = design_table(none, raised_precision=raised_precision)
    at_few = design_table(few, raised_precision=raised_precision)

    for column in ("expected_backorders", "prob_all_operating"):
        np.testing.assert_allclose(at_none[column], at_few[column], rtol=1e-9)
    assert (analytic_efficient_designs(none)["site_channels"] == 1).all()
    assert log_relative_utilizations(none)["B"] == -math.inf
    checks = precompute(None, none)
    assert [check.level for check in checks] == ["info"] * len(checks)
    assert any("x_B = 0" in check.finding and "site's channels change nothing" in check.decision for check in checks)


def test_with_no_lru_reaching_the_depot_every_efficient_design_has_one_depot_channel():
    params = small(share_to_site_repair=1.0, share_site_repair_to_depot=0.0)

    efficient = analytic_efficient_designs(params)

    assert (efficient["depot_channels"] == 1).all()
    assert any("none reaches the depot" in check.finding for check in precompute(None, params))


# peak memory of a run growing with the square of M + y was 394 MB here, and grows to
# gigabytes; summed in blocks it stays within this
LARGE_RUN_GROWTH_MB = 150


def test_a_large_run_stays_within_bounded_memory():
    script = """
import resource
from logistics_optim.models.finite_fleet_repair_channels import EXAMPLE, analytic_efficient_designs, resolve
params = resolve(EXAMPLE).model_copy(update={"max_stock_level": 2500, "max_site_channels": 1, "max_depot_channels": 1})
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
analytic_efficient_designs(params)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024)
"""

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert int(result.stdout) < LARGE_RUN_GROWTH_MB


# holding every site channel's 50-digit factors at once grew by 117 MB here
RAISED_RUN_GROWTH_MB = 30


def test_a_wide_raised_precision_run_stays_within_bounded_memory():
    script = """
import resource
from logistics_optim.models.finite_fleet_repair_channels import EXAMPLE, analytic_efficient_designs, resolve
update = {"number_of_systems": 1000, "max_stock_level": 0, "max_site_channels": 1000, "max_depot_channels": 1}
params = resolve(EXAMPLE).model_copy(update=update)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
analytic_efficient_designs(params, raised_precision=True)
print((resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) // 1024)
"""

    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True)

    assert int(result.stdout) < RAISED_RUN_GROWTH_MB


def test_plots_return_figures():
    table = analytic_efficient_designs(small())

    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_designs(table).axes[0].get_lines()] == [
        "Spares, y",
        "Site repair channels, c_B",
        "Depot repair channels, c_D",
    ]
    assert len(plot_availability(table).axes[0].get_lines()) == 2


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
