"""Model 2: the availability, precision, limits and the checks made before and after the computation."""

import itertools
import math
import random
from decimal import localcontext

import numpy as np
import pandas as pd
import pytest
import single_site_multi_lru_cases as cases

from logistics_optim.availability import (
    aircraft_availability,
    log_aircraft_availability,
)
from logistics_optim.checks import out_of_range
from logistics_optim.models.single_site_multi_lru import (
    LRUItem,
    SingleSiteMultiLRUInput,
    analytic_efficient_solutions,
    basket_for_availability_targets,
    compute,
    efficient_solutions,
    item_tables,
    postcheck,
    precompute,
    table_rows,
)
from logistics_optim.models.single_site_single_lru import compute as model_1_compute
from logistics_optim.models.single_site_single_lru.compute import (
    decimal_context,
    default_max_stock_level,
)

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def poisson_ebo(mean: float, s: int) -> float:
    return sum((k - s) * poisson_pmf(mean, k) for k in range(s + 1, s + 80))


def holes_distribution(mean: float, stock: int, systems: int) -> dict[int, float]:
    """The probability of each set of systems (a bitmask) missing the item:
    B = (X - stock)+ backorders for a Poisson X, put on min(B, systems)
    systems chosen at random, one hole a system."""
    masks: dict[int, float] = {}
    for x in range(stock + 80):
        holes = min(max(x - stock, 0), systems)
        chosen = list(itertools.combinations(range(systems), holes))
        for systems_hit in chosen:
            mask = sum(1 << system for system in systems_hit)
            masks[mask] = masks.get(mask, 0.0) + poisson_pmf(mean, x) / len(chosen)
    return masks


def systems_up_by_enumeration(params: SingleSiteMultiLRUInput, stock: dict[str, int]) -> float:
    """The expected fraction of systems missing no item, every set of holes
    of every item enumerated, the items' backorders independent."""
    systems = params.number_of_systems
    per_item = [
        holes_distribution(item.demand_rate * item.repair_turnaround_time, stock[item.item_name], systems)
        for item in params.items
    ]
    up = 0.0
    for combination in itertools.product(*(distribution.items() for distribution in per_item)):
        missing = 0
        probability = 1.0
        for mask, p in combination:
            missing |= mask
            probability *= p
        up += probability * (systems - missing.bit_count())
    return up / systems


def test_availability_is_the_expected_share_of_systems_missing_no_item():
    params = SingleSiteMultiLRUInput(
        items=[
            LRUItem(item_name="engine", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=100.0, max_stock_level=5),
            LRUItem(item_name="pump", demand_rate=0.3, repair_turnaround_time=2.0, unit_price=60.0, max_stock_level=5),
            LRUItem(item_name="sensor", demand_rate=2.0, repair_turnaround_time=0.2, unit_price=20.0, max_stock_level=5),
        ],
        cost_cap=1000.0,
        number_of_systems=3,
    )
    table = analytic_efficient_solutions(params)
    assert len(table) > 10

    for step, row in table.iterrows():
        stock = {item.item_name: int(row[f"stock_level_{item.item_name}"]) for item in params.items}
        enumerated = systems_up_by_enumeration(params, stock)
        # the formula counts B / N empty slots of an item also where B > N; the enumeration cannot,
        # so it is above the formula by at most each item's E[(B - N)+] / N
        beyond = sum(
            poisson_ebo(item.demand_rate * item.repair_turnaround_time, stock[item.item_name] + 3) / 3
            for item in params.items
        )
        assert -1e-12 <= enumerated - row["availability"] <= beyond + 1e-12, step
        if beyond < 1e-13:
            assert row["availability"] == pytest.approx(enumerated, abs=1e-12), step
    # above 1 - EBO / N: two backorders on one system hold down one system
    assert (table["availability"] >= 1 - table["expected_backorders"] / 3 - 1e-15).all()
    assert table.loc[0, "availability"] > 1 - table.loc[0, "expected_backorders"] / 3 + 0.1


def test_availability_is_left_out_without_a_fleet_size(params):
    assert "availability" not in analytic_efficient_solutions(params).columns
    assert "availability" not in efficient_solutions(item_tables(params), params.cost_cap).columns
    with pytest.raises(ValueError, match="no availability column"):
        basket_for_availability_targets(analytic_efficient_solutions(params), [0.9])


def test_availability_lookups_read_the_availability_column(params):
    params = params.model_copy(update={"number_of_systems": 5})
    table = analytic_efficient_solutions(params)

    baskets = basket_for_availability_targets(table, [0.5, 0.8, 0.9, 0.95, 0.99])

    for target, basket in baskets.iterrows():
        meeting = table[table["availability"] >= target]
        assert basket["step"] == meeting.index[0]
        assert basket["achieved_availability"] == table.loc[basket["step"], "availability"]
    # the product is above 1 - EBO / N, so some target is met at an earlier step than that would give
    by_ebo = [table.index[1 - table["expected_backorders"] / 5 >= target][0] for target in baskets.index]
    assert (baskets["step"] <= by_ebo).all() and (baskets["step"] < by_ebo).any()


def test_availability_is_blank_where_an_item_has_more_expected_backorders_than_systems(params):
    # engine: lambda*T = 3 expected backorders with no stock, above 2 systems
    params = params.model_copy(update={"number_of_systems": 2})
    table = analytic_efficient_solutions(params)

    blank = table["availability"].isna()
    engine_short = table["stock_level_engine"].map(item_tables(params)["engine"]["expected_backorders"]) > 2
    assert blank.tolist() == engine_short.tolist()
    assert blank.iloc[0] and not blank.all()
    checks = postcheck(params, table)
    assert [check.level for check in checks] == ["info", "warning"]
    assert f"blank in {int(blank.sum())} of {len(table)} steps" in checks[1].finding
    assert basket_for_availability_targets(table, [0.01]).iloc[0]["step"] > blank[blank].index[-1]


def test_the_lookup_follows_the_allocation_not_the_cheapest_stock_reaching_the_target():
    params = SingleSiteMultiLRUInput(
        items=[
            LRUItem(item_name="a", demand_rate=1.0, repair_turnaround_time=3.0, unit_price=1.0, max_stock_level=12),
            LRUItem(item_name="b", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=5.0, max_stock_level=12),
            LRUItem(item_name="c", demand_rate=1.0, repair_turnaround_time=0.5, unit_price=2.0, max_stock_level=12),
        ],
        cost_cap=200.0,
        number_of_systems=4,
    )
    tables = item_tables(params)
    stocks = list(itertools.product(range(13), repeat=3))
    backorders = pd.DataFrame(
        {name: tables[name]["expected_backorders"].loc[[s[i] for s in stocks]].to_numpy() for i, name in enumerate("abc")}
    )
    reaching = aircraft_availability(backorders, 4) >= 0.8
    cheapest = min(s[0] * 1.0 + s[1] * 5.0 + s[2] * 2.0 for s, ok in zip(stocks, reaching, strict=True) if ok)

    basket = basket_for_availability_targets(analytic_efficient_solutions(params), [0.8]).iloc[0]

    assert (basket["cumulative_cost"], cheapest) == (12.0, 11.0)


def test_aircraft_availability_takes_each_item_to_its_quantity_per_system():
    backorders = pd.DataFrame({"a": [1.0, 0.0, 5.0], "b": [0.5, 0.0, 0.0]})

    availability = aircraft_availability(backorders, 2, {"a": 2})

    assert availability.iloc[0] == pytest.approx((1 - 1.0 / 4) ** 2 * (1 - 0.5 / 2))
    assert availability.iloc[1] == 1.0
    assert math.isnan(availability.iloc[2])
    assert availability.name == "availability"
    with pytest.raises(ValueError, match="no column for"):
        aircraft_availability(backorders, 2, {"c": 2})


def test_the_product_over_items_is_carried_as_a_sum_of_logarithms():
    backorders = pd.DataFrame({"a": [1.0, 1e-30, 5.0], "b": [0.5, 1e-30, 0.0]})

    log = log_aircraft_availability(backorders, 2, {"a": 2})

    assert log.iloc[0] == pytest.approx(2 * math.log1p(-1.0 / 4) + math.log1p(-0.5 / 2), rel=1e-15)
    # far below what 1 - x holds in doubles
    assert log.iloc[1] == pytest.approx(-2 * 1e-30 / 4 - 1e-30 / 2, rel=1e-15)
    assert math.isnan(log.iloc[2])
    assert log.name == "log_availability"
    assert (aircraft_availability(backorders, 2, {"a": 2}).iloc[:2] == np.exp(log.iloc[:2])).all()


def with_rotor(demand_rate: float, max_stock_level: int) -> SingleSiteMultiLRUInput:
    items = [
        LRUItem(item_name="pump", demand_rate=2.0, repair_turnaround_time=1.0, unit_price=10.0, max_stock_level=5),
        LRUItem(
            item_name="rotor", demand_rate=demand_rate, repair_turnaround_time=1.0, unit_price=10.0,
            max_stock_level=max_stock_level,
        ),
    ]
    return SingleSiteMultiLRUInput(items=items, cost_cap=1e9)


def test_item_beyond_the_old_double_range_is_computed_in_doubles():
    params = with_rotor(1000.0, 1300)

    table = analytic_efficient_solutions(params)
    (rotor,) = [check for check in precompute(None, params) if check.item == "rotor"]

    assert rotor.level == "info"
    assert rotor.finding.startswith("demand_rate * repair_turnaround_time is 1000; every row's ")
    assert rotor.decision == "The table is computed in double precision."
    assert table["expected_backorders"].iloc[0] == pytest.approx(1002.0)
    bought_out = sum(item["expected_backorders"].iloc[-1] for item in item_tables(params).values())
    assert table["expected_backorders"].iloc[-1] == pytest.approx(bought_out, abs=1e-9)
    assert 0 < bought_out < 0.05
    assert table["stock_level_rotor"].iloc[-1] == 1300
    assert (table["expected_backorders"].diff().dropna() <= 1e-12).all()


def test_no_warning_for_items_within_the_double_range(params):
    assert [check.level for check in precompute(None, params)] == ["info"] * (len(params.items) + 1)


def test_precompute_says_item_tables_stay_in_decimal_only_when_raised():
    params = with_rotor(1000.0, 1300)

    rotor = [check.decision for check in precompute(None, params) if check.item == "rotor"]
    raised = [check.decision for check in precompute(None, params, raised_precision=True) if check.item != "all items"]

    assert rotor == ["The table is computed in double precision."]
    assert raised and all(decision.endswith("kept in it.") for decision in raised)


def test_raised_precision_keeps_the_running_total_in_decimal_arithmetic():
    params = with_rotor(1000.0, 1300)

    doubles = analytic_efficient_solutions(params)
    raised = analytic_efficient_solutions(params, raised_precision=True)

    assert raised["item_purchased"].tolist() == doubles["item_purchased"].tolist()
    assert raised["expected_backorders"].dtype == float
    with localcontext(decimal_context()):
        tables = item_tables(params, raised_precision=True)
        bought_out = sum(table["expected_backorders"].iloc[-1] for table in tables.values())
    assert raised["expected_backorders"].iloc[-1] == float(bought_out)
    (check,) = postcheck(params, raised, raised_precision=True)
    assert check.level == "info"


def test_postcheck_flags_a_negative_running_total_and_suggests_raised_precision(params):
    table = analytic_efficient_solutions(params)
    table.loc[table.index[-1], "expected_backorders"] = -1.7e-13

    (check,) = postcheck(params, table)

    assert check.level == "warning" and check.suggests_raised_precision
    assert check.finding.startswith("expected_backorders is outside its valid range (at least 0) in 1 of")


def test_items_bought_to_their_horizon_leave_no_negative_quotients_in_doubles():
    # with Model 1's tables as the recursions in doubles, these gave negative quotients near the horizons
    items = [
        LRUItem(item_name=name, demand_rate=rate, repair_turnaround_time=1.0, unit_price=cost, max_stock_level=default_max_stock_level(rate))
        for name, rate, cost in [("pump", 20.0, 8500.0), ("module", 10.0, 3000.0), ("pod", 48.0, 500.0)]
    ]
    params = SingleSiteMultiLRUInput(items=items, cost_cap=1e12)
    doubles = analytic_efficient_solutions(params)
    raised = analytic_efficient_solutions(params, raised_precision=True)

    assert not (doubles["marginal_value"] < 0).any()
    assert [check.level for check in postcheck(params, doubles)] == ["info"]
    assert [check.level for check in postcheck(params, raised, raised_precision=True)] == ["info"]


def test_postcheck_flags_a_negative_quotient_and_suggests_raised_precision(params):
    table = analytic_efficient_solutions(params)
    table.loc[table.index[-1], "marginal_value"] = -1e-17

    (check,) = postcheck(params, table)

    assert check.level == "warning" and check.suggests_raised_precision
    assert check.finding.startswith("marginal_value is outside its valid range")


def test_out_of_range_reports_an_upper_bound_alone():
    (finding,) = out_of_range(pd.DataFrame({"x": [1.0, 5.0]}), {"x": (None, 2.0)})

    assert finding.startswith("x is outside its valid range (at most 2) in 1 of 2 rows")


def test_raised_precision_does_not_change_the_float_algorithm_on_float_tables(params):
    tables = item_tables(params)

    assert all(isinstance(table.loc[0, "backorder_prob"], float) for table in tables.values())
    pd.testing.assert_frame_equal(
        efficient_solutions(tables, params.cost_cap), analytic_efficient_solutions(params), check_exact=True
    )


@pytest.mark.parametrize(
    "function",
    [
        lambda params: analytic_efficient_solutions(params, raised_precision=True),
        lambda params: item_tables(params, raised_precision=True),
        lambda params: precompute(None, params, raised_precision=True),
    ],
)
def test_item_beyond_raised_precision_is_refused_by_name_before_any_table_is_computed(monkeypatch, function):
    def computed(params, **_):
        raise AssertionError(f"{params.item_name} was tabulated")

    monkeypatch.setattr(model_1_compute, "backorder_columns", computed)
    with pytest.raises(ValueError, match="rotor: .* is above 1e\\+49"):
        function(with_rotor(1e50, 5))


@pytest.mark.parametrize("demand_rate", [1e16, 1e50])
def test_item_beyond_2_to_the_53_is_computed_in_doubles(demand_rate):
    params = with_rotor(demand_rate, 5)

    assert all(check.level == "info" for check in precompute(None, params))
    assert analytic_efficient_solutions(params)["expected_backorders"].iloc[0] == pytest.approx(demand_rate + 2.0)


def test_table_rows_bounds_the_table_without_computing_it(params):
    assert len(analytic_efficient_solutions(params)) <= table_rows(params) <= 20 + 15 + 20 + 1
    uncapped = params.model_copy(update={"cost_cap": 1e9})
    assert len(analytic_efficient_solutions(uncapped)) == table_rows(uncapped) == 20 + 15 + 20 + 1


def test_table_rows_counts_what_the_cost_cap_buys():
    items = [
        LRUItem(item_name=f"part{k}", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=100.0, max_stock_level=50)
        for k in range(300)
    ]
    params = SingleSiteMultiLRUInput(items=items, cost_cap=1000.0)
    assert table_rows(params) <= 1000.0 / 100.0 + 3
    assert len(analytic_efficient_solutions(params)) <= table_rows(params)


@pytest.mark.parametrize(
    ("price", "cap", "most"), [(1e160, 1e161, 13), (1e199, 1e200, 13), (1e300, 1.7e308, 25), (1e-300, 1e10, 25)]
)
def test_table_rows_and_work_take_extreme_prices_and_caps(price, cap, most):
    items = [
        LRUItem(item_name=f"part{k}", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=price, max_stock_level=12)
        for k in range(2)
    ]
    params = SingleSiteMultiLRUInput(items=items, cost_cap=cap)
    assert len(analytic_efficient_solutions(params)) <= table_rows(params) <= most
    assert compute.work(params) > 0


def test_table_rows_bounds_random_tables_at_both_precisions():
    rng = random.Random(5)
    for _ in range(100):
        items = [
            LRUItem(
                item_name=f"i{j}",
                demand_rate=10 ** rng.uniform(-2, 1),
                repair_turnaround_time=10 ** rng.uniform(-1, 1.5),
                unit_price=rng.choice([0.1, 0.3, 1.0, 2.0, 7.0, 1000.0]),
                max_stock_level=rng.randint(0, 40),
            )
            for j in range(rng.randint(2, 6))
        ]
        params = SingleSiteMultiLRUInput(items=items, cost_cap=10 ** rng.uniform(-1, 3))
        for raised in (False, True):
            rows = len(analytic_efficient_solutions(params, raised_precision=raised))
            assert rows <= table_rows(params, raised_precision=raised)
