import math
from decimal import Context, Decimal, Inexact, localcontext

import numpy as np
import pandas as pd
import pytest
from depot_single_site_multi_lru_operating_program_cases import means_of, small
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError
from test_depot_single_site_multi_lru_operating_program_raw_input import NAME

from logistics_optim.checks import checks_frame
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    EXAMPLE,
    DepotSingleSiteMultiLRUOperatingProgramInput,
    DepotSingleSiteMultiLRUOperatingProgramRawInput,
    LRUItem,
    OperatingPeriod,
    analytic_shopping_list,
    basket_for_availability_targets,
    item_table,
    item_tables,
    log_confidence_columns,
    postcheck,
    precompute,
    resolve,
    shopping_list,
    table_rows,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program.plots import (
    plot_availability_curve,
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.precision import decimal_context


def log_confidence(table: pd.DataFrame, stock: int, d: int) -> float:
    return table.loc[stock, f"log_confidence_{d}"]


def test_each_step_buys_the_spare_with_the_largest_greedy_benefit_per_cost():
    """Slay et al. 1996, Section 4.2.2, eqs. 4-19 and 4-20: B_j = sum over D of
    Pr(NMCS <= D) x the change in ln Pr(NMCS_j <= D), divided by the unit
    price, here with explicit loops over the item tables."""
    params = small()
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)

    assert_every_step_is_the_greedy_one(params, tables, table)


def assert_every_step_is_the_greedy_one(params, tables: dict[str, pd.DataFrame], table: pd.DataFrame) -> None:
    names = list(tables)
    for step in range(1, len(table)):
        before = {name: int(table.loc[step - 1, f"stock_level_{name}"]) for name in names}
        weights = [
            math.exp(sum(log_confidence(tables[name], before[name], d) for name in names))
            for d in range(params.number_of_systems + 1)
        ]
        ratios = {
            name: sum(
                w * (log_confidence(tables[name], before[name] + 1, d) - log_confidence(tables[name], before[name], d))
                for d, w in enumerate(weights)
            )
            / tables[name]["unit_price"].iloc[0]
            for name in names
            if before[name] < len(tables[name]) - 1
        }
        bought = table.loc[step, "item_purchased"]

        assert ratios[bought] == pytest.approx(max(ratios.values()), rel=1e-9, abs=1e-15)
        assert table.loc[step, "marginal_value"] == pytest.approx(ratios[bought], rel=1e-9, abs=1e-15)
        assert table.loc[step, "scaled_marginal_value"] == pytest.approx(ratios[bought] / max(weights), rel=1e-9)
        after = {name: int(table.loc[step, f"stock_level_{name}"]) for name in names}
        assert after == before | {bought: before[bought] + 1}
        assert table.loc[step, "expected_backorders"] == pytest.approx(
            sum(tables[name].loc[after[name], "expected_backorders"] for name in names), abs=1e-12
        )
        for name in names:
            assert table.loc[step, f"stock_level_{name}_depot"] == tables[name].loc[after[name], "depot_stock_level"]


def explicit_greedy(tables: dict[str, pd.DataFrame], number_of_systems: int, steps: int) -> list[str]:
    """Eqs. 4-19 and 4-20 by explicit loops, the weights of a step all
    divided by its largest, in logarithms, so that none underflows."""
    names = list(tables)
    stock = dict.fromkeys(names, 0)
    bought = []
    for _ in range(steps):
        logs = [
            sum(log_confidence(tables[name], stock[name], d) for name in names) for d in range(number_of_systems + 1)
        ]
        weights = [math.exp(log - max(logs)) for log in logs]
        ratios = {
            name: sum(
                w * (log_confidence(tables[name], stock[name] + 1, d) - log_confidence(tables[name], stock[name], d))
                for d, w in enumerate(weights)
                if w > 0
            )
            / tables[name]["unit_price"].iloc[0]
            for name in names
            if stock[name] < len(tables[name]) - 1
        }
        best = max(ratios, key=ratios.get)
        stock[best] += 1
        bought.append(best)
    return bought


def far_beyond_the_fleet() -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """An expensive item with a short pipeline listed before 40 cheap items
    whose pipelines each hold down more than the fleet: with no spares the
    probability of at most 4 systems down is below the smallest double."""
    pipeline = {"depot_repair_share": 0.3, "site_repair_turnaround_time": 4, "order_and_shipping_time": 2, "depot_repair_and_transit_time": 9}
    items = [
        LRUItem(item_name="expensive", unit_price=500.0, removals_per_operating_hour=0.0004, max_stock_level=15, **pipeline)
    ]
    items += [
        LRUItem(item_name=f"cheap{i}", unit_price=10.0 + i, removals_per_operating_hour=0.012, max_stock_level=60, **pipeline)
        for i in range(40)
    ]
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=items,
        operating_program=[
            OperatingPeriod(from_day=0, operating_hours_per_day=90.0),
            OperatingPeriod(from_day=1, operating_hours_per_day=550.0),
        ],
        evaluation_day=7,
        number_of_systems=4,
        cost_cap=1e9,
    )


def largest_log_weight(tables: dict[str, pd.DataFrame], number_of_systems: int) -> float:
    """ln Pr(NMCS <= NAC) with no spares, summed in logarithms."""
    return sum(log_confidence(table, 0, number_of_systems) for table in tables.values())


def test_weights_below_the_smallest_double_rank_the_items_as_the_source_does():
    params = far_beyond_the_fleet()
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    checks = postcheck(params, table)

    assert largest_log_weight(tables, params.number_of_systems) < math.log(5e-324)

    assert table["item_purchased"].iloc[1:61].tolist() == explicit_greedy(tables, params.number_of_systems, 60)
    assert "expensive" not in table["item_purchased"].iloc[1:21].tolist()
    assert table.loc[1, "marginal_value"] == 0 and table.loc[1, "scaled_marginal_value"] > 0
    (underflow,) = [check for check in checks if check.finding.startswith("marginal_value is smaller")]
    assert underflow.level == "info" and "step 1" in underflow.finding
    assert not [check for check in checks if check.finding.startswith("No item's benefit")]


def test_marginal_value_is_formed_in_logarithms_and_exponentiated_last():
    """A tiny unit price makes B_j / c_j representable although the weights'
    common factor exp(ln Pr(NMCS <= NAC)) alone is not."""
    params = far_beyond_the_fleet()
    cheap = [item.model_copy(update={"unit_price": item.unit_price * 1e-300}) for item in params.items]
    tables = item_tables(params.model_copy(update={"items": cheap}))
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    largest = largest_log_weight(tables, params.number_of_systems)

    assert math.exp(largest) == 0
    assert table.loc[1, "marginal_value"] > 0
    assert math.log(table.loc[1, "marginal_value"]) == pytest.approx(
        math.log(table.loc[1, "scaled_marginal_value"]) + largest, rel=1e-12
    )
    assert not [check for check in postcheck(params, table) if check.finding.startswith("marginal_value is smaller")]


def with_log_confidences(table: pd.DataFrame, log_value: float) -> pd.DataFrame:
    return table.assign(**dict.fromkeys(table.filter(like="log_confidence_").columns, log_value))


def test_at_raised_precision_the_logarithms_are_decimals():
    params = small()
    item = params.items[0]
    columns = log_confidence_columns(params.number_of_systems)
    raised = item_table(params, item, raised_precision=True)[columns].to_numpy()

    assert all(isinstance(value, Decimal) for value in raised.flat)
    assert raised.astype(float) == pytest.approx(item_table(params, item)[columns].to_numpy(), abs=1e-12)


def test_the_change_between_two_decimal_logarithms_is_formed_before_it_is_rounded():
    """Two logarithms that round to the same double still differ by 1e-20:
    the benefit of the spare between them is positive."""
    params = small()
    tables = item_tables(params, raised_precision=True)
    columns = log_confidence_columns(params.number_of_systems)
    close = tables["a"].iloc[:2].copy()
    close[columns] = [[Decimal(-1000) - Decimal("1e-20")] * len(columns), [Decimal(-1000)] * len(columns)]
    full = tables["b"].copy()
    full[columns] = [[Decimal(0)] * len(columns)] * len(full)
    rounded = {"a": close.astype(dict.fromkeys(columns, float)), "b": full}

    assert float(close.iloc[0][columns[0]]) == float(close.iloc[1][columns[0]])
    # every weight 1, a's change 1e-20 at each of the 4 values of D, at a unit price of 2
    assert shopping_list({"a": close, "b": full}, 3, params.cost_cap).loc[1, "scaled_marginal_value"] == pytest.approx(
        4e-20 / 2, rel=1e-12, abs=0
    )
    assert shopping_list(rounded, 3, params.cost_cap).loc[1, "scaled_marginal_value"] == 0


def one_item_table(log_rows: list[list], unit_price: float = 1.0) -> dict[str, pd.DataFrame]:
    """A table in `item_table`'s shape holding only what `shopping_list`
    reads, with these logarithms of confidences per row."""
    columns = log_confidence_columns(len(log_rows[0]) - 1)
    table = pd.DataFrame(log_rows, columns=columns, index=pd.RangeIndex(len(log_rows), name="stock_level"))
    return {"a": table.assign(unit_price=unit_price, depot_stock_level=0, expected_backorders=0.0)}


def test_at_raised_precision_the_logarithms_stay_decimal_up_to_each_exp():
    """ln Pr(NMCS <= 0) is 1 below ln Pr(NMCS <= 1), both near -1e20, where
    a double resolves nothing finer than 16,384: the weights are e^-1 and 1
    only if their difference is formed before it is rounded (rounded first,
    both are 1 and the benefit 1). A double in a decimal table converts
    exactly (the second column)."""
    huge = Decimal(-(10**20))
    tables = one_item_table([[huge - 1, -1e20], [huge, -1e20]])

    assert tables["a"]["log_confidence_1"].dtype == float
    assert shopping_list(tables, 1, 10.0).loc[1, "scaled_marginal_value"] == pytest.approx(math.exp(-1), rel=1e-14)


def test_marginal_value_is_formed_in_logarithms_where_the_ranked_ratio_is_beyond_a_double():
    """B_j / c_j = 2 e^-100 / 1e-310 is a double although the scaled ratio
    2 / 1e-310, times the normal double e^-100, is not."""
    params = small().model_copy(update={"items": small().items[:1]})
    tables = one_item_table([[-100.0, -100.0], [-99.0, -99.0]], unit_price=1e-310)
    table = shopping_list(tables, 1, 1.0)

    assert table.loc[1, "scaled_marginal_value"] == math.inf
    assert table.loc[1, "marginal_value"] == pytest.approx(2 * math.exp(-100) / 1e-310, rel=1e-12)
    (overflow,) = [check for check in postcheck(params, table) if check.finding.startswith("The best benefit")]
    assert overflow.level == "warning" and "step 1" in overflow.finding and "larger unit" in overflow.decision


def test_a_ratio_of_minus_infinity_is_not_reported_as_beyond_a_double():
    # the next spare's split drops a confidence to 0: a benefit of minus infinity, not a tiny cost
    table = shopping_list(one_item_table([[-1.0, -0.5], [-math.inf, -math.inf], [-0.5, -0.2]]), 1, 10.0)

    assert table.loc[1, "scaled_marginal_value"] == -math.inf
    params = small().model_copy(update={"items": small().items[:1]})
    assert not [check for check in postcheck(params, table) if check.finding.startswith("The best benefit")]


def test_marginal_value_at_raised_precision_is_its_decimal_logarithm_exponentiated_once():
    """2 exp(L) with L = -700.123456789012345678901234567: rounding L to a
    double first would be about 9e-14 off."""
    log_largest = Decimal("-700.123456789012345678901234567")
    tables = one_item_table([[log_largest] * 2, [log_largest + 1] * 2])
    with localcontext(decimal_context()):
        expected = float(2 * log_largest.exp())

    assert shopping_list(tables, 1, 10.0).loc[1, "marginal_value"] == pytest.approx(expected, rel=1e-15, abs=0)


def test_the_shopping_list_does_not_depend_on_the_callers_decimal_context():
    params = small()
    tables = item_tables(params, raised_precision=True)
    tables["a"] = tables["a"].assign(unit_price=3.7)
    expected = shopping_list(tables, params.number_of_systems, params.cost_cap)
    with localcontext(Context(prec=3, traps=[Inexact])):
        table = shopping_list(tables, params.number_of_systems, params.cost_cap)

    pd.testing.assert_frame_equal(table, expected)


@pytest.mark.parametrize("raised_precision", [False, True])
def test_a_marginal_value_beyond_a_double_is_infinite(raised_precision):
    log_rows = [[-1.0, -1.0], [0.0, 0.0]]
    if raised_precision:
        log_rows = [[Decimal(value) for value in row] for row in log_rows]
    table = shopping_list(one_item_table(log_rows, unit_price=5e-324), 1, 1.0)

    assert table.loc[1, ["marginal_value", "scaled_marginal_value"]].tolist() == [math.inf, math.inf]


def test_steps_where_no_benefit_is_positive_are_recorded():
    params = small()
    tables = item_tables(params)
    # every confidence already 1: availability is 1 and no spare changes anything
    full = shopping_list({name: with_log_confidences(table, 0.0) for name, table in tables.items()}, 3, params.cost_cap)
    # item a, bought out at no stock, holds systems down that b's spares cannot raise
    held = {"a": with_log_confidences(tables["a"].iloc[:1], math.log(0.5)), "b": with_log_confidences(tables["b"], 0.0)}
    stuck = shopping_list(held, 3, params.cost_cap)

    assert (full["scaled_marginal_value"].iloc[1:] == 0).all()
    assert full.loc[1, "item_purchased"] == "a"
    (record,) = [check for check in postcheck(params, full) if check.finding.startswith("No item's benefit")]
    assert record.level == "info" and "within 1e-12 of 1" in record.finding
    assert (stuck["availability"] < 1).all() and (stuck["item_purchased"].iloc[1:] == "b").all()
    (warning,) = [check for check in postcheck(params, stuck) if check.finding.startswith("No item's benefit")]
    assert warning.level == "warning" and warning.suggests_raised_precision
    assert f"at {len(stuck) - 1} of {len(stuck) - 1} steps where availability is below 1" in warning.finding


def two_items_to_full_availability(
    hold: bool = False, operating_hours_per_day: float = 10.0, max_stock_levels: tuple[int, int] = (30, 25)
) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """Two items alike but for their price, with stock far beyond what 50
    digits tell apart; with `hold`, a third one whose single spare leaves
    availability near 0.61."""
    times = {"depot_repair_share": 0.5, "site_repair_turnaround_time": 2, "order_and_shipping_time": 4, "depot_repair_and_transit_time": 10}
    top_a, top_b = max_stock_levels
    items = [
        LRUItem(item_name="a", unit_price=1.0, removals_per_operating_hour=0.001, max_stock_level=top_a, **times),
        LRUItem(item_name="b", unit_price=2.0, removals_per_operating_hour=0.001, max_stock_level=top_b, **times),
    ]
    if hold:
        items.append(LRUItem(item_name="hold", unit_price=1.0, removals_per_operating_hour=0.02, max_stock_level=1, **times))
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=items,
        operating_program=[OperatingPeriod(from_day=0, operating_hours_per_day=operating_hours_per_day)],
        evaluation_day=5,
        number_of_systems=2,
        cost_cap=1e9,
    )


def unresolved_checks(params, table: pd.DataFrame, raised_precision: bool = True) -> list:
    checks = postcheck(params, table, raised_precision=raised_precision)
    return [check for check in checks if "too small for 50-digit arithmetic" in check.finding]


def unresolved_steps(params, table: pd.DataFrame) -> list[int]:
    """The steps postcheck records, found by giving it one step at a time."""
    return [step for step in table.index[1:] if unresolved_checks(params, table.loc[step - 1 : step])]


@pytest.mark.parametrize(
    ("hold", "step", "level", "where"),
    [(False, 48, "info", "within 1e-12 of 1"), (True, 49, "warning", "where availability is below 1")],
)
def test_steps_whose_benefit_50_digits_do_not_resolve_are_recorded(hold, step, level, where):
    params = two_items_to_full_availability(hold)
    doubles = analytic_shopping_list(params)
    decimals = analytic_shopping_list(params, raised_precision=True)
    steps = unresolved_steps(params, decimals)
    checks = postcheck(params, decimals, raised_precision=True)

    assert (decimals.loc[step, "item_purchased"], doubles.loc[step, "item_purchased"]) == ("a", "b")
    assert decimals.loc[step, "scaled_marginal_value"] > 0 and step in steps
    (record,) = unresolved_checks(params, decimals)
    assert record.level == level and where in record.finding and not record.suggests_raised_precision
    assert f"at {len(steps)} of {len(decimals) - 1} steps" in record.finding
    assert record.finding.endswith(f"the first at step {steps[0]}.")
    assert ("for more than it needs" in record.decision) == (level == "warning")
    assert "without raised precision" in record.decision
    if level == "warning":
        assert not [check for check in checks if "within its valid range" in check.finding]
    assert (decimals.loc[steps, "scaled_marginal_value"] > 0).all()
    assert not unresolved_checks(params, doubles, raised_precision=False)


def hand_made_list(benefits: list[float], stock_a: list[int], availability: list[float]) -> pd.DataFrame:
    """A list for `two_items_to_full_availability()` with these best ratios
    at steps 1, 2, ..., a's stock and availability at steps 0, 1, ..."""
    steps = range(len(stock_a))
    return pd.DataFrame(
        {
            "marginal_value": [math.nan, *benefits],
            "scaled_marginal_value": [math.nan, *benefits],
            "expected_backorders": 0.0,
            "availability": availability,
            "stock_level_a": stock_a,
            "stock_level_b": [step - (stock - stock_a[0]) for step, stock in zip(steps, stock_a)],
            "stock_level_a_depot": 0,
            "stock_level_b_depot": 0,
        },
        index=pd.RangeIndex(len(stock_a), name="step"),
    )


def test_a_resolved_benefit_is_recorded_while_a_cheaper_item_can_outrank_it():
    """The limit on a benefit is 10 x 32^3 x 1e-50 x 3 = 9.8e-45. An item
    b, at a cost of 2, with a benefit of 1.2e-44 is above it, but its ratio
    of 6e-45 is within what the limit makes of a, at a cost of 1."""
    params = two_items_to_full_availability()

    assert unresolved_checks(params, hand_made_list([6e-45], [29, 29], [0.5, 0.5]))
    # a bought out: only b is left to buy
    assert not unresolved_checks(params, hand_made_list([6e-45], [30, 30], [0.5, 0.5]))
    assert unresolved_checks(params, hand_made_list([4.5e-45], [30, 30], [0.5, 0.5]))


def test_unresolved_steps_below_full_availability_and_at_it_are_counted_apart():
    params = two_items_to_full_availability()
    benefits = [1e-10, 1e-48, 0.0, math.inf, 1e-48, 1e-48, -1e-48]
    table = hand_made_list(benefits, [0] * 8, [0.5, 0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 1.0])

    warning, info = unresolved_checks(params, table)
    assert (warning.level, info.level) == ("warning", "info")
    assert "at 2 of 7 steps where availability is below 1, the first at step 2." in warning.finding
    assert "at 1 of 7 steps" in info.finding and info.finding.endswith("the first at step 6.")


def test_a_large_pipeline_with_little_stock_has_no_unresolved_steps():
    params = two_items_to_full_availability(operating_hours_per_day=1e6, max_stock_levels=(6, 5))
    table = analytic_shopping_list(params, raised_precision=True)

    assert len(table) == 12 and not unresolved_checks(params, table)


def random_input(rng: np.random.Generator) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[
            LRUItem(
                item_name=name,
                unit_price=float(rng.choice([1.0, 3.0, 20.0, 400.0])),
                removals_per_operating_hour=float(rng.uniform(0.0005, 0.01)),
                quantity_per_system=int(rng.integers(1, 3)),
                depot_repair_share=float(rng.uniform(0, 1)),
                site_repair_turnaround_time=int(rng.integers(1, 5)),
                order_and_shipping_time=int(rng.integers(1, 5)),
                depot_repair_and_transit_time=int(rng.integers(1, 12)),
                max_stock_level=int(rng.integers(20, 41)),
            )
            for name in "abc"
        ],
        operating_program=[OperatingPeriod(from_day=0, operating_hours_per_day=20.0)],
        evaluation_day=5,
        number_of_systems=2,
        cost_cap=1e9,
    )


def wrongly_bought(params, table: pd.DataFrame, exact: dict[str, pd.DataFrame]) -> list[int]:
    """The steps with a positive best benefit whose item has, at the stock
    before the step, a lower benefit per cost by the `exact` tables than
    another item that can still be bought."""
    columns = log_confidence_columns(params.number_of_systems)
    logs = {name: rows[columns].to_numpy() for name, rows in exact.items()}
    tops = {item.item_name: item.max_stock_level for item in params.items}
    costs = {item.item_name: Decimal(item.unit_price) for item in params.items}
    wrong = []
    for step in table.index[1:]:
        if not table.loc[step, "scaled_marginal_value"] > 0:
            continue
        stock = {name: table.loc[step - 1, f"stock_level_{name}"] for name in logs}
        log_at_most = sum(logs[name][stock[name]] for name in logs)
        weights = [(value - max(log_at_most)).exp() for value in log_at_most]
        ratios = {
            name: sum(weights * (logs[name][stock[name] + 1] - logs[name][stock[name]])) / costs[name]
            for name in logs
            if stock[name] < tops[name]
        }
        # the list forms its benefits in doubles, so a tie to 12 digits is not a wrong purchase
        if ratios[table.loc[step, "item_purchased"]] < max(ratios.values()) * (1 - Decimal("1e-12")):
            wrong.append(step)
    return wrong


def test_every_spare_bought_by_rounding_is_at_a_recorded_step(monkeypatch):
    rng = np.random.default_rng(76)
    found = 0
    for _ in range(6):
        params = random_input(rng)
        table = analytic_shopping_list(params, raised_precision=True)
        with monkeypatch.context() as more_digits:
            more_digits.setattr("logistics_optim.precision.DECIMAL_DIGITS", 160)
            exact = item_tables(params, raised_precision=True)
            with localcontext(decimal_context()):
                wrong = wrongly_bought(params, table, exact)
        assert set(wrong) <= set(unresolved_steps(params, table))
        found += len(wrong)
    assert found >= 1


def test_the_list_stops_at_the_spare_reaching_the_cost_cap_or_when_every_item_is_bought_out():
    params = small()
    capped = shopping_list(item_tables(params), params.number_of_systems, 7.0)
    full = analytic_shopping_list(params)

    assert capped["cumulative_cost"].iloc[-2] < 7.0 <= capped["cumulative_cost"].iloc[-1]
    assert len(full) == 1 + sum(item.max_stock_level for item in params.items) == table_rows(params)
    assert len(capped) <= table_rows(params.model_copy(update={"cost_cap": 7.0}))


def test_the_core_table_has_the_contract_columns_and_two_stock_columns_per_item():
    table = analytic_shopping_list(small())

    assert list(table.columns[:7]) == [
        "item_purchased",
        "marginal_value",
        "scaled_marginal_value",
        "cumulative_cost",
        "expected_backorders",
        "availability",
        "expected_systems_down",
    ]
    assert list(table.filter(like="stock_level").columns) == [
        "stock_level_a",
        "stock_level_b",
        "stock_level_a_depot",
        "stock_level_b_depot",
    ]
    assert table.index.name == "step"
    assert table.loc[0, ["cumulative_cost", "stock_level_a", "stock_level_b"]].tolist() == [0, 0, 0]


def named(*names: str) -> DepotSingleSiteMultiLRUOperatingProgramRawInput:
    """The example's first items under these names."""
    items = [item.model_copy(update={"item_name": name}) for item, name in zip(EXAMPLE.items, names)]
    return DepotSingleSiteMultiLRUOperatingProgramRawInput(**EXAMPLE.model_dump() | {"items": [i.model_dump() for i in items]})


def test_an_item_named_as_anothers_depot_column_is_refused():
    message = "radar_depot and radar at the depot would share the result's column stock_level_radar_depot"

    with pytest.raises(ValidationError) as caught:
        named("pump", "radar_depot", "radar")

    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == (("items", 1, "item_name"), "shared_stock_column")
    assert error["msg"].startswith(message)
    final = resolve(EXAMPLE)
    items = [i.model_copy(update={"item_name": n}) for i, n in zip(final.items, ("radar", "radar_depot"))]
    with pytest.raises(ValueError, match=message):
        DepotSingleSiteMultiLRUOperatingProgramInput(**final.model_dump() | {"items": [i.model_dump() for i in items]})


@pytest.mark.parametrize(
    "names", [("radar_depot", "pump"), ("radar", "radar_depot_depot"), ("radar_depot_depot", "radar"), ("a", "b")]
)
def test_names_that_share_no_column_are_accepted_and_drawn_by_their_total(names):
    table = analytic_shopping_list(resolve(named(*names)))
    plain = analytic_shopping_list(resolve(named("x", "y")))

    lines = plot_stock_levels_by_item(table).axes[0].get_lines()

    assert [line.get_label() for line in lines] == list(names)
    for line, name, other in zip(lines, names, ("x", "y"), strict=True):
        assert np.array_equal(line.get_ydata(), plain[f"stock_level_{other}"])
        assert np.array_equal(table[f"stock_level_{name}_depot"], plain[f"stock_level_{other}_depot"])
    assert (plain["stock_level_x"] != plain["stock_level_x_depot"]).any() and (plain["stock_level_x_depot"] > 0).any()


def test_availability_targets_read_the_availability_column():
    table = analytic_shopping_list(small())

    baskets = basket_for_availability_targets(table, [0.5, 0.9])

    for target, row in baskets.iterrows():
        assert row["achieved_availability"] >= target
        assert table.loc[: row["step"] - 1, "availability"].max() < target
    with pytest.raises(ValueError, match="no row of the table reaches"):
        basket_for_availability_targets(table.iloc[:1], [0.99])
    with pytest.raises(ValueError, match=r"\(0, 1\)"):
        basket_for_availability_targets(table, [1.0])


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_every_step_is_still_the_greedy_one(raised_precision):
    params = small()
    starts = {item.item_name: math.floor(sum(means_of(item, params).values())) for item in params.items}
    on = params.model_copy(
        update={"items": [item.model_copy(update={"start_at_pipeline_mean": True}) for item in params.items]}
    )

    table = analytic_shopping_list(on, raised_precision=raised_precision)

    assert {name: int(table[f"stock_level_{name}"].iloc[0]) for name in starts} == starts
    assert min(starts.values()) > 0
    assert_every_step_is_the_greedy_one(params, item_tables(params), table)
    costs = table["stock_level_a"] * 2.0 + table["stock_level_b"] * 1.0
    assert table["cumulative_cost"].tolist() == costs.tolist() and costs.iloc[-1] <= params.cost_cap


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> item tables on the evaluation
    day -> shopping list -> availability targets -> outputs, written to real
    files for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    checks = precompute(raw_input, params)
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    checks += postcheck(params, table)
    baskets = basket_for_availability_targets(table, [0.80, 0.90, 0.95])

    output_dir = write_end_to_end_outputs(
        NAME,
        raw_input=pd.DataFrame([item.model_dump() for item in raw_input.items]).assign(
            **raw_input.model_dump(exclude={"items", "operating_program"}),
            operating_program=str([period.model_dump() for period in raw_input.operating_program]),
        ),
        sheets={
            "shopping_list": table,
            "availability_targets": baskets,
            "checks": checks_frame(checks),
            **{f"item_{name}": item.drop(columns="item") for name, item in tables.items()},
        },
        figures={
            "availability_curve": plot_availability_curve(table),
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_item": plot_stock_levels_by_item(table),
        },
    )

    assert (baskets[[f"stock_level_{item.item_name}" for item in params.items]] > 0).all().all()
    for name in ("input.csv", "outputs.xlsx", "availability_curve.png", "efficient_curve.png", "stock_levels_by_item.png"):
        assert (output_dir / name).exists()
