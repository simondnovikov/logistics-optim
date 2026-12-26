import heapq
import itertools
import math
import random
from decimal import localcontext

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from logistics_optim.availability import (
    aircraft_availability,
    log_aircraft_availability,
)
from logistics_optim.checks import out_of_range
from logistics_optim.models.single_base_multi_lru import (
    SPEC,
    ItemRawInput,
    LRUItem,
    SingleBaseMultiLRUInput,
    SingleBaseMultiLRURawInput,
    analytic_efficient_solutions,
    basket_for_availability_targets,
    basket_for_target,
    compute,
    efficient_solutions,
    item_tables,
    optimal_solution,
    postcheck,
    precompute,
    resolve,
    table_rows,
)
from logistics_optim.models.single_base_multi_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.models.single_base_single_lru import SingleBaseSingleLRUInput
from logistics_optim.models.single_base_single_lru import compute as model_1_compute
from logistics_optim.models.single_base_single_lru.compute import (
    backorder_table,
    decimal_context,
    default_max_stock_level,
)
from logistics_optim.tabular import TabularInputError


@pytest.fixture
def params() -> SingleBaseMultiLRUInput:
    return SingleBaseMultiLRUInput(
        items=[
            LRUItem(item_name="engine", demand_rate=2.0, repair_turnaround_time=1.5, unit_price=100.0, max_stock_level=20),
            LRUItem(item_name="pump", demand_rate=0.5, repair_turnaround_time=3.0, unit_price=250.0, max_stock_level=15),
            LRUItem(item_name="sensor", demand_rate=4.0, repair_turnaround_time=0.5, unit_price=20.0, max_stock_level=20),
        ],
        cost_cap=2000.0,
    )


def test_item_tables_match_model_1_directly(params):
    tables = item_tables(params)
    assert set(tables) == {"engine", "pump", "sensor"}
    for item in params.items:
        expected = backorder_table(
            SingleBaseSingleLRUInput(
                demand_rate=item.demand_rate,
                repair_turnaround_time=item.repair_turnaround_time,
                unit_price=item.unit_price,
                max_stock_level=item.max_stock_level,
                item_name=item.item_name,
            )
        )
        pd.testing.assert_frame_equal(tables[item.item_name], expected)


def _reference_efficient_solutions(tables: dict[str, pd.DataFrame], cost_cap: float):
    """Independent heap-based implementation of the same greedy algorithm,
    used to cross-check `efficient_solutions` without sharing its code."""
    unit_prices = {name: float(t["unit_price"].iloc[0]) for name, t in tables.items()}
    max_level = {name: int(t.index.max()) for name, t in tables.items()}

    heap = []
    counter = 0
    for name, table in tables.items():
        quotient = table.loc[0, "backorder_prob"] / unit_prices[name]
        heap.append((-quotient, counter, name, 0))
        counter += 1
    heapq.heapify(heap)

    total_cost = 0.0
    total_ebo = sum(t.loc[0, "expected_backorders"] for t in tables.values())
    steps = [(None, total_cost, total_ebo)]

    while heap:
        _neg_q, _, name, s = heapq.heappop(heap)
        total_cost += unit_prices[name]
        total_ebo -= tables[name].loc[s, "backorder_prob"]
        steps.append((name, total_cost, total_ebo))
        if total_cost >= cost_cap:
            break
        next_s = s + 1
        if next_s <= max_level[name]:
            next_quotient = tables[name].loc[next_s, "backorder_prob"] / unit_prices[name]
            counter += 1
            heapq.heappush(heap, (-next_quotient, counter, name, next_s))
    return steps


def test_efficient_solutions_matches_independent_heap_implementation(params):
    tables = item_tables(params)
    table = efficient_solutions(tables, params.cost_cap)
    reference = _reference_efficient_solutions(tables, params.cost_cap)

    assert len(table) == len(reference)
    for (step, row), (ref_name, ref_cost, ref_ebo) in zip(table.iterrows(), reference, strict=True):
        purchased = None if pd.isna(row["item_purchased"]) else row["item_purchased"]
        assert purchased == ref_name, f"step {step}"
        assert row["cumulative_cost"] == pytest.approx(ref_cost)
        assert row["expected_backorders"] == pytest.approx(ref_ebo)


def test_efficient_solutions_invariants(params):
    table = analytic_efficient_solutions(params)
    stock_columns = [c for c in table.columns if c.startswith("stock_level_")]

    assert table["cumulative_cost"].iloc[1:].is_monotonic_increasing
    assert (table["expected_backorders"].diff().dropna() <= 0).all()

    changes = table[stock_columns].diff().iloc[1:]  # skip step 0 (NaN diffs)
    # exactly one item's stock level changes, by exactly 1, per step
    assert ((changes != 0).sum(axis=1) == 1).all()
    assert (changes.abs().max(axis=1) == 1).all()


def test_total_ebo_equals_sum_of_item_ebo_at_each_step(params):
    tables = item_tables(params)
    table = analytic_efficient_solutions(params)
    for step, row in table.iterrows():
        total = sum(
            tables[name].loc[row[f"stock_level_{name}"], "expected_backorders"] for name in tables
        )
        assert row["expected_backorders"] == pytest.approx(total), f"step {step}"


def test_the_total_keeps_its_relative_precision_far_down_the_list():
    # a running total kept the rounding of its first values, about 1e-15, all the way down
    items = [
        LRUItem(item_name="a", demand_rate=6.0, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=148),
        LRUItem(item_name="b", demand_rate=5.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=38),
    ]
    params = SingleBaseMultiLRUInput(items=items, cost_cap=1e6)

    total = analytic_efficient_solutions(params)["expected_backorders"]
    raised = analytic_efficient_solutions(params, raised_precision=True)["expected_backorders"]

    assert 0 < total.iloc[-1] < 1e-18
    assert total.tolist() == pytest.approx(raised.tolist(), rel=1e-13, abs=0)
    assert (total.diff().dropna() <= 0).all()


def test_a_total_beyond_a_double_is_infinite():
    items = [
        LRUItem(item_name=name, demand_rate=1e308, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=2)
        for name in ("a", "b")
    ]

    table = analytic_efficient_solutions(SingleBaseMultiLRUInput(items=items, cost_cap=3.0))

    assert (table["expected_backorders"] == math.inf).all()


def test_optimal_solution_matches_proposition_2_1(params):
    table = analytic_efficient_solutions(params)
    q = 1000.0  # cost per grounded aircraft
    threshold = 1 / q
    row = optimal_solution(table, backorder_cost=q)
    step = int(row.name)
    assert step > 0  # sanity: q is large enough that some purchases are justified
    assert row["marginal_value"] >= threshold
    if step + 1 in table.index:
        assert table.loc[step + 1, "marginal_value"] < threshold


def test_optimal_solution_returns_step_zero_when_no_purchase_is_justified(params):
    table = analytic_efficient_solutions(params)
    row = optimal_solution(table, backorder_cost=1.0)  # tiny q: nothing clears the bar
    assert int(row.name) == 0
    assert pd.isna(row["marginal_value"])


def test_optimal_solution_rejects_non_positive_cost(params):
    table = analytic_efficient_solutions(params)
    with pytest.raises(ValueError):
        optimal_solution(table, backorder_cost=0)


def test_basket_for_target_reused_from_model_1(params):
    table = analytic_efficient_solutions(params)
    target = 0.2
    row = basket_for_target(table, target_ebo=target)
    assert row["expected_backorders"] <= target


def test_basket_for_availability_targets_renames_stock_level_to_step(params):
    params = params.model_copy(update={"number_of_systems": 40})
    table = analytic_efficient_solutions(params)
    baskets = basket_for_availability_targets(table, availability_targets=[0.9, 0.95])
    assert "step" in baskets.columns
    assert "stock_level" not in baskets.columns
    assert baskets["cumulative_cost"].is_monotonic_increasing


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


def systems_up_by_enumeration(params: SingleBaseMultiLRUInput, stock: dict[str, int]) -> float:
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
    params = SingleBaseMultiLRUInput(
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
    params = SingleBaseMultiLRUInput(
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


def test_rejects_duplicate_item_names():
    with pytest.raises(ValidationError):
        SingleBaseMultiLRUInput(
            items=[
                LRUItem(item_name="engine", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=10.0, max_stock_level=10),
                LRUItem(item_name="engine", demand_rate=2.0, repair_turnaround_time=1.0, unit_price=20.0, max_stock_level=10),
            ],
            cost_cap=100.0,
        )


def test_rejects_single_item():
    with pytest.raises(ValidationError):
        SingleBaseMultiLRUInput(
            items=[LRUItem(item_name="engine", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=10.0, max_stock_level=10)],
            cost_cap=100.0,
        )


def test_plots_return_figures(params):
    table = analytic_efficient_solutions(params)
    assert plot_efficient_curve(table) is not None
    assert plot_stock_levels_by_item(table) is not None


def stock_table(**stock_levels: list[int]) -> pd.DataFrame:
    """A core table's cost and `stock_level_` columns, one row per level."""
    rows = len(next(iter(stock_levels.values())))
    return pd.DataFrame(
        {"cumulative_cost": [100.0 * row for row in range(rows)]}
        | {f"stock_level_{name}": levels for name, levels in stock_levels.items()}
    )


def legend_labels(fig: Figure) -> list[str]:
    return [text.get_text() for text in fig.axes[0].get_legend().get_texts()]


def test_stock_levels_plot_names_every_item_up_to_ten():
    names = [f"item_{i}" for i in range(10)]
    fig = plot_stock_levels_by_item(stock_table(**{name: [0, i, 2 * i] for i, name in enumerate(names)}))
    lines = fig.axes[0].get_lines()

    assert [line.get_label() for line in lines] == names
    assert legend_labels(fig) == names
    assert [to_rgba(line.get_color()) for line in lines] == [to_rgba(f"C{i}") for i in range(10)]
    assert {line.get_linewidth() for line in lines} == {plt.rcParams["lines.linewidth"]}
    plt.close(fig)


@pytest.mark.parametrize(("items", "others"), [(11, "1 other"), (300, "290 others")])
def test_stock_levels_plot_names_the_ten_highest_of_many_items(items, others):
    table = stock_table(**{f"item_{i}": [0, i, 2 * i] for i in range(items)})
    fig = plot_stock_levels_by_item(table)
    ax = fig.axes[0]
    named, gray = ax.get_lines()[:10], ax.get_lines()[10:]

    assert legend_labels(fig) == [f"item_{i}" for i in range(items - 10, items)] + [others]
    drawn = sorted(tuple(line.get_ydata()) for line in ax.get_lines())
    assert drawn == sorted(tuple(table[f"stock_level_item_{i}"]) for i in range(items))
    for line in named:
        assert list(line.get_ydata()) == list(table[f"stock_level_{line.get_label()}"])
    colors = {to_rgba(line.get_color()) for line in named}
    assert len(colors) == 10
    (gray_color,) = {to_rgba(line.get_color()) for line in gray}
    assert gray_color not in colors
    assert gray_color[0] == gray_color[1] == gray_color[2] > 0.6
    assert max(line.get_linewidth() for line in gray) < min(line.get_linewidth() for line in named)
    assert max(line.get_zorder() for line in gray) < min(line.get_zorder() for line in named)

    fig.canvas.draw()
    assert ax.get_legend().get_window_extent().height <= ax.get_window_extent().height
    plt.close(fig)


def test_stock_levels_plot_ranks_items_by_their_peak_and_ties_by_column():
    levels = {f"item_{i}": [0, 5, 5] for i in range(9)}
    fig = plot_stock_levels_by_item(
        stock_table(low=[0, 1, 4], **levels, tied_first=[0, 0, 3], peaks=[0, 9, 0], tied_last=[0, 3, 3])
    )
    assert legend_labels(fig) == [*levels, "peaks", "3 others"]
    plt.close(fig)

    del levels["item_8"]
    fig = plot_stock_levels_by_item(
        stock_table(low=[0, 1, 2], **levels, tied_first=[0, 0, 3], peaks=[0, 9, 0], tied_last=[0, 3, 3])
    )
    assert legend_labels(fig) == [*levels, "tied_first", "peaks", "2 others"]
    plt.close(fig)


def test_resolve_reuses_model_1_per_item_and_auto_computes_cost_cap():
    raw = SingleBaseMultiLRURawInput(
        items=[
            ItemRawInput(
                demand_rate=7.0,
                demand_rate_time_unit="week",
                repair_turnaround_time=240.0,
                repair_turnaround_time_unit="hour",
                unit_price=8500.0,
                max_stock_level=15,
                item_name="hydraulic_pump",
            ),
            ItemRawInput(
                number_of_systems=40,
                operating_hours_per_system=6.0,
                operating_hours_time_unit="day",
                mtbr_hours=1200.0,
                repair_turnaround_time=10.0,
                repair_turnaround_time_unit="day",
                unit_price=3000.0,
                item_name="avionics_module",
            ),
        ],
    )
    resolved = resolve(raw)
    assert {item.item_name for item in resolved.items} == {"hydraulic_pump", "avionics_module"}
    pump = next(item for item in resolved.items if item.item_name == "hydraulic_pump")
    assert pump.demand_rate == pytest.approx(1.0)  # 7/week == 1/day
    assert pump.repair_turnaround_time == pytest.approx(10.0)  # 240h == 10 days
    assert pump.max_stock_level == 15
    expected_cost_cap = sum(item.max_stock_level * item.unit_price for item in resolved.items)
    assert resolved.cost_cap == pytest.approx(expected_cost_cap)


def test_a_refusal_while_resolving_an_item_names_the_item():
    pump = ItemRawInput(
        demand_rate=1.0, repair_turnaround_time=10.0, unit_price=10.0, max_stock_level=5, item_name="pump"
    )
    # the derived demand rate underflows to 0, which the final input refuses
    valve = ItemRawInput(
        number_of_systems=40,
        operating_hours_per_system=1e-300,
        mtbr_hours=1e308,
        repair_turnaround_time=10.0,
        unit_price=10.0,
        max_stock_level=5,
        item_name="valve",
    )

    with pytest.raises(ValidationError) as caught:
        resolve(SingleBaseMultiLRURawInput(items=[pump, valve]))

    (error,) = caught.value.errors()
    assert error["loc"] == ("items", 1, "demand_rate")
    assert (error["type"], error["msg"], error["ctx"]) == ("greater_than", "Input should be greater than 0", {"gt": 0.0})


@pytest.mark.parametrize("kind", ["odd_value", "greater_than", "missing"])
def test_a_custom_refusal_while_resolving_an_item_names_the_item(monkeypatch, kind):
    from logistics_optim.models.single_base_multi_lru import raw_schema

    def refuse(item):
        raise ValidationError.from_exception_data(
            "SingleBaseSingleLRUInput",
            [{"type": PydanticCustomError(kind, "odd {x}", {"x": 5}), "loc": ("unit_price",), "input": 3}],
        )

    monkeypatch.setattr(raw_schema, "resolve_item", refuse)
    items = [
        ItemRawInput(demand_rate=1.0, repair_turnaround_time=10.0, unit_price=10.0, item_name=name)
        for name in ("pump", "valve")
    ]

    with pytest.raises(ValidationError) as caught:
        resolve(SingleBaseMultiLRURawInput(items=items))

    (error,) = caught.value.errors()
    assert (error["type"], error["loc"], error["msg"]) == (kind, ("items", 0, "unit_price"), "odd 5")
    assert caught.value.title == "SingleBaseMultiLRURawInput"


def with_rotor(demand_rate: float, max_stock_level: int) -> SingleBaseMultiLRUInput:
    items = [
        LRUItem(item_name="pump", demand_rate=2.0, repair_turnaround_time=1.0, unit_price=10.0, max_stock_level=5),
        LRUItem(
            item_name="rotor", demand_rate=demand_rate, repair_turnaround_time=1.0, unit_price=10.0,
            max_stock_level=max_stock_level,
        ),
    ]
    return SingleBaseMultiLRUInput(items=items, cost_cap=1e9)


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
    params = SingleBaseMultiLRUInput(items=items, cost_cap=1e12)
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
    params = SingleBaseMultiLRUInput(items=items, cost_cap=1000.0)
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
    params = SingleBaseMultiLRUInput(items=items, cost_cap=cap)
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
        params = SingleBaseMultiLRUInput(items=items, cost_cap=10 ** rng.uniform(-1, 3))
        for raised in (False, True):
            rows = len(analytic_efficient_solutions(params, raised_precision=raised))
            assert rows <= table_rows(params, raised_precision=raised)


@pytest.mark.parametrize("field", ["demand_rate", "repair_turnaround_time", "unit_price"])
def test_final_input_rejects_non_finite_numbers(field):
    values = {"item_name": "pump", "demand_rate": 2.0, "repair_turnaround_time": 1.0, "unit_price": 10.0, "max_stock_level": 5}

    with pytest.raises(ValidationError, match="finite"):
        LRUItem(**values | {field: float("inf")})
    with pytest.raises(ValidationError, match="finite"):
        SingleBaseMultiLRUInput(items=[LRUItem(**values), LRUItem(**values | {"item_name": "rotor"})], cost_cap=float("inf"))


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({0: {"max_stock_level": 10**400}}, "hydraulic_pump"),
        ({0: {"max_stock_level": 10**300, "unit_price": 1e10}}, "hydraulic_pump"),
        ({i: {"max_stock_level": 10**300, "unit_price": 1.5e8} for i in (0, 1)}, "every item"),
        ({0: {"demand_rate": 1e300, "mtbr_hours": None, "repair_turnaround_time": 1e6, "unit_price": 1e3}}, "hydraulic_pump"),
    ],
    ids=["horizon_beyond_doubles", "item_cost_beyond_doubles", "total_beyond_doubles", "default_horizon"],
)
def test_a_default_cost_cap_beyond_doubles_is_refused(change, refused):
    values = SPEC.example.model_dump() | {"cost_cap": None}
    for index, update in change.items():
        values["items"][index] |= update

    with pytest.raises(ValueError) as error:
        SPEC.resolve(SPEC.raw_input.model_validate(values))
    message = str(error.value)
    total = "cost_cap is left blank, and its default, the cost of buying every item up to its max_stock_level"
    item = f"{refused}: cost_cap is left blank, and its default, the cost of buying this item up to its max_stock_level"
    assert message.startswith(total if refused == "every item" else item)
    assert "is not a finite number" in message and message.endswith("give cost_cap, or a lower max_stock_level")
    assert "Input" not in message
    assert SPEC.resolve(SPEC.raw_input.model_validate(values | {"cost_cap": 1e6})).cost_cap == 1e6


def _one_by_one(unit_price, backorder_prob, expected_backorders, cost_cap) -> compute.Allocation:
    """The algorithm as the source writes it: at every step the item with the largest quotient, of equal ones
    the first, until the cost reaches the cap or every table is at its end."""
    items = range(len(unit_price))
    level = [0] * len(items)
    quotients = [r[0] / c if len(r) > 1 else -math.inf for r, c in zip(backorder_prob, unit_price, strict=True)]
    current = [ebo[0] for ebo in expected_backorders]
    total_cost = 0.0
    purchased, values, costs, backorders, stock = [-1], [math.nan], [0.0], [math.fsum(current)], [[*level]]
    while total_cost < cost_cap:
        best = max(items, key=quotients.__getitem__)
        value = quotients[best]
        if value == -math.inf:
            break
        level[best] += 1
        at = level[best]
        total_cost += unit_price[best]
        current[best] = expected_backorders[best][at]
        quotients[best] = backorder_prob[best][at] / unit_price[best] if at < len(backorder_prob[best]) - 1 else -math.inf
        for column, entry in zip(
            (purchased, values, costs, backorders, stock), (best, value, total_cost, math.fsum(current), [*level]), strict=True
        ):
            column.append(entry)
    return compute.Allocation(*map(np.array, (purchased, values, costs, backorders, stock)))


@pytest.fixture(params=["sorted", "in turn", "by size"])
def way(request, monkeypatch):
    """Both ways `marginal_allocation` finds the purchases, and its own choice."""
    if request.param != "by size":
        monkeypatch.setattr(compute, "SORTED_FROM", 0 if request.param == "sorted" else math.inf)


def _assert_as_one_by_one(unit_price, backorder_prob, expected_backorders, cost_cap) -> compute.Allocation:
    allocation = compute.marginal_allocation(unit_price, backorder_prob, expected_backorders, cost_cap)
    expected = _one_by_one(
        unit_price, [r.tolist() for r in backorder_prob], [ebo.tolist() for ebo in expected_backorders], cost_cap
    )
    for name, got, want in zip(allocation._fields, allocation, expected, strict=True):
        assert got.dtype == want.dtype, name
        np.testing.assert_array_equal(got, want, err_msg=name)
    return allocation


def _tables(*backorder_prob: list[float]) -> tuple[list[np.ndarray], list[np.ndarray]]:
    r = [np.array(own) for own in backorder_prob]
    return r, [10.0 * (j + 1) - np.concatenate([[0.0], np.cumsum(own)[:-1]]) for j, own in enumerate(r)]


@pytest.mark.parametrize(
    ("unit_price", "backorder_prob", "cost_cap", "purchased"),
    [
        # equal quotients: all of the first item's, then the next one's
        ([2.0, 1.0, 1.0], [[1.0, 1.0, 0.5, 0.1], [0.5, 0.5, 0.25, 0.1], [0.5, 0.25, 0.1]], 99.0, [0, 0, 1, 1, 2, 0, 1, 2]),
        # the step that crosses the cap is taken, and one that ends at it is the last
        ([2.0, 3.0], [[1.0, 0.6, 0.1], [0.9, 0.3, 0.1]], 4.5, [0, 0, 1]),
        ([2.0, 3.0], [[1.0, 0.6, 0.1], [0.9, 0.3, 0.1]], 4.0, [0, 0]),
        # costs that add up to a rounding below the cap, 0.1 * 3 being 0.30000000000000004
        ([0.1, 0.1], [[1.0, 0.9, 0.8, 0.7, 0.6], [0.5, 0.1]], 0.1 * 3, [0, 0, 0]),
        ([0.1, 0.1], [[1.0, 0.9, 0.8, 0.7, 0.6, 0.55, 0.52, 0.51, 0.505, 0.504, 0.503], [0.5, 0.1]], 0.8, [0] * 9),
        # tables of one row, nothing to buy
        ([1.0, 1.0], [[0.9], [0.8, 0.1]], 99.0, [1]),
        ([1.0, 1.0], [[0.9], [0.8]], 99.0, []),
        # quotients of zero and below are bought too, after every other
        ([1.0, 1.0], [[0.5, 0.0, -1e-17, 0.0], [0.2, 0.0, -0.1, 0.0]], 99.0, [0, 1, 0, 1, 0, 1]),
        # a quotient that rises is bought right after the one before it, whatever it is
        ([1.0, 1.0, 1.0], [[0.4, 0.3, 0.1], [0.5, 0.2, 0.9, 0.2, 0.1, 0.0], [0.2, 0.2, 0.1]], 99.0, [1, 0, 0, 1, 1, 1, 2, 2, 1]),
    ],
)
def test_the_purchases_are_those_of_buying_one_by_one(way, unit_price, backorder_prob, cost_cap, purchased):
    allocation = _assert_as_one_by_one(unit_price, *_tables(*backorder_prob), cost_cap)

    assert allocation.purchased.tolist() == [-1, *purchased]


def test_random_purchases_are_those_of_buying_one_by_one(way):
    rng = random.Random(8)
    seen = dict.fromkeys(["tied", "rises", "negative", "one row", "crossed", "met", "never reached"], 0)
    for case in range(600):
        items = rng.choice([1, 2, 5, 40])
        # coarse values, so that quotients tie within and between items, or fine ones
        draw = (lambda: rng.choice([0.0, 0.125, 0.25, 0.5, 1.0])) if case % 2 else rng.random
        backorder_prob = []
        for _ in range(items):
            r = [draw() for _ in range(rng.choice([1, 2, 9, 30]))]
            if rng.random() < 0.8:
                r.sort(reverse=True)
            if rng.random() < 0.1:
                r = [x - 0.3 for x in r]
            backorder_prob.append(r)
        unit_price = [rng.choice([0.5, 1.0, 2.0]) if case % 2 else rng.uniform(0.1, 20.0) for _ in range(items)]
        cost_cap = rng.choice([0.25, 3.0, 20.0, 1e9])

        allocation = _assert_as_one_by_one(unit_price, *_tables(*backorder_prob), cost_cap)

        values, end = allocation.marginal_value[1:], allocation.cumulative_cost[-1]
        seen["tied"] += bool((np.diff(values) == 0).any())
        seen["rises"] += bool((np.diff(values) > 0).any())
        seen["negative"] += bool((values < 0).any())
        seen["one row"] += any(len(r) == 1 for r in backorder_prob)
        seen["crossed" if end > cost_cap else "met" if end == cost_cap else "never reached"] += 1
    assert min(seen.values()) >= 20, seen


def test_the_total_never_rises_with_items_many_orders_of_magnitude_apart(way):
    means = [1e12, 3e5, 40.0, 0.7, 1e-9]
    tables = [backorder_table(SingleBaseSingleLRUInput(demand_rate=mean, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=150)) for mean in means]
    unit_price = [1e3, 1e3, 1.0, 0.01, 1e-9]
    backorders = [table["expected_backorders"].to_numpy() for table in tables]

    allocation = _assert_as_one_by_one(unit_price, [table["backorder_prob"].to_numpy() for table in tables], backorders, 2e5)

    assert (allocation.stock[-1] > 0).all()
    assert (np.diff(allocation.expected_backorders) <= 0).all()
    own = np.column_stack([ebo[allocation.stock[:, j]] for j, ebo in enumerate(backorders)])
    assert allocation.expected_backorders.tolist() == [math.fsum(row) for row in own.tolist()]


def test_tables_of_decimals_are_bought_from_one_by_one(monkeypatch, params):
    doubles = analytic_efficient_solutions(params)

    def sorted_purchases(*args):
        raise AssertionError("Decimals were sorted")

    monkeypatch.setattr(compute, "_sorted_purchases", sorted_purchases)
    monkeypatch.setattr(compute, "SORTED_FROM", 0)
    raised = analytic_efficient_solutions(params, raised_precision=True)

    assert raised["item_purchased"].tolist() == doubles["item_purchased"].tolist()
    with pytest.raises(AssertionError, match="sorted"):
        analytic_efficient_solutions(params)


# --- existing quantity ---


def holding(params: SingleBaseMultiLRUInput, *stocks: int, **update) -> SingleBaseMultiLRUInput:
    items = [item.model_copy(update={"existing_quantity": s}) for item, s in zip(params.items, stocks, strict=True)]
    return SingleBaseMultiLRUInput(**params.model_dump() | {"items": [item.model_dump() for item in items]} | update)


def stocks_of(table: pd.DataFrame) -> pd.DataFrame:
    return table.filter(like="stock_level_")


STOCK_CASES = {
    "example": lambda: SPEC.example,
    "no cost cap": lambda: SPEC.example.model_copy(update={"cost_cap": None, "number_of_systems": None}),
}


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("case", STOCK_CASES)
def test_no_existing_quantity_written_out_is_none_given(case, raised_precision):
    raw = STOCK_CASES[case]()
    left_out = SingleBaseMultiLRURawInput(
        **raw.model_dump(exclude={"items"}), items=[item.model_dump(exclude={"existing_quantity"}) for item in raw.items]
    )
    zeros = left_out.model_copy(update={"items": [item.model_copy(update={"existing_quantity": 0}) for item in left_out.items]})
    precision = {"raised_precision": raised_precision}

    one, other = resolve(left_out), resolve(zeros)

    assert one == other
    table = analytic_efficient_solutions(one, **precision)
    pd.testing.assert_frame_equal(analytic_efficient_solutions(other, **precision), table, check_exact=True)
    assert table_rows(one, **precision) == table_rows(other, **precision)
    assert compute.work(one, **precision) == compute.work(other, **precision)
    assert precompute(left_out, one, **precision) == precompute(zeros, other, **precision)
    assert postcheck(one, table, **precision) == postcheck(other, table, **precision)
    assert not [check for check in precompute(zeros, other) if "already owned" in check.finding]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_step_0_is_the_existing_quantity_at_no_cost(params, raised_precision):
    held = holding(params, 4, 0, 3, number_of_systems=12)

    table = analytic_efficient_solutions(held, raised_precision=raised_precision)

    first = table.iloc[0]
    assert stocks_of(table).iloc[0].tolist() == [4, 0, 3]
    assert first["cumulative_cost"] == 0 and first["item_purchased"] is None
    own = item_tables(params, raised_precision=raised_precision)
    ebos = [float(own[name]["expected_backorders"].iloc[s]) for name, s in (("engine", 4), ("pump", 0), ("sensor", 3))]
    assert first["expected_backorders"] == pytest.approx(math.fsum(ebos), rel=1e-15)
    assert first["availability"] == pytest.approx(math.prod(1 - ebo / 12 for ebo in ebos), rel=1e-12)
    assert len(table) <= table_rows(held, raised_precision=raised_precision)


def test_only_what_is_bought_is_paid_for_and_no_row_holds_less(params):
    held = holding(params, 9, 5, 0)

    table = analytic_efficient_solutions(held)

    bought = stocks_of(table) - [9, 5, 0]
    assert (bought >= 0).all(axis=None)
    assert table["cumulative_cost"].tolist() == pytest.approx((bought * [100.0, 250.0, 20.0]).sum(axis=1).tolist())
    # the cap is on what is bought: the first step to reach it is the last
    assert table["cumulative_cost"].iloc[-1] >= held.cost_cap > table["cumulative_cost"].iloc[-2]
    within = basket_for_target(table, budget=500.0)
    assert 0 < within["cumulative_cost"] <= 500.0
    assert within["stock_level_engine"] >= 9


@pytest.mark.parametrize("raised_precision", [False, True])
def test_starting_at_a_row_goes_on_as_the_list_from_no_stock_does(way, params, raised_precision):
    # a cap between two steps' costs, so that rounding decides nothing
    whole = analytic_efficient_solutions(
        params.model_copy(update={"cost_cap": 2005.0, "number_of_systems": 12}), raised_precision=raised_precision
    )
    assert abs(whole["cumulative_cost"] - 2005.0).min() > 1

    for k in (1, len(whole) // 2, len(whole) - 2):
        row = whole.iloc[k]
        held = holding(
            params, *stocks_of(whole).iloc[k].tolist(), cost_cap=2005.0 - row["cumulative_cost"], number_of_systems=12
        )
        table = analytic_efficient_solutions(held, raised_precision=raised_precision)

        rest = whole.iloc[k:].reset_index(drop=True).rename_axis("step")
        assert len(table) == len(rest) > 1
        same = ["item_purchased", "marginal_value", "expected_backorders", "availability", *stocks_of(rest)]
        pd.testing.assert_frame_equal(table[same].iloc[1:], rest[same].iloc[1:], check_exact=True)
        assert table["cumulative_cost"].tolist() == pytest.approx(
            (rest["cumulative_cost"] - row["cumulative_cost"]).tolist(), abs=1e-9
        )


def test_no_stocks_at_or_above_those_held_are_better_for_a_rows_cost():
    items = [
        LRUItem(item_name="a", demand_rate=1.0, repair_turnaround_time=2.0, unit_price=3.0, max_stock_level=8, existing_quantity=3),
        LRUItem(item_name="b", demand_rate=2.0, repair_turnaround_time=1.0, unit_price=5.0, max_stock_level=8),
        LRUItem(item_name="c", demand_rate=0.5, repair_turnaround_time=1.0, unit_price=2.0, max_stock_level=8, existing_quantity=1),
    ]
    params = SingleBaseMultiLRUInput(items=items, cost_cap=1000.0)
    own = [table["expected_backorders"].tolist() for table in item_tables(params).values()]
    points = []
    for stock in itertools.product(*(range(item.existing_quantity, item.max_stock_level + 1) for item in items)):
        cost = sum((s - item.existing_quantity) * item.unit_price for s, item in zip(stock, items, strict=True))
        points.append((cost, sum(ebo[s] for ebo, s in zip(own, stock, strict=True))))

    table = analytic_efficient_solutions(params)

    assert len(table) == 5 + 8 + 7 + 1 == table_rows(params)
    for _, row in table.iterrows():
        best = min(ebo for cost, ebo in points if cost <= row["cumulative_cost"] + 1e-9)
        assert row["expected_backorders"] == pytest.approx(best, rel=1e-9)


@pytest.mark.parametrize("cost_cap", [None, 1000.0])
def test_items_all_at_their_horizon_give_step_0_alone(cost_cap):
    items = [
        ItemRawInput(item_name=name, demand_rate=1.0, repair_turnaround_time=2.0, unit_price=cost, max_stock_level=s, existing_quantity=s)
        for name, cost, s in (("a", 7.0, 3), ("b", 5.0, 0))
    ]

    params = resolve(SingleBaseMultiLRURawInput(items=items, cost_cap=cost_cap))

    assert params.cost_cap == (cost_cap or 5.0)
    table = analytic_efficient_solutions(params)
    assert len(table) == table_rows(params) == 1
    assert stocks_of(table).iloc[0].tolist() == [3, 0]


def test_existing_quantity_that_meets_a_target_costs_nothing_and_one_beyond_the_fleet_is_blank(params):
    held = analytic_efficient_solutions(holding(params, 9, 6, 7, number_of_systems=12))

    baskets = basket_for_availability_targets(held, [0.8, 0.95])

    assert held["availability"].iloc[0] > 0.95
    assert baskets["cumulative_cost"].tolist() == [0.0, 0.0]
    assert baskets["stock_level_engine"].tolist() == [9, 9]

    # engine's 3 units in repair less the one held, over a fleet of 1
    short = holding(params, 1, 5, 5, number_of_systems=1)
    table = analytic_efficient_solutions(short)
    assert math.isnan(table["availability"].iloc[0]) and table["availability"].iloc[-1] > 0
    assert [check.level for check in postcheck(short, table)].count("warning") == 1


def test_the_existing_quantity_is_recorded_once_without_names(params):
    raised = {"raised_precision": True}
    for keywords in ({}, raised):
        (check,) = [c for c in precompute(None, holding(params, 4, 0, 3), **keywords) if "already owned" in c.finding]
        assert check.level == "info" and "already owned: 7 in all" in check.finding
        assert "cumulative_cost and cost_cap count what is bought above them" in check.decision
        assert not any(item.item_name in check.finding + check.decision for item in params.items)


def test_existing_quantity_past_what_decimals_resolve_is_not_told_to_lower_the_cap(params):
    raised = {"raised_precision": True}
    values = params.model_dump()
    deep = SingleBaseMultiLRUInput(**values | {"items": [item | {"max_stock_level": 120} for item in values["items"]]})
    held = holding(deep, 120, 120, 120)

    (warning,) = [c for c in postcheck(held, analytic_efficient_solutions(held, **raised), **raised) if c.level == "warning"]

    # step 0 is the only row, and neither bound moves it
    assert warning.decision.endswith("or read them as zero.")
    warnings = [c for c in postcheck(deep, analytic_efficient_solutions(deep.model_copy(update={"cost_cap": 1e300}), **raised), **raised) if c.level == "warning"]
    assert warnings and all(c.decision.endswith("or read them as zero, or lower cost_cap or max_stock_level.") for c in warnings)


def test_the_defaults_start_from_the_existing_quantity():
    pump, avionics, sensor = SPEC.example.items
    default = resolve(SPEC.example).items[0].max_stock_level
    raw = SPEC.example.model_copy(
        update={"items": [pump.model_copy(update={"existing_quantity": default + 5}), avionics.model_copy(update={"existing_quantity": 4}), sensor], "cost_cap": None}
    )

    params = resolve(raw)

    assert [item.existing_quantity for item in params.items] == [default + 5, 4, 0]
    assert params.items[0].max_stock_level == default + 5
    assert params.items[1].max_stock_level == resolve(SPEC.example).items[1].max_stock_level
    assert params.cost_cap == sum((i.max_stock_level - i.existing_quantity) * i.unit_price for i in params.items[1:])


def test_a_existing_quantity_above_the_horizon_is_refused_by_name(params):
    message = "engine: its existing quantity, 21, is above its max_stock_level, 20"
    with pytest.raises(ValidationError, match=message):
        LRUItem(**params.items[0].model_dump() | {"existing_quantity": 21})
    frames = SPEC.tabular.to_frames(SPEC.example)
    items = frames["items"].assign(max_stock_level=[None, 20, 20], existing_quantity=[500, 20, 21])

    with pytest.raises(TabularInputError) as caught:
        SPEC.tabular.from_frames(frames | {"items": items})

    (problem,) = caught.value.problems
    assert (problem.sheet, problem.row, problem.column, problem.kind) == ("items", 2, None, "stock_above_horizon")
    assert problem.message.startswith("sensor_pod: its existing quantity, 21, is above its max_stock_level, 20")


def test_least_stocks_of_no_table_or_beyond_one_are_refused(params):
    tables = item_tables(params)
    with pytest.raises(ValueError, match="least_stocks names rotor"):
        efficient_solutions(tables, 100.0, least_stocks={"rotor": 1})
    with pytest.raises(ValueError, match="engine: its least stock, 21, is above its table's last, 20"):
        efficient_solutions(tables, 100.0, least_stocks={"engine": 21})
    with pytest.raises(ValueError, match="engine: its least stock, -1, is below 0"):
        efficient_solutions(tables, 100.0, least_stocks={"engine": -1})


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_the_list_is_that_of_the_same_existing_quantity_and_paid_for(params, raised_precision):
    # pipelines of 3.4, 1.5 and 2.0; more of the pump is already owned than its mean
    stocks = {"engine": 3, "pump": 4, "sensor": 2}
    engine, pump, sensor = params.items
    items = [engine.model_copy(update={"repair_turnaround_time": 1.7}), pump.model_copy(update={"existing_quantity": 4}), sensor]
    off = params.model_copy(update={"items": items, "number_of_systems": 30})
    on = off.model_copy(update={"items": [item.model_copy(update={"start_at_pipeline_mean": True}) for item in items]})
    cost = 3 * 100.0 + 2 * 20.0
    held = off.model_copy(
        update={
            "items": [item.model_copy(update={"existing_quantity": stocks[item.item_name]}) for item in items],
            "cost_cap": off.cost_cap - cost,
        }
    )

    table = analytic_efficient_solutions(on, raised_precision=raised_precision)

    expected = analytic_efficient_solutions(held, raised_precision=raised_precision)
    pd.testing.assert_frame_equal(
        table, expected.assign(cumulative_cost=expected["cumulative_cost"] + cost), check_exact=True
    )
    assert table.filter(like="stock_level_").iloc[0].tolist() == list(stocks.values())


def test_the_list_from_the_pipelines_means_joins_the_one_without_the_option(params):
    off = params.model_copy(update={"number_of_systems": 30})
    items = [item.model_copy(update={"start_at_pipeline_mean": True}) for item in off.items]
    on = analytic_efficient_solutions(off.model_copy(update={"items": items}))
    columns = [*(f"stock_level_{item.item_name}" for item in items), "expected_backorders", "availability"]
    without = analytic_efficient_solutions(off)

    joined = without[(without[columns[:3]] >= on[columns[:3]].iloc[0]).all(axis=1)]

    assert on[columns[:3]].iloc[0].tolist() == [3, 1, 2] and len(joined) > 5
    # the list without the option bought more than the start of some items before the last item held its own
    first = int((on[columns[:3]] == joined[columns[:3]].iloc[0]).all(axis=1).idxmax())
    assert on.loc[first:, columns[:3]].to_numpy().tolist() == joined[columns[:3]].to_numpy().tolist()
    for column in columns[3:]:
        assert on.loc[first:, column].tolist() == pytest.approx(joined[column].tolist(), rel=1e-12)


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> per-item tables + marginal
    allocation -> outputs, written to real files for hand inspection."""
    raw = SingleBaseMultiLRURawInput(
        items=[
            ItemRawInput(
                number_of_systems=40,
                operating_hours_per_system=6.0,
                operating_hours_time_unit="day",
                mtbr_hours=120.0,  # low enough that the 80% target isn't met at s=0
                repair_turnaround_time=10.0,
                repair_turnaround_time_unit="day",
                unit_price=8500.0,
                item_name="hydraulic_pump",
            ),
            ItemRawInput(
                number_of_systems=40,
                operating_hours_per_system=6.0,
                operating_hours_time_unit="day",
                mtbr_hours=240.0,
                repair_turnaround_time=5.0,
                repair_turnaround_time_unit="day",
                unit_price=3000.0,
                item_name="avionics_module",
            ),
            ItemRawInput(
                number_of_systems=40,
                operating_hours_per_system=6.0,
                operating_hours_time_unit="day",
                mtbr_hours=80.0,
                repair_turnaround_time=2.0,
                repair_turnaround_time_unit="day",
                unit_price=500.0,
                item_name="sensor_pod",
            ),
        ],
        # high enough for the algorithm to reach all 3 availability targets
        # below with every item's stock level > 0 at the lowest one
        cost_cap=500_000.0,
        number_of_systems=40,
    )
    params = resolve(raw)
    table = analytic_efficient_solutions(params)
    baskets = basket_for_availability_targets(table, availability_targets=[0.80, 0.90, 0.95])

    output_dir = write_end_to_end_outputs(
        "single_base_multi_lru",
        raw_input=pd.DataFrame([item.model_dump() for item in raw.items]),
        sheets={"efficient_solutions": table, "availability_targets": baskets},
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_item": plot_stock_levels_by_item(table),
        },
    )

    assert (output_dir / "input.csv").exists()
    assert (output_dir / "outputs.xlsx").exists()
    assert (output_dir / "efficient_curve.png").exists()
    assert (output_dir / "stock_levels_by_item.png").exists()
