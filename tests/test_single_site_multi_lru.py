import heapq
import math
import random

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import single_site_multi_lru_cases as cases
from e2e_helpers import write_end_to_end_outputs
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure

from logistics_optim.models.single_site_multi_lru import (
    ItemRawInput,
    LRUItem,
    SingleSiteMultiLRUInput,
    SingleSiteMultiLRURawInput,
    analytic_efficient_solutions,
    basket_for_availability_targets,
    basket_for_target,
    compute,
    efficient_solutions,
    item_tables,
    optimal_solution,
    resolve,
)
from logistics_optim.models.single_site_multi_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.models.single_site_single_lru import SingleSiteSingleLRUInput
from logistics_optim.models.single_site_single_lru.compute import backorder_table

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params
way = cases.way


def test_item_tables_match_model_1_directly(params):
    tables = item_tables(params)
    assert set(tables) == {"engine", "pump", "sensor"}
    for item in params.items:
        expected = backorder_table(
            SingleSiteSingleLRUInput(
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
    params = SingleSiteMultiLRUInput(items=items, cost_cap=1e6)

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

    table = analytic_efficient_solutions(SingleSiteMultiLRUInput(items=items, cost_cap=3.0))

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
    tables = [backorder_table(SingleSiteSingleLRUInput(demand_rate=mean, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=150)) for mean in means]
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


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> per-item tables + marginal
    allocation -> outputs, written to real files for hand inspection."""
    raw = SingleSiteMultiLRURawInput(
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
        "single_site_multi_lru",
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
