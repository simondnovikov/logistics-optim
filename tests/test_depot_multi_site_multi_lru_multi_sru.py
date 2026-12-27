import itertools
import math

import pandas as pd
import pytest
from depot_multi_site_multi_lru_multi_sru_cases import (
    direct_backorders,
    lru,
    places,
    small,
    spent,
    stocks_at,
)
from e2e_helpers import write_end_to_end_outputs

from logistics_optim.models.depot_multi_site_multi_lru_multi_sru import (
    EXAMPLE,
    SPEC,
    DepotMultiSiteMultiLRUMultiSRUInput,
    LRUItem,
    analytic_total_efficient_curve,
    as_model_5,
    basket_for_availability_targets,
    compute,
    efficient_rows,
    family_cost_cap,
    family_curves,
    postcheck,
    precompute,
    resolve,
    table_rows,
    total_efficient_curve,
)
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_family,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    analytic_efficient_curve,
    cost_cap_allowance,
    depot_solutions,
    efficient_curve,
    restricted_curves,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    compute as model_5_compute,
)


def own_stocks(row: pd.Series, item: LRUItem) -> tuple[int, ...]:
    """A row of Model 5's curve: its stocks, in the order of `places`."""
    return tuple(int(row[f"stock_level_{place}"]) for place in places(item))


def lower_hull(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """The vertices of the southwestern boundary of the points' convex hull."""
    lowest: dict[float, float] = {}
    for x, y in points:
        x = round(x, 9)
        lowest[x] = min(y, lowest.get(x, math.inf))
    hull: list[tuple[float, float]] = []
    for x, y in sorted(lowest.items()):
        if hull and y >= hull[-1][1]:
            continue
        while len(hull) >= 2:
            (xa, ya), (xb, yb) = hull[-2:]
            if (yb - ya) * (x - xa) < (y - ya) * (xb - xa):
                break
            hull.pop()
        hull.append((x, y))
    return hull


def test_the_rows_are_the_hull_of_every_combination_of_efficient_rows_and_the_sources_backorders():
    # a cap that every combination is within: the families' own caps added up
    params = small(cost_cap=13.0)
    points = []
    for item in params.items:
        curve = analytic_efficient_curve(as_model_5(params, item))
        efficient = curve[curve["efficient"]]
        points.append(list(zip(efficient["cumulative_cost"], efficient["expected_backorders"], strict=True)))
    hull = lower_hull([(xa + xb, ya + yb) for (xa, ya), (xb, yb) in itertools.product(*points)])

    table = analytic_total_efficient_curve(params)

    for _, row in table.iterrows():
        x, y = row["cumulative_cost"], row["expected_backorders"]
        (xa, ya), (xb, yb) = next((a, b) for a, b in itertools.pairwise(hull) if a[0] - 1e-9 <= x <= b[0] + 1e-9)
        assert y == pytest.approx(ya + (yb - ya) * (x - xa) / (xb - xa), rel=1e-9)
    reached = {round(cost, 9) for cost in table["cumulative_cost"]}
    assert len(hull) > 10 and {x for x, _ in hull} <= reached
    # the backorders at a few rows' stocks, from (5.1)-(5.3)
    for step in (0, 3, len(table) // 2, len(table) - 1):
        row = table.loc[step]
        assert row["expected_backorders"] == pytest.approx(
            sum(direct_backorders(params, item, stocks_at(row, item)) for item in params.items), rel=1e-9
        )
    assert (table.filter(like="stock_level_").max() > 0).all()


def test_every_row_adds_up_efficient_rows_of_model_5s_curves_taken_in_their_order():
    params = resolve(EXAMPLE)
    efficient = {}
    for item in params.items:
        curve = analytic_efficient_curve(as_model_5(params, item))
        assert curve["cumulative_cost"].max() <= family_cost_cap(params, item) + cost_cap_allowance(as_model_5(params, item))
        rows = curve[curve["efficient"]]
        efficient[item.item_name] = {
            own_stocks(row, item): (position, row["cumulative_cost"], row["expected_backorders"])
            for position, (_, row) in enumerate(rows.iterrows())
        }

    table = analytic_total_efficient_curve(params)

    before = None
    for _, row in table.iterrows():
        # a KeyError for a stock that is not an efficient row's
        own = {item.item_name: efficient[item.item_name][stocks_at(row, item)] for item in params.items}
        assert row["cumulative_cost"] == math.fsum(cost for _, cost, _ in own.values())
        assert row["expected_backorders"] == math.fsum(ebo for _, _, ebo in own.values())
        if before is not None:
            changed = [name for name in own if own[name] != before[name]]
            assert changed == [row["item_purchased"]]
            (name,) = changed
            assert own[name][0] > before[name][0]
            cost, drop = own[name][1] - before[name][1], before[name][2] - own[name][2]
            assert row["marginal_value"] == pytest.approx(drop / cost)
        before = own
    assert "units_purchased" not in table.columns
    # a segment can lower one stock while it raises others
    assert (table.filter(like="stock_level_").diff() < 0).any(axis=None)


def test_the_columns_are_a_row_per_step_from_no_stock():
    params = small(number_of_systems=10)

    table = analytic_total_efficient_curve(params)

    stock = [f"stock_level_{item.item_name}_{place}" for item in params.items for place in places(item)]
    assert table.columns.tolist() == [
        "item_purchased",
        "marginal_value",
        "cumulative_cost",
        "expected_backorders",
        "availability",
        *stock,
    ]
    assert table.index.name == "step" and table.index.tolist() == list(range(len(table)))
    assert (table.loc[0, stock] == 0).all() and table.loc[0, "cumulative_cost"] == 0
    assert "availability" not in analytic_total_efficient_curve(small()).columns


def test_two_alike_families_are_bought_in_turn_the_first_listed_first():
    pump = small().items[0]
    twin = lru("twin", (0.5, 0.3), [("valve2", 0.5, 2.0, 0.4), ("seal2", 0.3, 1.0, 0.3)], unit_price=1.0, max_item_cost=6.0)

    for items in ([pump, twin], [twin, pump]):
        table = analytic_total_efficient_curve(small(items=items, cost_cap=4.0))
        names = [item.item_name for item in items]
        assert table["item_purchased"].tolist()[1:7] == [*names, *names, *names]


def curve(points: list[tuple[float, float]], *, skipped: tuple[int, ...] = ()) -> pd.DataFrame:
    """A family's curve by hand, in the shape of Model 5's: (cost, expected backorders) a row, all at the depot."""
    cost, ebo = zip(*points, strict=True)
    return pd.DataFrame(
        {
            "stock_level_depot": range(len(points)),
            "cumulative_cost": cost,
            "expected_backorders": ebo,
            "efficient": [k not in skipped for k in range(len(points))],
        },
        index=pd.RangeIndex(len(points), name="solution"),
    )


def test_efficient_rows_keep_the_first_of_one_cost_and_only_rows_that_lower_the_backorders():
    given = curve([(0.0, 10.0), (1.0, 6.0), (1.0, 6.0), (1.5, 5.0), (2.0, 4.0), (3.0, 4.0), (4.0, 4.0 + 1e-12), (5.0, 3.0)], skipped=(3,))

    kept = efficient_rows(given)

    assert kept.index.tolist() == [0, 1, 4, 7]
    table = total_efficient_curve({"a": kept}, 10.0, allowances={"a": 0.0})
    assert table["cumulative_cost"].tolist() == [0.0, 1.0, 2.0, 5.0]
    assert table["marginal_value"].tolist()[1:] == pytest.approx([4.0, 2.0, 1 / 3])


def test_equal_points_on_a_familys_curve_give_no_step_of_no_cost():
    # no time to the depot and none to repair: a spare SRU and a spare LRU at the depot give one point
    items = [
        lru(name, (1.0, 0.3), [(f"s_{name}", 1.0, 0.5, 1.0)], unit_price=1.0, max_item_cost=8.0, repair_turnaround_time_sru_in_stock=0.0)
        for name in ("a", "b")
    ]
    params = small(items=items, transit_time_site_to_depot=0.0, transit_time_depot_to_site=0.0, cost_cap=16.0)
    own = analytic_efficient_curve(as_model_5(params, items[0]))
    assert own[own["efficient"]]["cumulative_cost"].duplicated().any()

    table = analytic_total_efficient_curve(params)

    assert (table["cumulative_cost"].diff().iloc[1:] > 0).all()
    assert (table["marginal_value"].iloc[1:] >= 0).all()


def test_the_list_stops_at_the_first_segment_that_passes_the_cap_however_long():
    curves = {
        # a long segment, steeper than b's short one
        "a": curve([(0.0, 10.0), (1.0, 6.0), (5.0, 2.0)]),
        "b": curve([(0.0, 5.0), (0.5, 4.9)]),
    }

    for cost_cap, rows in ((5.0, 3), (4.9, 2)):
        table = total_efficient_curve(curves, cost_cap, allowances={"a": 0.0, "b": 0.0})
        assert len(table) == rows
        assert table["stock_level_b_depot"].max() == 0
    # each family's own allowance on the cap
    assert len(total_efficient_curve(curves, 5.0 - 1e-6, allowances={"a": 2e-6, "b": 0.0})) == 3


@pytest.mark.parametrize("cost_cap", [1.0, 3.3, 6.5, 9.2, 12.3])
def test_no_row_costs_more_than_the_cap_nor_a_family_more_than_its_own(cost_cap):
    everything = analytic_total_efficient_curve(small())

    params = small(cost_cap=cost_cap)
    table = analytic_total_efficient_curve(params)

    assert (table["cumulative_cost"] <= cost_cap + 1e-9).all()
    for item in params.items:
        assert (spent(table, item) <= family_cost_cap(params, item) + cost_cap_allowance(as_model_5(params, item)) + 1e-12).all()
    within = everything[everything["cumulative_cost"] <= cost_cap + 1e-9]
    assert len(table) >= len(within) > 1
    stock = [column for column in table.columns if column.startswith("stock_level_")]
    pd.testing.assert_frame_equal(table[stock].iloc[: len(within)], within[stock])


def test_a_cap_a_hair_below_a_basket_buys_it_as_model_5_does():
    # nothing of dear is bought; cheap's curve, as Model 5 computes it, reaches 3 spares of 0.1 under the cap
    dear = lru("dear", (0.5, 0.3), [("d", 0.5, 2.0, 1.0)], unit_price=1.0, max_item_cost=0.5)
    cheap = lru("cheap", (0.5, 0.3), [("c", 0.5, 2.0, 0.1)], unit_price=0.1, max_item_cost=10.0)
    params = small(items=[dear, cheap], cost_cap=0.3 - 1e-11)
    own = analytic_efficient_curve(as_model_5(params, cheap))
    assert own["cumulative_cost"].max() > params.cost_cap

    last = analytic_total_efficient_curve(params).iloc[-1]

    assert last["cumulative_cost"] == pytest.approx(0.3)
    assert sum(stocks_at(last, cheap)) == 3 and sum(stocks_at(last, dear)) == 0


def test_a_familys_max_item_cost_ends_its_curve_where_the_cap_has_room():
    params = small()
    pump, radar = params.items
    short = small(items=[pump.model_copy(update={"max_item_cost": 2.0}), radar])

    table = analytic_total_efficient_curve(short)

    assert spent(table, pump).max() <= 2.0 + 1e-9 < spent(analytic_total_efficient_curve(params), pump).max()
    assert table["item_purchased"].iloc[-1] == "radar"


def test_the_families_whose_max_item_cost_ends_their_curve_are_named():
    def ended(cost_cap: float) -> list[tuple[str, str]]:
        return [(c.item, c.level) for c in precompute(None, small(cost_cap=cost_cap)) if c.finding.startswith("max_item_cost")]

    # pump's own cap is 6, radar's 7
    assert ended(13.0) == [("pump, radar", "info")]
    assert ended(6.5) == [("pump", "info")]
    assert ended(6.0) == []


def test_without_a_cap_every_familys_curve_is_followed_to_its_end():
    raw = EXAMPLE.model_copy(update={"cost_cap": None})
    params = resolve(raw)

    assert params.cost_cap == math.fsum(item.max_item_cost for item in params.items)
    last = analytic_total_efficient_curve(params).iloc[-1]
    for item, _, own in family_curves(params):
        assert stocks_at(last, item) == own_stocks(efficient_rows(own).iloc[-1], item)
    (check,) = [check for check in precompute(raw, params) if check.finding == "No cost_cap was given."]
    assert check.decision.startswith(f"cost_cap is {params.cost_cap:,.15g}: every LRU's max_item_cost added up")


# --- availability ---


def test_availability_is_the_product_over_the_families_and_blank_where_one_exceeds_the_fleet():
    params = small(number_of_systems=2)
    pump, radar = params.items

    table = analytic_total_efficient_curve(params)

    blank = 0
    for _, row in table.iterrows():
        ebos = [direct_backorders(params, item, stocks_at(row, item)) for item in (pump, radar)]
        if max(ebos) > 2:
            blank += 1
            assert math.isnan(row["availability"])
        else:
            assert row["availability"] == pytest.approx((1 - ebos[0] / 2) * (1 - ebos[1] / 2), rel=1e-9)
    assert 0 < blank < len(table)
    short = [item.item_name for item in params.items if direct_backorders(params, item, stocks_at(table.loc[0], item)) > 2]
    assert short == ["pump", "radar"]
    (warning,) = [check for check in postcheck(params, table) if check.level == "warning"]
    assert warning.item == "pump, radar"
    assert warning.finding.startswith(f"availability is blank in {blank} of {len(table)} steps, the first at step 0")


def test_several_units_per_system_are_warned_about_by_lru_and_change_nothing():
    engine, *others = EXAMPLE.items
    raw = EXAMPLE.model_copy(update={"items": [engine.model_copy(update={"quantity_per_system": 2}), *others]})

    assert resolve(raw) == resolve(EXAMPLE)
    checks = [check for check in precompute(raw, resolve(raw)) if check.level == "warning"]
    assert [check.item for check in checks] == ["engine"]
    assert checks[0].finding.startswith("quantity_per_system is 2")
    without_fleet = resolve(raw).model_copy(update={"number_of_systems": None})
    assert not [check for check in precompute(raw, without_fleet) if check.level == "warning"]


# --- the checks ---


def test_a_pipeline_that_cannot_be_computed_is_refused_by_lru_and_place():
    pump, radar = small().items
    huge = small(items=[pump, radar.model_copy(update={"repair_turnaround_time_sru_in_stock": 1e50})])

    for computed in (
        lambda: precompute(None, huge, raised_precision=True),
        lambda: analytic_total_efficient_curve(huge, raised_precision=True),
        lambda: postcheck(huge, pd.DataFrame(), raised_precision=True),
    ):
        with pytest.raises(ValueError, match="^radar at the depot: the mean number of units in its pipeline"):
            computed()
    # an SRU's pipeline is within the depot's, which is named first
    slow_sru = small(items=[pump.model_copy(update={"srus": [pump.srus[0].model_copy(update={"repair_turnaround_time": 1e50})]}), radar])
    with pytest.raises(ValueError, match="^pump at the depot: "):
        precompute(None, slow_sru, raised_precision=True)
    with pytest.raises(ValueError, match="^pump at n: "):
        precompute(None, small(transit_time_depot_to_site=1e50), raised_precision=True)


def test_what_model_5_finds_on_a_familys_curve_is_recorded_under_its_lrus_name(monkeypatch):
    params = small()
    original = compute.model_5.analytic_efficient_curve

    def residue(alone, **keywords):
        curve = original(alone, **keywords)
        if alone.item_name == "pump":
            curve.loc[curve.index[-1], "depot_expected_backorders"] = -1e-15
        return curve

    table = analytic_total_efficient_curve(params)
    monkeypatch.setattr(compute.model_5, "analytic_efficient_curve", residue)
    checks = postcheck(params, table)

    (finding,) = [check for check in checks if check.item == "pump"]
    assert finding.level == "warning" and finding.suggests_raised_precision
    assert finding.finding.startswith("depot_expected_backorders is outside its valid range (at least 0)")
    assert not [check for check in checks if check.item == "radar"]
    # Model 2's record that the steps are in range is left out beside a warning
    assert all(check.level == "warning" for check in checks)
    monkeypatch.setattr(compute.model_5, "analytic_efficient_curve", original)
    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_raised_precision_computes_every_curve_in_decimals_and_agrees_with_doubles(monkeypatch):
    asked = []
    original = compute.model_5.analytic_efficient_curve

    def recorded(params, *, raised_precision=False, **keywords):
        asked.append((params.item_name, raised_precision))
        return original(params, raised_precision=raised_precision, **keywords)

    params = resolve(EXAMPLE)
    doubles = analytic_total_efficient_curve(params)
    monkeypatch.setattr(compute.model_5, "analytic_efficient_curve", recorded)
    raised = analytic_total_efficient_curve(params, raised_precision=True)

    assert asked == [(item.item_name, True) for item in params.items]
    pd.testing.assert_frame_equal(raised, doubles, check_exact=False, rtol=1e-9, atol=1e-18)
    assert precompute(EXAMPLE, params, raised_precision=True)[-2].finding == "Raised precision was requested."


@pytest.mark.parametrize("cost_cap", [0.5, 3.0, 8.0, 13.0, 1e6])
@pytest.mark.parametrize("raised_precision", [False, True])
def test_table_rows_bounds_the_table(cost_cap, raised_precision):
    params = small(cost_cap=cost_cap)

    rows = table_rows(params, raised_precision=raised_precision)

    assert len(analytic_total_efficient_curve(params, raised_precision=raised_precision)) <= rows


def passes_of_step_3(monkeypatch, *, sooner: int = 0) -> list[tuple[int, int]]:
    """From now on, for each SRU solution in turn, how many of its depot stocks Model 5's Step 3 goes through and how
    many there are; where it stops before the last, `sooner` passes sooner."""
    passes, original = [], model_5_compute._site_curves

    def site_curves(params, solutions, least, at_least):
        solutions = list(solutions)
        curves = list(original(params, iter(solutions), least, at_least))
        if len(curves) < len(solutions):
            curves = curves[: max(len(curves) - sooner, 1)]
        passes.append((len(curves), len(solutions)))
        return iter(curves)

    monkeypatch.setattr(model_5_compute, "_site_curves", site_curves)
    return passes


def every_curves_table(params: DepotMultiSiteMultiLRUMultiSRUInput, item: LRUItem) -> pd.DataFrame:
    """A family's curve from Model 5's public step functions, which leave no depot stock out."""
    return efficient_curve(restricted_curves(as_model_5(params, item), least_stocks=item.existing_quantity))


def test_the_depot_stocks_left_out_on_the_example_change_no_familys_curve(monkeypatch):
    params = resolve(EXAMPLE)
    passes = passes_of_step_3(monkeypatch)

    curves = [curve for *_, curve in family_curves(params)]

    made, there = (sum(column) for column in zip(*passes, strict=True))
    step_2 = [depot_solutions(as_model_5(params, item)) for item in params.items]
    assert there == sum(int(table["efficient"].sum()) for table in step_2)
    assert made < 0.6 * there
    for item, curve in zip(params.items, curves, strict=True):
        pd.testing.assert_frame_equal(curve, every_curves_table(params, item), check_exact=True)

    passes.clear()
    analytic_total_efficient_curve(params, raised_precision=True)
    assert all(made == there for made, there in passes) and sum(there for _, there in passes) > 100


def test_a_loop_over_depot_stocks_that_stops_three_passes_sooner_changes_every_familys_curve(monkeypatch):
    params = resolve(EXAMPLE)
    passes_of_step_3(monkeypatch, sooner=3)

    for item, _, curve in family_curves(params):
        with pytest.raises(AssertionError):
            pd.testing.assert_frame_equal(curve, every_curves_table(params, item), check_exact=True)


def test_plots_name_every_lru_place_and_sru():
    params = small()
    table = analytic_total_efficient_curve(params)

    assert plot_efficient_curve(table).axes
    labels = [line.get_label() for line in plot_stock_levels_by_family(table).axes[0].get_lines()]
    assert labels == [f"{item.item_name}_{place}" for item in params.items for place in places(item)]


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> each family's curve and the
    total one -> outputs, written to real files for hand inspection."""
    params = resolve(EXAMPLE)
    table = analytic_total_efficient_curve(params)
    baskets = basket_for_availability_targets(table, availability_targets=[0.80, 0.90, 0.95])
    sheets = SPEC.tabular.to_frames(EXAMPLE)

    output_dir = write_end_to_end_outputs(
        SPEC.name,
        raw_input=pd.concat([sheet.astype(object).assign(sheet=name) for name, sheet in sheets.items()]),
        sheets={
            "total_efficient_curve": table,
            "availability_targets": baskets,
            **{item.item_name: own for item, _, own in family_curves(params)},
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_family": plot_stock_levels_by_family(table),
        },
    )

    # every LRU at the depot and at every site, and every SRU, in the cheapest basket
    assert (baskets.loc[0.80].filter(like="stock_level_") > 0).all()
    assert table["availability"].iloc[0] < 0.80
    assert {row.item_name for row in EXAMPLE.demand_rates} == {"radar"}
    assert any(row.share_of_lru_removals is not None for row in EXAMPLE.srus)
    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_family.png"):
        assert (output_dir / name).exists()
