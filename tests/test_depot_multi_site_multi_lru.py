import itertools
import math

import pandas as pd
import pytest
from depot_multi_site_multi_lru_cases import (
    PLACES,
    direct_backorders,
    lower_hull,
    small,
    stocks_at,
)
from e2e_helpers import write_end_to_end_outputs

from logistics_optim.models.depot_multi_site_multi_lru import (
    EXAMPLE,
    SPEC,
    analytic_total_efficient_curve,
    as_model_3,
    basket_for_availability_targets,
    compute,
    item_curves,
    postcheck,
    precompute,
    resolve,
    table_rows,
    total_efficient_curve,
)
from logistics_optim.models.depot_multi_site_multi_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_item_and_location,
)
from logistics_optim.models.depot_multi_site_single_lru import analytic_efficient_curve
from logistics_optim.models.depot_multi_site_single_lru import (
    postcheck as model_3_postcheck,
)


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_the_rows_are_the_hull_of_every_stock_combination(approximation):
    params = small(approximation=approximation)
    points = []
    for item in params.items:
        splits = [s for s in itertools.product(range(item.max_stock_level + 1), repeat=3) if sum(s) <= item.max_stock_level]
        points.append([(item.unit_price * sum(s), direct_backorders(params, item, s)) for s in splits])
    hull = lower_hull([(xa + xb, ya + yb) for (xa, ya), (xb, yb) in itertools.product(*points)])

    table = analytic_total_efficient_curve(params)

    for _, row in table.iterrows():
        x, y = row["cumulative_cost"], row["expected_backorders"]
        (xa, ya), (xb, yb) = next((a, b) for a, b in itertools.pairwise(hull) if a[0] - 1e-9 <= x <= b[0] + 1e-9)
        assert y == pytest.approx(ya + (yb - ya) * (x - xa) / (xb - xa), rel=1e-9)
        assert y == pytest.approx(
            sum(direct_backorders(params, item, stocks_at(row, item.item_name)) for item in params.items), rel=1e-9
        )
    reached = {round(cost, 9) for cost in table["cumulative_cost"]}
    assert len(hull) > 5 and {x for x, _ in hull} <= reached


def test_every_row_adds_up_efficient_rows_of_model_3s_curves():
    params = resolve(EXAMPLE)
    places = ("depot", "north", "south", "east")
    efficient = {}
    for item in params.items:
        curve = analytic_efficient_curve(as_model_3(params, item))
        efficient[item.item_name] = {
            tuple(row[[f"stock_level_{place}" for place in places]]): (row["cumulative_cost"], row["expected_backorders"])
            for _, row in curve[curve["efficient"]].iterrows()
        }

    table = analytic_total_efficient_curve(params)

    before = stocks_before = None
    for _, row in table.iterrows():
        # a KeyError for a stock that is not an efficient row's
        own = {name: rows[stocks_at(row, name, places)] for name, rows in efficient.items()}
        assert row["cumulative_cost"] == pytest.approx(math.fsum(cost for cost, _ in own.values()), rel=1e-15)
        assert row["expected_backorders"] == math.fsum(ebo for _, ebo in own.values())
        if before is not None:
            changed = [name for name in own if own[name] != before[name]]
            assert changed == [row["item_purchased"]]
            (name,) = changed
            cost, drop = own[name][0] - before[name][0], before[name][1] - own[name][1]
            assert row["marginal_value"] == pytest.approx(drop / cost)
            assert row["units_purchased"] == sum(stocks_at(row, name, places)) - sum(stocks_before[name])
        before, stocks_before = own, {name: stocks_at(row, name, places) for name in own}
    # the sum at a row keeps its digits far down the list, where a running total has lost them
    assert 0 < table["expected_backorders"].iloc[-1] < 1e-11
    assert (table["units_purchased"] > 1).any()
    assert (table.filter(like="stock_level_").diff() < 0).any(axis=None)


def curve(points: list[tuple[int, float, float]], *, skipped: tuple[int, ...] = ()) -> pd.DataFrame:
    """A per-LRU curve by hand: (total stock, cost, expected backorders), all its stock at the depot."""
    total, cost, ebo = zip(*points, strict=True)
    return pd.DataFrame(
        {
            "stock_level_depot": total,
            "stock_level_n": 0,
            "cumulative_cost": cost,
            "expected_backorders": ebo,
            "efficient": [k not in skipped for k in total],
        },
        index=pd.Index(total, name="total_stock"),
    )


def test_curves_given_as_tables_are_combined_steepest_segment_first():
    table = total_efficient_curve(
        {
            # quotients 4, then 1 a unit over two units, then 0.5
            "a": curve([(0, 0.0, 10.0), (1, 1.0, 6.0), (2, 2.0, 5.8), (3, 3.0, 4.0), (4, 4.0, 3.5)], skipped=(2,)),
            # quotients 1, the same as a's second segment, and 0.75
            "b": curve([(0, 0.0, 5.0), (1, 2.0, 3.0), (2, 4.0, 1.5)]),
        },
        cost_cap=100.0,
    )

    assert table["item_purchased"].tolist() == [None, "a", "a", "b", "b", "a"]
    assert table["units_purchased"].tolist() == [0, 1, 2, 1, 1, 1]
    assert table["marginal_value"].tolist()[1:] == [4.0, 1.0, 1.0, 0.75, 0.5]
    assert table["cumulative_cost"].tolist() == [0.0, 1.0, 3.0, 5.0, 7.0, 8.0]
    assert table["expected_backorders"].tolist() == [15.0, 11.0, 9.0, 7.0, 5.5, 5.0]
    assert table["stock_level_a_depot"].tolist() == [0, 1, 3, 3, 3, 4]
    assert table["stock_level_b_depot"].tolist() == [0, 0, 0, 1, 2, 2]
    assert table.index.name == "step" and "availability" not in table.columns


def test_of_equally_steep_segments_the_first_lrus_is_taken():
    one = curve([(0, 0.0, 2.0), (1, 1.0, 1.0), (2, 2.0, 0.5)])

    for names in (["a", "b"], ["b", "a"]):
        table = total_efficient_curve(dict.fromkeys(names, one), cost_cap=10.0)
        assert table["item_purchased"].tolist()[1:] == [*names, *names]


@pytest.mark.parametrize(("cost_cap", "rows"), [(3.0, 3), (2.9, 2), (0.5, 1)])
def test_the_list_stops_at_the_first_segment_that_passes_the_cap(cost_cap, rows):
    curves = {
        "a": curve([(0, 0.0, 10.0), (1, 1.0, 6.0), (3, 3.0, 4.0)]),
        # cheap enough for what is left, but less steep than a's two units
        "b": curve([(0, 0.0, 5.0), (1, 0.4, 4.9)]),
    }

    table = total_efficient_curve(curves, cost_cap)

    assert len(table) == rows
    assert table["stock_level_b_depot"].max() == 0


def test_a_cap_equal_to_a_basket_up_to_rounding_buys_it():
    # 0.1 * 3 + 0.2 * 2 is 0.7000000000000001 in doubles
    curves = {
        "a": curve([(0, 0.0, 9.0), (3, 0.1 * 3, 3.0)]),
        "b": curve([(0, 0.0, 9.0), (2, 0.2 * 2, 5.0)]),
    }
    assert 0.1 * 3 + 0.2 * 2 > 0.7

    assert len(total_efficient_curve(curves, 0.7)) == 3
    assert len(total_efficient_curve(curves, 0.7 - 1e-6)) == 2


@pytest.mark.parametrize("cost_cap", [1.0, 4.0, 6.5, 9.2, 12.3])
def test_no_row_costs_more_than_the_cap_and_the_rows_are_the_first_of_the_uncapped_list(cost_cap):
    everything = analytic_total_efficient_curve(small())

    table = analytic_total_efficient_curve(small(cost_cap=cost_cap))

    within = everything[everything["cumulative_cost"] <= cost_cap + 1e-9]
    assert (table["cumulative_cost"] <= cost_cap + 1e-9).all()
    # a curve cut at the cap may end inside the last segment, never before it
    assert len(table) >= len(within) > 1
    stock = [column for column in table.columns if column.startswith("stock_level_")]
    pd.testing.assert_frame_equal(table[stock].iloc[: len(within)], within[stock])


def test_without_a_cap_the_last_row_is_the_end_of_every_lrus_curve():
    params = resolve(EXAMPLE)
    assert EXAMPLE.cost_cap is None

    last = analytic_total_efficient_curve(params).iloc[-1]

    for item, _, own in item_curves(params):
        end = own[own["efficient"]].iloc[-1]
        assert sum(stocks_at(last, item.item_name, ("depot", "north", "south", "east"))) == end.name
        assert end.name == item.max_stock_level


def test_a_horizon_of_0_buys_none_of_the_lru():
    params = small()
    none = params.items[0].model_copy(update={"max_stock_level": 0})

    table = analytic_total_efficient_curve(small(items=[none, params.items[1]]))

    assert table["item_purchased"].tolist()[1:] == ["radar"] * 5
    assert table["expected_backorders"].iloc[0] == analytic_total_efficient_curve(params)["expected_backorders"].iloc[0]


# --- availability ---


def test_availability_is_the_product_over_the_lrus_and_blank_where_one_exceeds_the_fleet():
    params = small(number_of_systems=3)
    pump, radar = params.items

    table = analytic_total_efficient_curve(params)

    blank = 0
    for _, row in table.iterrows():
        ebos = [direct_backorders(params, item, stocks_at(row, item.item_name)) for item in (pump, radar)]
        if max(ebos) > 3:
            blank += 1
            assert math.isnan(row["availability"])
        else:
            assert row["availability"] == pytest.approx((1 - ebos[0] / 3) * (1 - ebos[1] / 3), rel=1e-9)
    assert 0 < blank < len(table)
    (warning,) = [check for check in postcheck(params, table) if check.level == "warning"]
    assert warning.item == "pump"
    assert warning.finding.startswith(f"availability is blank in {blank} of {len(table)} steps, the first at step 0")


def test_several_units_per_system_are_warned_about_by_lru_and_change_nothing():
    pump, *others = EXAMPLE.items
    raw = EXAMPLE.model_copy(update={"items": [pump.model_copy(update={"quantity_per_system": 2}), *others]})

    assert resolve(raw) == resolve(EXAMPLE)
    checks = [check for check in precompute(raw, resolve(raw)) if check.level == "warning"]
    assert [check.item for check in checks] == ["hydraulic_pump"]
    assert checks[0].finding.startswith("quantity_per_system is 2")
    without_fleet = resolve(raw).model_copy(update={"number_of_systems": None})
    assert not [check for check in precompute(raw, without_fleet) if check.level == "warning"]


# --- the checks ---


def test_a_pipeline_that_cannot_be_computed_is_refused_by_lru_and_place():
    pump, radar = small().items
    huge = small(items=[pump, radar.model_copy(update={"repair_turnaround_time": 1e50})])

    for computed in (lambda: precompute(None, huge, raised_precision=True), lambda: analytic_total_efficient_curve(huge, raised_precision=True)):
        with pytest.raises(ValueError, match="^radar at the depot: the mean number of units in its pipeline"):
            computed()
    slow = small(items=[pump, radar], transit_time_depot_to_site=1e50)
    with pytest.raises(ValueError, match="^pump at n: "):
        precompute(None, slow, raised_precision=True)


def test_the_lrus_whose_horizon_ends_their_curve_are_named():
    def ended(cost_cap: float) -> list[str]:
        return [check.item for check in precompute(None, small(cost_cap=cost_cap)) if "max_stock_level" in check.finding]

    # pump ends at 6 spares of 1, radar at 5 of 1.7
    assert ended(1000.0) == ["pump, radar"]
    assert ended(10.2) == ["pump, radar"]
    assert ended(10.1) == ["pump"]
    assert ended(7.0) == ["pump"]
    assert ended(6.9) == []


def test_what_model_3_finds_on_an_lrus_curve_is_recorded_under_its_name():
    # no transit to the sites and a stock far past the depot's pipeline: the recursions lose its backorders
    params = small(transit_time_depot_to_site=0.0)
    pump, radar = params.items
    params = small(transit_time_depot_to_site=0.0, items=[pump.model_copy(update={"max_stock_level": 60}), radar])
    expected = {
        item.item_name: [
            (check.finding, check.decision, check.level)
            for check in model_3_postcheck(
                as_model_3(params, item),
                analytic_efficient_curve(as_model_3(params, item), raised_precision=True),
                raised_precision=True,
            )
            if check.level == "warning"
        ]
        for item in params.items
    }
    assert expected["pump"] and not expected["radar"]

    table = analytic_total_efficient_curve(params, raised_precision=True)
    checks = postcheck(params, table, raised_precision=True)

    assert [(c.finding, c.decision, c.level) for c in checks if c.item == "pump"] == expected["pump"]
    assert all(check.level == "warning" for check in checks)


def test_raised_precision_computes_every_curve_in_decimals_and_agrees_with_doubles(monkeypatch):
    asked = []
    original = compute.model_3.analytic_efficient_curve

    def recorded(params, *, raised_precision=False, **keywords):
        asked.append((params.item_name, raised_precision))
        return original(params, raised_precision=raised_precision, **keywords)

    params = resolve(EXAMPLE)
    doubles = analytic_total_efficient_curve(params)
    monkeypatch.setattr(compute.model_3, "analytic_efficient_curve", recorded)
    raised = analytic_total_efficient_curve(params, raised_precision=True)

    assert asked == [(item.item_name, True) for item in params.items]
    pd.testing.assert_frame_equal(raised, doubles, check_exact=False, rtol=1e-9, atol=1e-18)


@pytest.mark.parametrize("cost_cap", [0.5, 3.0, 8.0, 14.5, 1e300])
def test_table_rows_bounds_the_table_and_a_horizon_beyond_the_cap_does_not_loosen_it(cost_cap):
    params = small(cost_cap=cost_cap)
    deep = [item.model_copy(update={"max_stock_level": 10**400}) for item in params.items]

    assert len(analytic_total_efficient_curve(params)) <= table_rows(params) <= 12
    if cost_cap < 100:
        assert table_rows(params.model_copy(update={"items": deep})) <= cost_cap + 3


def test_plots_name_every_lru_and_place():
    table = analytic_total_efficient_curve(small())

    assert plot_efficient_curve(table).axes
    labels = [line.get_label() for line in plot_stock_levels_by_item_and_location(table).axes[0].get_lines()]
    assert labels == [f"{name}_{place}" for name in ("pump", "radar") for place in PLACES]


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> each LRU's curve and the total
    one -> outputs, written to real files for hand inspection."""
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
            **{item.item_name: own for item, _, own in item_curves(params)},
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels_by_item_and_location": plot_stock_levels_by_item_and_location(table),
        },
    )

    # every LRU at the depot and at every site in the cheapest basket, one of them by its demand_rates rows
    assert (baskets.loc[0.80].filter(like="stock_level_") > 0).all()
    assert {row.item_name for row in EXAMPLE.demand_rates} == {"sensor_pod"}
    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_item_and_location.png"):
        assert (output_dir / name).exists()
