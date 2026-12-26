import itertools
import math

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.eligibility import check_eligibility, read_frames
from logistics_optim.models.depot_multi_base_multi_lru_multi_sru import (
    EXAMPLE,
    SPEC,
    BaseRawInput,
    BaseStock,
    DemandRateRawInput,
    DepotMultiBaseMultiLRUMultiSRUInput,
    DepotMultiBaseMultiLRUMultiSRURawInput,
    ItemRawInput,
    LRUItem,
    SRURawInput,
    SRUStock,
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
    work,
)
from logistics_optim.models.depot_multi_base_multi_lru_multi_sru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_family,
)
from logistics_optim.models.depot_multi_base_single_lru import Base
from logistics_optim.models.depot_multi_base_single_lru_multi_sru import (
    analytic_efficient_curve,
    cost_cap_allowance,
    depot_solutions,
    efficient_curve,
    restricted_curves,
)
from logistics_optim.models.depot_multi_base_single_lru_multi_sru import (
    compute as model_5_compute,
)
from logistics_optim.models.depot_multi_base_single_lru_multi_sru import (
    table_rows as model_5_table_rows,
)
from logistics_optim.models.single_base_single_lru_multi_sru.schema import SRU
from logistics_optim.tabular import TabularInputError

BASES = ("n", "s")


def lru(
    name: str,
    rates: tuple[float, ...],
    srus: list[tuple[str, float, float, float]],
    *,
    unit_price: float,
    max_item_cost: float,
    repair_turnaround_time_sru_in_stock: float = 1.0,
) -> LRUItem:
    """An LRU family by hand; each SRU is (name, demand rate, repair time, price)."""
    return LRUItem(
        item_name=name,
        unit_price=unit_price,
        repair_turnaround_time_sru_in_stock=repair_turnaround_time_sru_in_stock,
        bases=[Base(base_name=base, demand_rate=rate) for base, rate in zip(BASES, rates, strict=True)],
        srus=[SRU(sru_name=s, demand_rate=r, repair_turnaround_time=t, unit_price=c) for s, r, t, c in srus],
        max_item_cost=max_item_cost,
    )


def small(**update) -> DepotMultiBaseMultiLRUMultiSRUInput:
    values = {
        "items": [
            lru("pump", (0.5, 0.3), [("valve", 0.5, 2.0, 0.4), ("seal", 0.3, 1.0, 0.3)], unit_price=1.0, max_item_cost=6.0),
            lru("radar", (0.2, 0.4), [("board", 0.6, 3.0, 0.5)], unit_price=1.7, max_item_cost=7.0, repair_turnaround_time_sru_in_stock=0.5),
        ],
        "transit_time_base_to_depot": 1.0,
        "transit_time_depot_to_base": 0.5,
        "cost_cap": 13.0,
    }
    return DepotMultiBaseMultiLRUMultiSRUInput(**values | update)


def places(item: LRUItem) -> list[str]:
    return ["depot", *(base.base_name for base in item.bases), *(sru.sru_name for sru in item.srus)]


def stocks_at(row: pd.Series, item: LRUItem) -> tuple[int, ...]:
    return tuple(int(row[f"stock_level_{item.item_name}_{place}"]) for place in places(item))


def own_stocks(row: pd.Series, item: LRUItem) -> tuple[int, ...]:
    """A row of Model 5's curve: its stocks, in the order of `places`."""
    return tuple(int(row[f"stock_level_{place}"]) for place in places(item))


# --- the source's expected backorders, (5.1)-(5.3), by this file's own Poisson probabilities ---


def poisson_backorders(mean: float, stock: int) -> float:
    """E[(X - s)+] for a Poisson X, summed term by term."""
    terms = range(stock + 1, stock + int(mean + 30 * math.sqrt(mean) + 60))
    return math.fsum((k - stock) * math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) for k in terms)


def direct_backorders(params: DepotMultiBaseMultiLRUMultiSRUInput, item: LRUItem, stock: tuple[int, ...]) -> float:
    """The family's expected backorders at the bases with this stock at the depot, each base and of each SRU."""
    depot, *rest = stock
    base_stock, sru_stock = rest[: len(item.bases)], rest[len(item.bases) :]
    rate = sum(base.demand_rate for base in item.bases)
    # (5.1): each SRU's pipeline; (5.2): the LRUs in repair at the depot
    srus = sum(poisson_backorders(sru.demand_rate * sru.repair_turnaround_time, s) for sru, s in zip(item.srus, sru_stock, strict=True))
    depot_mean = rate * (params.transit_time_base_to_depot + item.repair_turnaround_time_sru_in_stock) + srus
    ebo_00 = poisson_backorders(depot_mean, depot)
    # (5.3): each base's pipeline
    return sum(
        poisson_backorders(base.demand_rate * (params.transit_time_depot_to_base + ebo_00 / rate), s)
        for base, s in zip(item.bases, base_stock, strict=True)
    )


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
    params = small(items=items, transit_time_base_to_depot=0.0, transit_time_depot_to_base=0.0, cost_cap=16.0)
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


def spent(table: pd.DataFrame, item: LRUItem) -> pd.Series:
    """The cost of the family's stock at each row."""
    prices = {"depot": item.unit_price} | {base.base_name: item.unit_price for base in item.bases}
    prices |= {sru.sru_name: sru.unit_price for sru in item.srus}
    return sum(table[f"stock_level_{item.item_name}_{place}"] * price for place, price in prices.items())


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


# --- the raw input ---


def raw_input(items: list[dict], srus: list[dict], demand_rates: list[tuple] = (), **update) -> DepotMultiBaseMultiLRUMultiSRURawInput:
    values = {
        "items": [ItemRawInput(**{"unit_price": 10.0, "repair_turnaround_time_sru_in_stock": 1.0} | item) for item in items],
        "bases": [
            BaseRawInput(base_name="n", number_of_systems=10, operating_hours_per_system=6.0),
            BaseRawInput(base_name="s", number_of_systems=4, operating_hours_per_system=21.0, operating_hours_time_unit="week"),
        ],
        "demand_rates": [DemandRateRawInput(item_name=i, base_name=b, demand_rate=r, demand_rate_time_unit=u) for i, b, r, u in demand_rates],
        "srus": [SRURawInput(**{"unit_price": 2.0, "repair_turnaround_time": 4.0} | sru) for sru in srus],
        "transit_time_base_to_depot": 12.0,
        "transit_time_base_to_depot_unit": "hour",
        "transit_time_depot_to_base": 1.0,
    }
    return DepotMultiBaseMultiLRUMultiSRURawInput(**values | update)


def sru(name: str, item: str, **columns) -> dict:
    """An SRU's row, by its whole LRU's rate unless the columns give a path."""
    given = {"demand_rate", "share_of_lru_removals"} & set(columns)
    return {"sru_name": name, "item_name": item} | ({} if given else {"share_of_lru_removals": 1.0}) | columns


# each LRU by one path: the fleets operate 60 and 12 hours a day
BY_PATH = {
    "direct": ({}, [("x", "n", 7.0, "week"), ("x", "s", 0.5, "day")], (1.0, 0.5)),
    "derived": ({"mtbr_hours": 120.0}, [], (0.5, 0.1)),
    "calendar": ({"mtbr_calendar_time": 4.0, "mtbr_calendar_time_unit": "week"}, [], (10 / 28, 4 / 28)),
    "removal_rate": ({"removals_per_1000_hours": 5.0}, [], (0.3, 0.06)),
}


@pytest.mark.parametrize("path", BY_PATH)
def test_each_path_gives_the_rate_at_every_base_and_its_srus_shares(path):
    columns, demand_rates, rates = BY_PATH[path]
    srus = [
        sru("a", "x", share_of_lru_removals=0.25),
        sru("b", "x", demand_rate=2.0, demand_rate_time_unit="week"),
        sru("c", "other"),
    ]
    raw = raw_input([{"item_name": "x"} | columns, {"item_name": "other", "mtbr_hours": 60.0}], srus, demand_rates)

    params = resolve(raw)

    x, other = params.items
    assert [base.demand_rate for base in x.bases] == pytest.approx(rates)
    assert [base.demand_rate for base in other.bases] == pytest.approx([1.0, 0.2])
    assert [s.demand_rate for s in x.srus] == pytest.approx([0.25 * sum(rates), 2 / 7])
    assert [s.demand_rate for s in other.srus] == pytest.approx([1.2])
    assert (params.transit_time_base_to_depot, params.transit_time_depot_to_base) == (0.5, 1.0)
    assert params.number_of_systems == 14
    # Model 5's default cost cap of the family alone, its LRU's horizon at its price
    pipeline = sum(rates) * (1.0 + 0.5 + 1.0) + 0.25 * sum(rates) * 4.0 + 2 / 7 * 4.0
    assert x.max_item_cost == 10.0 * math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10)
    used = {check.item: check.decision for check in precompute(raw, params) if "demand rate" in check.finding}
    assert used["x, all bases"].startswith(f"It is taken from the {path} path: {sum(rates):g} per day")
    assert used["a of x"].startswith("It is taken from the share path")
    assert used["b of x"].startswith("It is taken from the direct path")


def test_the_first_complete_path_is_used_and_another_one_over_1_percent_away_warned_about():
    # the LRU's rate by two paths at each base, and an SRU's by its own rate and its share
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}],
        [sru("a", "x", demand_rate=0.5, share_of_lru_removals=0.5), sru("b", "x", share_of_lru_removals=1 / 6), sru("c", "other")],
        [("x", "n", 0.1, "day"), ("x", "s", 0.5, "day")],
    )

    params = resolve(raw)

    assert [base.demand_rate for base in params.items[0].bases] == pytest.approx([0.1, 0.5])
    assert params.items[0].srus[0].demand_rate == 0.5
    warnings = [(check.item, check.finding) for check in precompute(raw, params) if check.level == "warning"]
    assert [item for item, _ in warnings] == ["x at n", "x at s", "a of x"]
    assert warnings[2][1] == "The share path gives a demand rate of 0.3 per day, more than 1% away from the direct path's 0.5."
    # no warning where the other path is within 1%
    b = raw.srus[1].model_copy(update={"share_of_lru_removals": 0.5})
    close = raw.model_copy(update={"srus": [raw.srus[0].model_copy(update={"demand_rate": 0.301}), b, raw.srus[2]], "demand_rates": []})
    assert not [check for check in precompute(close, resolve(close)) if check.level == "warning"]


def test_a_familys_srus_whose_rates_miss_its_lrus_are_warned_about_under_its_name():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}],
        [sru("a", "x", demand_rate=0.3), sru("b", "x", demand_rate=0.2), sru("c", "other")],
    )

    # x's rate is 0.6 a day, its SRUs' 0.5
    (warning,) = [check for check in precompute(raw, resolve(raw)) if check.level == "warning"]
    assert warning.item == "x"
    assert warning.finding.startswith("The SRUs' demand rates add up to 0.5 per day, more than 1% away from the bases' added up, 0.6")
    within = raw.model_copy(update={"srus": [raw.srus[0].model_copy(update={"demand_rate": 0.402}), *raw.srus[1:]]})
    assert not [check for check in precompute(within, resolve(within)) if check.level == "warning"]


def test_blank_costs_are_recorded():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0, "max_item_cost": 500.0}, {"item_name": "other", "mtbr_hours": 60.0}],
        [sru("a", "x"), sru("c", "other")],
    )
    params = resolve(raw)

    (check,) = [check for check in precompute(raw, params) if check.finding.startswith("No max_item_cost")]
    assert (check.item, check.level) == ("other", "info")
    assert check.decision.endswith(f"other at {params.items[1].max_item_cost:,.15g}.")
    assert params.cost_cap == 500.0 + params.items[1].max_item_cost


def frames(**sheets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return SPEC.tabular.to_frames(EXAMPLE) | sheets


def example_sheet(name: str) -> pd.DataFrame:
    return SPEC.tabular.to_frames(EXAMPLE)[name]


def problems(given: dict[str, pd.DataFrame]) -> list[tuple]:
    with pytest.raises(TabularInputError) as caught:
        read_frames(SPEC, given)
    return [(p.sheet, p.row, p.column, p.kind, p.message) for p in caught.value.problems]


def test_a_repeated_or_reserved_name_is_refused():
    items, bases, srus = example_sheet("items"), example_sheet("bases"), example_sheet("srus")
    assert problems(frames(items=items.assign(item_name="engine"))) == [
        ("items", None, None, "repeated_item_name", "item_name must differ between items; repeated: engine")
    ]
    assert problems(frames(bases=bases.assign(base_name=["north", "north", "east"]))) == [
        ("bases", None, None, "repeated_base_name", "base_name must differ between bases; repeated: north")
    ]
    assert [p[0:4:3] for p in problems(frames(bases=bases.assign(base_name=["north", "depot", "east"])))] == [
        ("bases", "reserved_base_name")
    ]
    # an SRU's name differs across every LRU's SRUs
    renamed = srus.assign(sru_name=["compressor", "turbine", "fuel_control", "compressor", "receiver"])
    assert problems(frames(srus=renamed)) == [
        ("srus", None, None, "repeated_sru_name", "sru_name must differ between SRUs; repeated: compressor")
    ]
    depot = srus.assign(sru_name=["compressor", "turbine", "fuel_control", "depot", "receiver"])
    assert [p[0:4:3] for p in problems(frames(srus=depot))] == [("srus", "reserved_sru_name")]
    based = srus.assign(sru_name=["compressor", "turbine", "fuel_control", "south", "receiver"])
    assert problems(frames(srus=based)) == [
        ("srus", None, None, "sru_named_as_base", "no SRU may have a base's name; shared: south")
    ]


def test_wrong_demand_rates_rows_are_refused_at_their_row():
    demand_rates = example_sheet("demand_rates")
    extra = pd.DataFrame(
        [
            {"item_name": "radar", "base_name": "south", "demand_rate": 1.0},
            {"item_name": "rader", "base_name": "south", "demand_rate": 1.0},
            {"item_name": "radar", "base_name": "west", "demand_rate": 1.0},
        ]
    )

    assert problems(frames(demand_rates=pd.concat([demand_rates, extra], ignore_index=True))) == [
        ("demand_rates", 3, None, "repeated_demand_rate", "radar at south has more than one row"),
        ("demand_rates", 4, "item_name", "unknown_demand_rates_name", "rader is not on the items sheet"),
        ("demand_rates", 5, "base_name", "unknown_demand_rates_name", "west is not on the bases sheet"),
    ]


def test_an_sru_of_no_lru_and_an_lru_with_no_sru_are_refused_at_their_rows():
    srus = example_sheet("srus")

    assert problems(frames(srus=srus.assign(item_name=["engine", "engine", "engine", "radar", "rader"]))) == [
        ("srus", 4, "item_name", "unknown_sru_item", "receiver: its item_name, rader, is not on the items sheet"),
    ]
    assert problems(frames(srus=srus.assign(item_name="engine"))) == [
        ("items", 1, None, "lru_without_srus", "radar: no row of the srus sheet names it; give each LRU at least one SRU"),
    ]


def test_names_that_give_two_stocks_one_column_are_refused():
    items = [{"item_name": "a", "mtbr_hours": 60.0}, {"item_name": "a_b", "mtbr_hours": 60.0}]
    bases = [BaseRawInput(base_name=name, number_of_systems=1, operating_hours_per_system=1.0) for name in ("c", "b_c")]

    with pytest.raises(ValidationError) as caught:
        raw_input(items, [sru("s", "a"), sru("t", "a_b")], bases=bases)
    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == (("items", 1, "item_name"), "shared_stock_column")
    assert error["msg"].startswith("a_b at c and a at b_c would share the result's column stock_level_a_b_c")
    # an SRU's column with a base's, and with another SRU's
    with pytest.raises(ValidationError, match="a_b at c and a's SRU b_c would share"):
        raw_input(items, [sru("b_c", "a"), sru("t", "a_b")], bases=bases[:1])
    with pytest.raises(ValidationError, match="a_b's SRU t and a's SRU b_t would share"):
        raw_input(items, [sru("b_t", "a"), sru("t", "a_b")], bases=bases[:1])
    # an underscore alone is no clash
    assert raw_input(items, [sru("s", "a"), sru("t", "a_b")], bases=bases[:1]).items[1].item_name == "a_b"


def test_the_final_input_refuses_the_same_names():
    pump, radar = small().items

    def refused(match: str, items: list[LRUItem], **update) -> None:
        with pytest.raises(ValidationError, match=match):
            small(items=items, **update)

    def based(item: LRUItem, *names: str, **update) -> LRUItem:
        return item.model_copy(update={"bases": [Base(base_name=name, demand_rate=1.0) for name in names]} | update)

    def with_srus(item: LRUItem, *names: str) -> LRUItem:
        return item.model_copy(update={"srus": [item.srus[0].model_copy(update={"sru_name": name}) for name in names]})

    refused("item_name must be unique", [pump, pump.model_copy(update={"srus": radar.srus})])
    refused("base_name must be unique", [based(pump, "n", "n"), based(radar, "n", "n")])
    refused("no base may be named 'depot'", [based(pump, "depot"), based(radar, "depot")])
    refused("radar: its bases must be those of pump", [pump, based(radar, "s", "n")])
    refused("sru_name must be unique across the SRUs of every LRU", [pump, with_srus(radar, "valve")])
    refused("no SRU may be named 'depot'", [pump, with_srus(radar, "depot")])
    refused("radar: its SRU s has a base's name", [pump, with_srus(radar, "s")])
    refused("pump_x at c and pump at x_c would share", [based(pump, "c", "x_c"), based(radar, "c", "x_c", item_name="pump_x")])
    refused("radar: its cost cap, the least of cost_cap and its max_item_cost, over the price", [pump, radar.model_copy(update={"unit_price": 1e-308})])
    with pytest.raises(ValidationError, match="srus"):
        LRUItem.model_validate(radar.model_dump() | {"srus": []})


def eligibility(given: dict[str, pd.DataFrame]):
    (result,) = [result for result in check_eligibility(given) if result.model.name == SPEC.name]
    return result


def blank(sheet: str, *columns: str) -> pd.DataFrame:
    frame = example_sheet(sheet).astype(object)
    frame[list(columns)] = None
    return frame


ELIGIBILITY = {
    "the example": (lambda: frames(), True),
    "a demand_rates row missing for one base": (lambda: frames(demand_rates=example_sheet("demand_rates").iloc[:2]), False),
    "demand_rates missing a base of an LRU with another path": (
        lambda: frames(demand_rates=pd.concat([example_sheet("demand_rates"), example_sheet("demand_rates").iloc[:1].assign(item_name="engine")])),
        True,
    ),
    "demand_rates for an LRU with another path only": (
        lambda: frames(demand_rates=example_sheet("demand_rates").assign(item_name="engine")),
        False,
    ),
    "no demand_rates": (lambda: frames(demand_rates=example_sheet("demand_rates").iloc[:0]), False),
    "no demand_rates, every LRU with another path": (
        lambda: frames(demand_rates=example_sheet("demand_rates").iloc[:0], items=example_sheet("items").assign(mtbr_hours=100.0)),
        True,
    ),
    "no fleet at the bases": (lambda: frames(bases=blank("bases", "number_of_systems")), False),
    "no operating hours, the radar by its demand_rates rows only": (lambda: frames(bases=blank("bases", "operating_hours_per_system")), False),
    "no operating hours, a calendar path": (
        lambda: frames(
            bases=blank("bases", "operating_hours_per_system"), items=example_sheet("items").assign(mtbr_calendar_time=20.0)
        ),
        True,
    ),
    "an SRU without a rate": (lambda: frames(srus=blank("srus", "demand_rate")), False),
    "an SRU of no LRU": (lambda: frames(srus=example_sheet("srus").assign(item_name="nothing")), False),
    "no srus": (lambda: frames(srus=example_sheet("srus").iloc[:0]), False),
    "one item": (lambda: frames(items=example_sheet("items").iloc[1:], srus=example_sheet("srus").iloc[3:]), False),
}


@pytest.mark.parametrize("case", ELIGIBILITY)
def test_the_model_can_run_exactly_when_its_tables_are_read(case):
    given, can_run = ELIGIBILITY[case][0](), ELIGIBILITY[case][1]

    try:
        read_frames(SPEC, given)
        read = True
    except TabularInputError:
        read = False

    assert eligibility(given).can_run == read == can_run


def test_an_lru_without_a_path_is_named_with_the_bases_it_lacks():
    with_rows = eligibility(frames(demand_rates=example_sheet("demand_rates").iloc[1:2]))
    assert with_rows.missing == ()
    (problem,) = with_rows.problems
    assert (problem.sheet, problem.row, problem.kind) == ("items", 1, "uncovered_demand_rate")
    assert problem.message.startswith(
        "radar: give its demand_rate on the demand_rates sheet for every base (it has none for north, east), or mtbr_hours + "
    )

    without = eligibility(frames(demand_rates=example_sheet("demand_rates").iloc[:0]))
    assert without.problems == ()
    (missing,) = without.missing
    assert (missing.sheet, missing.target, missing.rows) == ("items", "demand_rate", (1,))


@pytest.mark.parametrize(
    ("item", "srus", "demand_rates", "message"),
    [
        ({"mtbr_calendar_time": 1e-323, "mtbr_calendar_time_unit": "hour"}, [], [], "x at n: mtbr_calendar_time is zero"),
        ({}, [], [("x", "n", 1.0, "day"), ("x", "s", 1e307, "hour")], "x at s: its demand rate per day, from the direct path, comes out as inf"),
        ({"mtbr_hours": 1.0, "repair_turnaround_time_sru_in_stock": 1e308, "repair_turnaround_time_sru_in_stock_unit": "year"}, [], [], "x: repair_turnaround_time_sru_in_stock, in days, is not a finite"),
        ({"mtbr_hours": 1000.0}, [{"share_of_lru_removals": 1e-323}], [], "a of x: its demand rate per day, from the share path, comes out as 0"),
        ({"mtbr_hours": 1.0}, [{"repair_turnaround_time": 1e-323, "repair_turnaround_time_unit": "hour"}], [], "a of x: repair_turnaround_time, in days, comes out as 0"),
        ({"mtbr_hours": 1e-10, "repair_turnaround_time_sru_in_stock": 1e300}, [], [], "x: its demand rates times the transit and repair times"),
        ({"mtbr_hours": 1.0, "unit_price": 1e308}, [], [], "x: max_item_cost is left blank"),
        ({"mtbr_hours": 1.0, "unit_price": 1e306, "max_item_cost": 1.7e308}, [], [], "cost_cap is left blank"),
    ],
)
def test_an_input_that_cannot_be_resolved_names_the_lru_and_the_base_or_sru(item, srus, demand_rates, message):
    other = {"item_name": "other", "mtbr_hours": 60.0}
    if message.startswith("cost_cap"):
        other |= {"max_item_cost": 1.7e308}
    raw = raw_input([{"item_name": "x"} | item, other], [sru("a", "x", **(srus[0] if srus else {})), sru("c", "other")], demand_rates)

    with pytest.raises(ValueError, match=f"^{message}"):
        resolve(raw)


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
        precompute(None, small(transit_time_depot_to_base=1e50), raised_precision=True)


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


# --- existing quantity ---


def held(item: LRUItem, depot: int = 0, bases: dict[str, int] | None = None, srus: dict[str, int] | None = None) -> LRUItem:
    values = {name: getattr(item, name) for name in LRUItem.model_fields}
    return LRUItem(
        **values
        | {
            "depot_existing_quantity": depot,
            "base_stocks": [BaseStock(base_name=name, existing_quantity=stock) for name, stock in (bases or {}).items()],
            "sru_stocks": [SRUStock(sru_name=name, existing_quantity=stock) for name, stock in (srus or {}).items()],
        }
    )


def stocked(**update) -> DepotMultiBaseMultiLRUMultiSRUInput:
    """`small` with one pump at the depot, two at base s and a seal, and no radar."""
    pump, radar = small().items
    return small(items=[held(pump, 1, {"s": 2}, {"seal": 1}), radar], **update)


def least_of(item: LRUItem) -> tuple[int, ...]:
    return tuple(item.existing_quantity[place] for place in places(item))


def with_stock(raw: DepotMultiBaseMultiLRUMultiSRURawInput, base_stocks: list[tuple], depot: dict[str, int], srus: dict[str, int]) -> DepotMultiBaseMultiLRUMultiSRURawInput:
    """The raw input again, validated, with these stocks: rows of `base_stocks`, by LRU at the depot and by SRU."""
    values = raw.model_dump()
    for item in values["items"]:
        item["depot_existing_quantity"] = depot.get(item["item_name"], 0)
    for row in values["srus"]:
        row["existing_quantity"] = srus.get(row["sru_name"], 0)
    values["base_stocks"] = [{"item_name": item, "base_name": base, "existing_quantity": stock} for item, base, stock in base_stocks]
    return DepotMultiBaseMultiLRUMultiSRURawInput.model_validate(values)


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("update", [{}, {"cost_cap": 4e5, "number_of_systems": None}], ids=["example", "a cost cap"])
def test_no_existing_quantity_written_out_is_none_given(update, raised_precision):
    raw = EXAMPLE.model_copy(update=update)
    values = raw.model_dump(exclude={"base_stocks"})
    for item in values["items"]:
        del item["depot_existing_quantity"]
    for row in values["srus"]:
        del row["existing_quantity"]
    left_out = DepotMultiBaseMultiLRUMultiSRURawInput.model_validate(values)
    zeros = with_stock(raw, [(item.item_name, base.base_name, 0) for item in raw.items for base in raw.bases], {}, {})
    precision = {"raised_precision": raised_precision}

    one, other = resolve(left_out), resolve(zeros)

    assert one == other and left_out.base_stocks == [] and len(zeros.base_stocks) == 6
    # and with zeros in the final input
    explicit = one.model_copy(
        update={
            "items": [
                held(item, 0, dict.fromkeys(["north", "south", "east"], 0), {sru.sru_name: 0 for sru in item.srus})
                for item in one.items
            ]
        }
    )
    table = analytic_total_efficient_curve(one, **precision)
    pd.testing.assert_frame_equal(analytic_total_efficient_curve(explicit, **precision), table, check_exact=True)
    assert table_rows(explicit, **precision) == table_rows(one, **precision)
    assert work(explicit, **precision) == work(one, **precision)
    assert precompute(zeros, explicit, **precision) == precompute(left_out, one, **precision)
    assert postcheck(explicit, table, **precision) == postcheck(one, table, **precision)
    assert not [check for check in precompute(zeros, other) if "already owned" in check.finding]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_every_row_is_at_or_above_the_existing_quantity_and_pays_for_what_is_bought(raised_precision):
    params = stocked(number_of_systems=4)
    pump, radar = params.items

    table = analytic_total_efficient_curve(params, raised_precision=raised_precision)

    assert stocks_at(table.iloc[0], pump) == (1, 0, 2, 0, 1) == least_of(pump)
    assert stocks_at(table.iloc[0], radar) == (0, 0, 0, 0)
    assert table["cumulative_cost"].iloc[0] == 0 and table["item_purchased"].iloc[0] is None
    of_least = pd.DataFrame([{f"stock_level_{i.item_name}_{place}": i.existing_quantity[place] for i in (pump, radar) for place in places(i)}])
    for _, row in table.iterrows():
        ebos = []
        for item in params.items:
            assert all(s >= floor for s, floor in zip(stocks_at(row, item), least_of(item), strict=True))
            ebos.append(direct_backorders(params, item, stocks_at(row, item)))
        bought = sum(spent(row.to_frame().T, item).iloc[0] - spent(of_least, item).iloc[0] for item in params.items)
        assert row["cumulative_cost"] == pytest.approx(bought, abs=1e-12)
        assert row["expected_backorders"] == pytest.approx(sum(ebos), rel=1e-9)
        assert row["availability"] == pytest.approx((1 - ebos[0] / 4) * (1 - ebos[1] / 4), rel=1e-9)
    assert len(table) <= table_rows(params, raised_precision=raised_precision)


def best_at_each_cost(params: DepotMultiBaseMultiLRUMultiSRUInput) -> list[tuple[float, float]]:
    """(cost, backorders) of the combinations of stocks at or above those
    held that no cheaper one matches, up to `cost_cap`: each family's own,
    from (5.1)-(5.3), and then their sums."""
    fronts = []
    for item in params.items:
        prices = [item.unit_price] * (1 + len(item.bases)) + [sru.unit_price for sru in item.srus]
        points = []

        def add(bought: tuple[int, ...], left: float, item=item, prices=prices, points=points) -> None:
            if len(bought) == len(prices):
                stock = tuple(s + more for s, more in zip(least_of(item), bought, strict=True))
                points.append((params.cost_cap - left, direct_backorders(params, item, stock)))
                return
            price = prices[len(bought)]
            for more in range(math.floor(left / price + 1e-9) + 1):
                add((*bought, more), left - more * price)

        add((), params.cost_cap)
        fronts.append(front(points))
    return front([(xa + xb, ya + yb) for (xa, ya), (xb, yb) in itertools.product(*fronts)])


def front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    kept: list[tuple[float, float]] = []
    for x, y in sorted(points):
        if not kept or y < kept[-1][1]:
            kept.append((x, y))
    return kept


def gaps_to_the_best(params: DepotMultiBaseMultiLRUMultiSRUInput) -> list[float]:
    """At each row of the table, how far its backorders are above the
    fewest of any stocks at or above those held that cost no more, as a share."""
    best = best_at_each_cost(params)
    gaps = []
    for _, row in analytic_total_efficient_curve(params).iterrows():
        least = min(y for x, y in best if x <= row["cumulative_cost"] + 1e-9)
        gaps.append(row["expected_backorders"] / least - 1)
    return gaps


def test_no_row_has_fewer_backorders_than_the_best_stocks_at_or_above_those_held():
    gaps = gaps_to_the_best(stocked(cost_cap=5.0))

    # on this input the heuristic finds the best at every row
    assert len(gaps) > 5 and gaps == pytest.approx([0.0] * len(gaps), abs=1e-9)


def test_the_depots_step_can_miss_the_best_where_the_bases_hold_stock():
    """The source's second step takes the bases to hold nothing: here three
    LRUs at the depot and no SRU are not efficient to it, and with the stock
    at base n they are the start of the best for the whole cap."""
    pump = lru("pump", (0.4, 0.6), [("valve", 0.25, 2.0, 0.4), ("seal", 0.75, 2.0, 0.7)], unit_price=1.0, max_item_cost=100.0)
    radar = lru("radar", (0.1, 0.1), [("board", 0.2, 1.0, 0.7)], unit_price=1.0, max_item_cost=100.0)
    params = small(
        items=[held(pump, 0, {"n": 1}, {"seal": 2}), held(radar, 2, {"n": 2, "s": 2}, {"board": 1})],
        transit_time_base_to_depot=1.2,
        cost_cap=5.0,
    )

    gaps = gaps_to_the_best(params)

    assert gaps[:-1] == pytest.approx([0.0] * (len(gaps) - 1), abs=1e-9)
    assert 0.4 < gaps[-1] < 0.6


def test_the_list_from_no_stock_holds_less_somewhere_than_the_existing_quantity():
    pump, radar = small().items
    free = analytic_total_efficient_curve(small())
    params = small(items=[held(pump, 0, {"s": 3}, {"seal": 2}), radar])

    table = analytic_total_efficient_curve(params)

    dearer = free[free["cumulative_cost"] > 3 * 1.0 + 2 * 0.3]
    assert (dearer["stock_level_pump_s"] < 3).any() and (dearer["stock_level_pump_seal"] < 2).any()
    assert (table["stock_level_pump_s"] >= 3).all() and (table["stock_level_pump_seal"] >= 2).all()


def test_both_caps_are_for_what_is_bought():
    params = stocked(cost_cap=4.0)
    pump, radar = params.items
    table = analytic_total_efficient_curve(params)
    # its own existing quantity alone is worth 3.3
    own = [sum(s * p for s, p in zip(stocks_at(row, pump), (1.0, 1.0, 1.0, 0.4, 0.3), strict=True)) for _, row in table.iterrows()]
    assert table["cumulative_cost"].max() <= 4.0 + 1e-9 < max(own)

    short = small(items=[pump.model_copy(update={"max_item_cost": 1.0}), radar])
    table = analytic_total_efficient_curve(short)
    assert spent(table, pump).max() - 3.3 <= 1.0 + 1e-9
    assert spent(table, pump).max() > 3.3 and table["item_purchased"].iloc[-1] == "radar"


def test_existing_quantity_that_meets_a_target_costs_nothing_and_one_short_of_the_fleet_is_blank():
    pump, radar = small().items
    plenty = small(
        items=[held(pump, 5, {"n": 3, "s": 2}, {"valve": 3, "seal": 2}), held(radar, 5, {"n": 2, "s": 3}, {"board": 4})],
        number_of_systems=20,
    )
    table = analytic_total_efficient_curve(plenty)
    baskets = basket_for_availability_targets(table, [0.8, 0.95])
    assert table["availability"].iloc[0] > 0.95
    assert baskets["cumulative_cost"].tolist() == [0.0, 0.0] and baskets["stock_level_pump_depot"].tolist() == [5, 5]

    short = small(items=[held(pump, 0, {}, {"seal": 1}), radar], number_of_systems=2)
    table = analytic_total_efficient_curve(short)
    assert math.isnan(table["availability"].iloc[0]) and table["availability"].iloc[-1] > 0
    (warning,) = [check for check in postcheck(short, table) if check.level == "warning"]
    assert warning.item == "pump, radar" and warning.finding.startswith("availability is blank in")


def test_the_existing_quantity_is_recorded_once_without_names():
    params = stocked()

    (check,) = [check for check in precompute(None, params) if "Spares already owned" in check.finding]

    assert check.level == "info" and "already owned: 4 in all" in check.finding
    assert "cumulative_cost, cost_cap and max_item_cost count what is bought above them" in check.decision
    names = [item.item_name for item in params.items] + [place for item in params.items for place in places(item) if len(place) > 1]
    assert not any(name in check.finding + check.decision for name in names)
    # with stock at the depot the bases' pipelines are never as long as with none
    assert [("were none already owned" in check.finding) for check in precompute(None, params) if "largest mean" in check.finding] == [True]


def test_the_rows_bounded_are_those_of_the_curves_from_the_existing_quantity():
    params = small(items=[held(small().items[0], 2, {"n": 2}), small().items[1]], cost_cap=8.0)
    pump, radar = params.items
    from_held = model_5_table_rows(as_model_5(params, pump), least_stocks=pump.existing_quantity)

    assert from_held != model_5_table_rows(as_model_5(params, pump))
    assert table_rows(params) == from_held + model_5_table_rows(as_model_5(params, radar)) - 1


def test_a_familys_curve_from_deep_existing_quantity_is_not_told_to_lower_the_cap(monkeypatch):
    params, original = stocked(), compute.model_5.analytic_efficient_curve
    table = analytic_total_efficient_curve(params)
    monkeypatch.setattr(
        compute.model_5,
        "analytic_efficient_curve",
        lambda alone, **keywords: original(alone, **keywords).assign(sru_expected_backorders=-1e-46),
    )

    decisions = {check.item: check.decision for check in postcheck(params, table, raised_precision=True) if check.level == "warning"}

    # only the pump's family starts from some
    assert decisions["pump"].endswith("read their values as zero.")
    assert decisions["radar"].endswith("read their values as zero, or lower cost_cap.")


@pytest.mark.parametrize("seals", [0, 1])
def test_what_removes_a_raised_precision_residue_is_not_a_lower_cap_with_existing_quantity(seals):
    pump, radar = small().items
    params = small(items=[held(pump, srus={"seal": seals}), radar])
    table = analytic_total_efficient_curve(params).assign(expected_backorders=-1e-46)

    (warning, *_) = postcheck(params, table, raised_precision=True)

    assert warning.level == "warning" and "read them as zero" in warning.decision
    assert ("lower cost_cap" in warning.decision) == (seals == 0)


def test_the_defaults_and_the_stocks_are_resolved_from_the_sheets():
    none = resolve(EXAMPLE)
    raw = with_stock(EXAMPLE, [("radar", "south", 2), ("engine", "north", 0)], {"engine": 300}, {"receiver": 4})

    params = resolve(raw)

    engine, radar = params.items
    assert engine.existing_quantity == {"depot": 300, "north": 0, "south": 0, "east": 0} | {sru.sru_name: 0 for sru in engine.srus}
    assert radar.existing_quantity["south"] == 2 and radar.existing_quantity["receiver"] == 4 and sum(radar.existing_quantity.values()) == 6
    # what is bought, whatever is held
    assert [item.max_item_cost for item in params.items] == [item.max_item_cost for item in none.items]
    given = SPEC.tabular.to_frames(raw)
    assert SPEC.tabular.from_frames(given) == raw
    without = {name: sheet for name, sheet in given.items() if name != "base_stocks"}
    for sheets in (without, without | {"base_stocks": given["base_stocks"].iloc[:0]}):
        result = eligibility(sheets)
        assert result.can_run and not result.missing


def test_wrong_base_stocks_rows_are_refused_at_their_row():
    stocks = pd.DataFrame({"item_name": ["radar", "radar", "rader", "radar"], "base_name": ["south", "south", "south", "west"], "existing_quantity": 1})

    assert problems(frames(base_stocks=stocks)) == [
        ("base_stocks", 1, None, "repeated_base_stock", "radar at south has more than one row"),
        ("base_stocks", 2, "item_name", "unknown_base_stocks_name", "rader is not on the items sheet"),
        ("base_stocks", 3, "base_name", "unknown_base_stocks_name", "west is not on the bases sheet"),
    ]


def test_the_final_input_refuses_stock_of_what_the_lru_lacks():
    pump, _ = small().items
    with pytest.raises(ValidationError, match="pump: its base_stocks name west, not among its bases"):
        held(pump, 0, {"west": 1})
    with pytest.raises(ValidationError, match="pump: its sru_stocks name board, not among its srus"):
        held(pump, 0, {}, {"board": 1})
    twice = [SRUStock(sru_name="seal", existing_quantity=1)] * 2
    with pytest.raises(ValidationError, match="sru_name must be unique across the sru_stocks of pump"):
        LRUItem(**{name: getattr(pump, name) for name in LRUItem.model_fields} | {"sru_stocks": twice})


def passes_of_step_3(monkeypatch, *, sooner: int = 0) -> list[tuple[int, int]]:
    """From now on, for each SRU solution in turn, how many of its depot stocks Model 5's Step 3 goes through and how
    many there are; where it stops before the last, `sooner` passes sooner."""
    passes, original = [], model_5_compute._base_curves

    def base_curves(params, solutions, least, at_least):
        solutions = list(solutions)
        curves = list(original(params, iter(solutions), least, at_least))
        if len(curves) < len(solutions):
            curves = curves[: max(len(curves) - sooner, 1)]
        passes.append((len(curves), len(solutions)))
        return iter(curves)

    monkeypatch.setattr(model_5_compute, "_base_curves", base_curves)
    return passes


def every_curves_table(params: DepotMultiBaseMultiLRUMultiSRUInput, item: LRUItem) -> pd.DataFrame:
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


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_the_curve_is_that_of_the_same_existing_quantity_and_paid_for(raised_precision):
    # the pump's pipelines are 1.6, 2.5 and 1.5 units and its SRUs' 3.5 and 1.2, the radar's 0.9, 1, 2 and 1.8
    off = small(transit_time_depot_to_base=5.0, cost_cap=30.0)
    pump, radar = off.items
    valve, seal = pump.srus
    pump = pump.model_copy(
        update={
            "srus": [
                valve.model_copy(update={"repair_turnaround_time": 7.0}),
                seal.model_copy(update={"repair_turnaround_time": 4.0}),
            ],
            "max_item_cost": 12.0,
            "base_stocks": [BaseStock(base_name="s", existing_quantity=2)],
            "sru_stocks": [SRUStock(sru_name="valve", existing_quantity=1)],
        }
    )
    radar = radar.model_copy(update={"max_item_cost": 14.0})
    off = off.model_copy(update={"items": [pump, radar], "number_of_systems": 20})
    on = off.model_copy(update={"items": [i.model_copy(update={"start_at_pipeline_mean": True}) for i in off.items]})
    starts = {"pump": (1, 2, 2, 3, 1), "radar": (0, 1, 2, 1)}
    costs = {"pump": 3 * 1.0 + 2 * 0.4 + 0.3, "radar": 3 * 1.7 + 0.5}
    held = [
        item.model_copy(
            update={
                "depot_existing_quantity": starts[item.item_name][0],
                "base_stocks": [
                    BaseStock(base_name=base, existing_quantity=stock)
                    for base, stock in zip(BASES, starts[item.item_name][1:3], strict=True)
                ],
                "sru_stocks": [
                    SRUStock(sru_name=sru.sru_name, existing_quantity=stock)
                    for sru, stock in zip(item.srus, starts[item.item_name][3:], strict=True)
                ],
                "max_item_cost": item.max_item_cost - costs[item.item_name],
            }
        )
        for item in off.items
    ]

    table = analytic_total_efficient_curve(on, raised_precision=raised_precision)

    cost = sum(costs.values())
    expected = analytic_total_efficient_curve(
        off.model_copy(update={"items": held, "cost_cap": 30.0 - cost}), raised_precision=raised_precision
    )
    assert table["cumulative_cost"].tolist() == pytest.approx((expected["cumulative_cost"] + cost).tolist(), rel=1e-12)
    pd.testing.assert_frame_equal(
        table.drop(columns="cumulative_cost"), expected.drop(columns="cumulative_cost"), check_exact=True
    )
    assert {item.item_name: stocks_at(table.iloc[0], item) for item in off.items} == starts and len(table) > 5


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

    # every LRU at the depot and at every base, and every SRU, in the cheapest basket
    assert (baskets.loc[0.80].filter(like="stock_level_") > 0).all()
    assert table["availability"].iloc[0] < 0.80
    assert {row.item_name for row in EXAMPLE.demand_rates} == {"radar"}
    assert any(row.share_of_lru_removals is not None for row in EXAMPLE.srus)
    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_family.png"):
        assert (output_dir / name).exists()
