import itertools
import math

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.eligibility import check_eligibility, read_frames
from logistics_optim.models.depot_multi_base_multi_lru import (
    EXAMPLE,
    SPEC,
    BaseRawInput,
    BaseStock,
    BaseStockRawInput,
    DemandRateRawInput,
    DepotMultiBaseMultiLRUInput,
    DepotMultiBaseMultiLRURawInput,
    ItemRawInput,
    LRUItem,
    analytic_total_efficient_curve,
    as_model_3,
    basket_for_availability_targets,
    compute,
    item_curves,
    most_spares,
    postcheck,
    precompute,
    resolve,
    table_rows,
    total_efficient_curve,
    work,
)
from logistics_optim.models.depot_multi_base_multi_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_item_and_location,
)
from logistics_optim.models.depot_multi_base_single_lru import (
    Base,
    analytic_efficient_curve,
    base_tables,
    depot_table,
)
from logistics_optim.models.depot_multi_base_single_lru import (
    postcheck as model_3_postcheck,
)
from logistics_optim.tabular import TabularInputError

PLACES = ("depot", "n", "s")


def lru(name: str, rates: tuple[float, ...], *, unit_price: float, max_stock_level: int, repair_turnaround_time: float = 3.0) -> LRUItem:
    return LRUItem(
        item_name=name,
        unit_price=unit_price,
        repair_turnaround_time=repair_turnaround_time,
        bases=[Base(base_name=base, demand_rate=rate) for base, rate in zip(("n", "s"), rates, strict=True)],
        max_stock_level=max_stock_level,
    )


def small(**update) -> DepotMultiBaseMultiLRUInput:
    values = {
        "items": [
            lru("pump", (0.5, 0.3), unit_price=1.0, max_stock_level=6),
            lru("radar", (0.2, 0.4), unit_price=1.7, max_stock_level=5, repair_turnaround_time=2.0),
        ],
        "transit_time_base_to_depot": 1.0,
        "transit_time_depot_to_base": 0.5,
        "cost_cap": 1000.0,
    }
    return DepotMultiBaseMultiLRUInput(**values | update)


# --- the source's expected backorders, from its definitions, by this file's own probabilities ---


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1))


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


def backorder_moments(pmf, stock: int) -> tuple[float, float]:
    """E[(X - s)+] and Var[(X - s)+], summed term by term."""
    beyond = [(k - stock, pmf(k)) for k in range(stock + 1, stock + 120)]
    ebo = sum(b * p for b, p in beyond)
    return ebo, sum(b * b * p for b, p in beyond) - ebo**2


def direct_backorders(params: DepotMultiBaseMultiLRUInput, item: LRUItem, stock: tuple[int, ...]) -> float:
    """The LRU's expected backorders at the bases with this stock at the depot and each base."""
    total_rate = sum(base.demand_rate for base in item.bases)
    depot_mean = total_rate * (params.transit_time_base_to_depot + item.repair_turnaround_time)
    ebo_0, vbo_0 = backorder_moments(lambda k: poisson_pmf(depot_mean, k), stock[0])
    total = 0.0
    for base, base_stock in zip(item.bases, stock[1:], strict=True):
        share = base.demand_rate / total_rate
        in_transit = base.demand_rate * params.transit_time_depot_to_base
        mean = in_transit + share * ebo_0
        # the depot's backorders split to the base binomially
        ratio = (in_transit + share * (1 - share) * ebo_0 + share**2 * vbo_0) / mean
        if params.approximation == "metric" or stock[0] == 0:
            total += backorder_moments(lambda k, mean=mean: poisson_pmf(mean, k), base_stock)[0]
        else:
            total += backorder_moments(lambda k, mean=mean, ratio=ratio: negative_binomial_pmf(mean, ratio, k), base_stock)[0]
    return total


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


def stocks_at(row: pd.Series, name: str, places: tuple[str, ...] = PLACES) -> tuple[int, ...]:
    return tuple(int(row[f"stock_level_{name}_{place}"]) for place in places)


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


# --- the raw input ---


def raw_input(items: list[dict], demand_rates: list[tuple] = (), **update) -> DepotMultiBaseMultiLRURawInput:
    values = {
        "items": [ItemRawInput(**{"unit_price": 10.0, "repair_turnaround_time": 5.0} | item) for item in items],
        "bases": [
            BaseRawInput(base_name="n", number_of_systems=10, operating_hours_per_system=6.0),
            BaseRawInput(base_name="s", number_of_systems=4, operating_hours_per_system=21.0, operating_hours_time_unit="week"),
        ],
        "demand_rates": [DemandRateRawInput(item_name=i, base_name=b, demand_rate=r, demand_rate_time_unit=u) for i, b, r, u in demand_rates],
        "transit_time_base_to_depot": 12.0,
        "transit_time_base_to_depot_unit": "hour",
        "transit_time_depot_to_base": 1.0,
    }
    return DepotMultiBaseMultiLRURawInput(**values | update)


# each LRU by one path: the fleets operate 60 and 12 hours a day
BY_PATH = {
    "direct": ({}, [("x", "n", 7.0, "week"), ("x", "s", 0.5, "day")], (1.0, 0.5)),
    "derived": ({"mtbr_hours": 120.0}, [], (0.5, 0.1)),
    "calendar": ({"mtbr_calendar_time": 4.0, "mtbr_calendar_time_unit": "week"}, [], (10 / 28, 4 / 28)),
    "removal_rate": ({"removals_per_1000_hours": 5.0}, [], (0.3, 0.06)),
}


@pytest.mark.parametrize("path", BY_PATH)
def test_each_path_gives_the_rate_at_every_base(path):
    columns, demand_rates, rates = BY_PATH[path]
    raw = raw_input([{"item_name": "x"} | columns, {"item_name": "other", "mtbr_hours": 60.0}], demand_rates)

    params = resolve(raw)

    x, other = params.items
    assert [base.demand_rate for base in x.bases] == pytest.approx(rates)
    assert [base.demand_rate for base in other.bases] == pytest.approx([1.0, 0.2])
    assert (params.transit_time_base_to_depot, params.transit_time_depot_to_base) == (0.5, 1.0)
    assert params.number_of_systems == 14
    # Model 3's default horizon, of the whole fleet's pipeline
    pipeline = sum(rates) * (5.0 + 0.5 + 1.0)
    assert x.max_stock_level == math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10)
    assert params.cost_cap == 10.0 * (x.max_stock_level + other.max_stock_level)
    used = {check.item: check.decision for check in precompute(raw, params) if "demand rate" in check.finding}
    assert used["x, all bases"].startswith(f"It is taken from the {path} path: {sum(rates):g} per day")


def test_the_first_complete_path_is_used_and_a_different_one_warned_about_at_its_base():
    # the same total, 0.6 a day, by both paths, and different rates at each base
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0, "removals_per_1000_hours": 1000 / 120.1}, {"item_name": "other", "mtbr_hours": 60.0}],
        [("x", "n", 0.1, "day"), ("x", "s", 0.5, "day")],
    )

    assert [base.demand_rate for base in resolve(raw).items[0].bases] == pytest.approx([0.1, 0.5])
    checks = [check for check in precompute(raw, resolve(raw)) if "demand rate" in check.finding]
    assert checks[0].finding == "The demand rate can be computed from: direct, derived, removal_rate."
    assert [(check.item, check.level) for check in checks if check.level == "warning"] == [
        ("x at n", "warning"),
        ("x at n", "warning"),
        ("x at s", "warning"),
        ("x at s", "warning"),
    ]
    # derived and removal_rate are within 1% of each other: no warning once direct is gone
    alone = raw.model_copy(update={"demand_rates": []})
    assert not [check for check in precompute(alone, resolve(alone)) if check.level == "warning"]


def test_demand_rates_that_miss_a_base_are_ignored_when_another_path_is_complete():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}], [("x", "n", 99.0, "day")]
    )

    assert [base.demand_rate for base in resolve(raw).items[0].bases] == pytest.approx([0.5, 0.1])
    assert precompute(raw, resolve(raw))[0].finding == "The demand rate can be computed from: derived."


def frames(**sheets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return SPEC.tabular.to_frames(EXAMPLE) | sheets


def example_sheet(name: str) -> pd.DataFrame:
    return SPEC.tabular.to_frames(EXAMPLE)[name]


def problems(given: dict[str, pd.DataFrame]) -> list[tuple]:
    with pytest.raises(TabularInputError) as caught:
        read_frames(SPEC, given)
    return [(p.sheet, p.row, p.column, p.kind, p.message) for p in caught.value.problems]


def test_a_repeated_name_is_refused():
    items, bases = example_sheet("items"), example_sheet("bases")
    items.loc[1, "item_name"] = "hydraulic_pump"
    assert problems(frames(items=items)) == [
        ("items", None, None, "repeated_item_name", "item_name must differ between items; repeated: hydraulic_pump")
    ]
    bases.loc[1, "base_name"] = "north"
    assert problems(frames(bases=bases)) == [
        ("bases", None, None, "repeated_base_name", "base_name must differ between bases; repeated: north")
    ]
    bases.loc[1, "base_name"] = "depot"
    assert [p[0:4:3] for p in problems(frames(bases=bases))] == [("bases", "reserved_base_name")]


def test_wrong_demand_rates_rows_are_refused_at_their_row():
    demand_rates = example_sheet("demand_rates")
    extra = pd.DataFrame(
        [
            {"item_name": "sensor_pod", "base_name": "south", "demand_rate": 1.0},
            {"item_name": "senser_pod", "base_name": "south", "demand_rate": 1.0},
            {"item_name": "sensor_pod", "base_name": "{west}", "demand_rate": 1.0},
        ]
    )

    assert problems(frames(demand_rates=pd.concat([demand_rates, extra], ignore_index=True))) == [
        ("demand_rates", 3, None, "repeated_demand_rate", "sensor_pod at south has more than one row"),
        ("demand_rates", 4, "item_name", "unknown_demand_rates_name", "senser_pod is not on the items sheet"),
        ("demand_rates", 5, "base_name", "unknown_demand_rates_name", "{west} is not on the bases sheet"),
    ]


def test_names_that_give_two_stocks_one_column_are_refused():
    items = [{"item_name": "a", "mtbr_hours": 60.0}, {"item_name": "a_b", "mtbr_hours": 60.0}]
    bases = [BaseRawInput(base_name=name, number_of_systems=1, operating_hours_per_system=1.0) for name in ("c", "b_c")]

    with pytest.raises(ValidationError) as caught:
        raw_input(items, bases=bases)

    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == (("items", 1, "item_name"), "shared_stock_column")
    assert error["msg"].startswith("a_b at c and a at b_c would share the result's column stock_level_a_b_c")
    # the same with the depot's column
    with pytest.raises(ValidationError, match="a_b at depot and a at b_depot"):
        raw_input(items, bases=[bases[0].model_copy(update={"base_name": "b_depot"})])
    # an underscore alone is no clash
    assert raw_input(items, bases=[bases[0]]).items[1].item_name == "a_b"


def test_the_final_input_refuses_the_same_names():
    pump, radar = small().items

    def refused(match: str, items: list[LRUItem]) -> None:
        with pytest.raises(ValidationError, match=match):
            small(items=items)

    def based(item: LRUItem, *names: str, **update) -> LRUItem:
        return item.model_copy(update={"bases": [Base(base_name=name, demand_rate=1.0) for name in names]} | update)

    refused("item_name must be unique", [pump, pump])
    refused("base_name must be unique", [based(pump, "n", "n"), based(radar, "n", "n")])
    refused("no base may be named 'depot'", [based(pump, "depot"), based(radar, "depot")])
    refused("radar: its bases must be those of pump", [pump, based(radar, "s", "n")])
    refused(
        "pump_x at c and pump at x_c would share", [based(pump, "c", "x_c"), based(radar, "c", "x_c", item_name="pump_x")]
    )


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
        lambda: frames(demand_rates=pd.concat([example_sheet("demand_rates"), example_sheet("demand_rates").iloc[:1].assign(item_name="hydraulic_pump")])),
        True,
    ),
    "demand_rates for an LRU with another path only": (
        lambda: frames(demand_rates=example_sheet("demand_rates").assign(item_name="hydraulic_pump")),
        False,
    ),
    "no demand_rates": (lambda: frames(demand_rates=example_sheet("demand_rates").iloc[:0]), False),
    "no demand_rates, every LRU with another path": (
        lambda: frames(demand_rates=example_sheet("demand_rates").iloc[:0], items=example_sheet("items").assign(mtbr_hours=100.0)),
        True,
    ),
    "a demand_rates row without a rate": (
        lambda: frames(demand_rates=example_sheet("demand_rates").assign(demand_rate=[None, 1.0, 1.0])),
        False,
    ),
    "no fleet at the bases": (lambda: frames(bases=blank("bases", "number_of_systems")), False),
    "no operating hours at one base": (
        lambda: frames(bases=example_sheet("bases").assign(operating_hours_per_system=[6.0, None, 6.0])),
        False,
    ),
    "no operating hours, a calendar path": (
        lambda: frames(
            bases=blank("bases", "operating_hours_per_system"), items=example_sheet("items").assign(mtbr_calendar_time=20.0)
        ),
        True,
    ),
    "one item": (lambda: frames(items=example_sheet("items").iloc[2:]), False),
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
    assert (problem.sheet, problem.row, problem.kind) == ("items", 2, "uncovered_demand_rate")
    assert problem.message.startswith(
        "sensor_pod: give its demand_rate on the demand_rates sheet for every base (it has none for north, east), or mtbr_hours + "
    )

    # with no rows at all it is missing data, as an incomplete path is in every model
    without = eligibility(frames(demand_rates=example_sheet("demand_rates").iloc[:0]))
    assert without.problems == ()
    (missing,) = without.missing
    assert (missing.sheet, missing.target, missing.rows) == ("items", "demand_rate", (2,))
    assert missing.alternatives[0] == ("demand_rates.demand_rate",)


@pytest.mark.parametrize(
    ("item", "demand_rates", "message"),
    [
        ({"mtbr_calendar_time": 1e-323, "mtbr_calendar_time_unit": "hour"}, [], "x at n: mtbr_calendar_time is zero"),
        ({}, [("x", "n", 1.0, "day"), ("x", "s", 1e307, "hour")], "x at s: its demand rate per day, from the direct path, comes out as inf"),
        ({"mtbr_hours": 1.0, "repair_turnaround_time": 1e-323, "repair_turnaround_time_unit": "hour"}, [], "x: repair_turnaround_time, in days, comes out as 0"),
        ({"mtbr_hours": 1e-10, "repair_turnaround_time": 1e300}, [], "x: its demand rates at the bases times"),
        ({"mtbr_hours": 1.0, "max_stock_level": 10, "unit_price": 1e308}, [], "x: cost_cap is left blank"),
    ],
)
def test_an_input_that_cannot_be_resolved_names_the_lru_and_the_base(item, demand_rates, message):
    raw = raw_input([{"item_name": "x"} | item, {"item_name": "other", "mtbr_hours": 60.0}], demand_rates)

    with pytest.raises(ValueError, match=f"^{message}"):
        resolve(raw)


# --- the checks ---


def test_a_pipeline_that_cannot_be_computed_is_refused_by_lru_and_place():
    pump, radar = small().items
    huge = small(items=[pump, radar.model_copy(update={"repair_turnaround_time": 1e50})])

    for computed in (lambda: precompute(None, huge, raised_precision=True), lambda: analytic_total_efficient_curve(huge, raised_precision=True)):
        with pytest.raises(ValueError, match="^radar at the depot: the mean number of units in its pipeline"):
            computed()
    slow = small(items=[pump, radar], transit_time_depot_to_base=1e50)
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
    # no transit to the bases and a stock far past the depot's pipeline: the recursions lose its backorders
    params = small(transit_time_depot_to_base=0.0)
    pump, radar = params.items
    params = small(transit_time_depot_to_base=0.0, items=[pump.model_copy(update={"max_stock_level": 60}), radar])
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


# --- existing quantity ---


def held(item: LRUItem, depot: int = 0, **bases: int) -> LRUItem:
    stocks = [BaseStock(base_name=name, existing_quantity=stock) for name, stock in bases.items()]
    values = {name: getattr(item, name) for name in LRUItem.model_fields}
    return LRUItem(**values | {"depot_existing_quantity": depot, "base_stocks": stocks})


def stocked(**update) -> DepotMultiBaseMultiLRUInput:
    """`small` with two pumps at the depot and one at base s, and no radar."""
    pump, radar = small().items
    return small(items=[held(pump, 2, s=1), radar], **update)


def with_stock(raw: DepotMultiBaseMultiLRURawInput, base_stocks: list[tuple] | None = None, **depot: int) -> DepotMultiBaseMultiLRURawInput:
    """The raw input again, validated, with these stocks at the depot by LRU and these rows of `base_stocks`."""
    values = raw.model_dump()
    for item in values["items"]:
        item["depot_existing_quantity"] = depot.get(item["item_name"], 0)
    values["base_stocks"] = [
        {"item_name": item, "base_name": base, "existing_quantity": stock} for item, base, stock in base_stocks or []
    ]
    return DepotMultiBaseMultiLRURawInput.model_validate(values)


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("update", [{}, {"cost_cap": 9e4, "number_of_systems": None}], ids=["example", "a cost cap"])
def test_no_existing_quantity_written_out_is_none_given(update, raised_precision):
    raw = EXAMPLE.model_copy(update=update)
    values = raw.model_dump(exclude={"base_stocks"})
    for item in values["items"]:
        del item["depot_existing_quantity"]
    left_out = DepotMultiBaseMultiLRURawInput.model_validate(values)
    zeros = with_stock(raw, [(item.item_name, base.base_name, 0) for item in raw.items for base in raw.bases])
    precision = {"raised_precision": raised_precision}

    one, other = resolve(left_out), resolve(zeros)

    assert one == other and left_out.base_stocks == [] and len(zeros.base_stocks) == 9
    # and with zeros in the final input
    explicit = one.model_copy(update={"items": [held(item, 0, north=0, south=0, east=0) for item in one.items]})
    table = analytic_total_efficient_curve(one, **precision)
    pd.testing.assert_frame_equal(analytic_total_efficient_curve(explicit, **precision), table, check_exact=True)
    assert table_rows(explicit, **precision) == table_rows(one, **precision)
    assert work(explicit, **precision) == work(one, **precision)
    assert precompute(zeros, explicit, **precision) == precompute(left_out, one, **precision)
    assert postcheck(explicit, table, **precision) == postcheck(one, table, **precision)
    assert not [check for check in precompute(zeros, other) if "already owned" in check.finding]


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_the_rows_are_the_hull_of_every_combination_at_or_above_the_existing_quantity(approximation, raised_precision):
    params = stocked(approximation=approximation)
    least = {"pump": (2, 0, 1), "radar": (0, 0, 0)}
    points = []
    for item in params.items:
        own = least[item.item_name]
        splits = [
            s
            for s in itertools.product(*(range(floor, item.max_stock_level + 1) for floor in own))
            if sum(s) <= item.max_stock_level
        ]
        points.append([(item.unit_price * (sum(s) - sum(own)), direct_backorders(params, item, s)) for s in splits])
    hull = lower_hull([(xa + xb, ya + yb) for (xa, ya), (xb, yb) in itertools.product(*points)])

    table = analytic_total_efficient_curve(params, raised_precision=raised_precision)

    for _, row in table.iterrows():
        x, y = row["cumulative_cost"], row["expected_backorders"]
        (xa, ya), (xb, yb) = next((a, b) for a, b in itertools.pairwise(hull) if a[0] - 1e-9 <= x <= b[0] + 1e-9)
        assert y == pytest.approx(ya + (yb - ya) * (x - xa) / (xb - xa), rel=1e-9)
        for item in params.items:
            assert all(s >= floor for s, floor in zip(stocks_at(row, item.item_name), least[item.item_name], strict=True))
        assert y == pytest.approx(
            sum(direct_backorders(params, item, stocks_at(row, item.item_name)) for item in params.items), rel=1e-9
        )
        assert x == pytest.approx(
            sum(
                item.unit_price * (sum(stocks_at(row, item.item_name)) - sum(least[item.item_name]))
                for item in params.items
            )
        )
    reached = {round(cost, 9) for cost in table["cumulative_cost"]}
    assert len(hull) > 4 and {x for x, _ in hull} <= reached
    assert len(table) <= table_rows(params, raised_precision=raised_precision)


@pytest.mark.parametrize("raised_precision", [False, True])
def test_step_0_is_the_existing_quantity_at_no_cost(raised_precision):
    params = stocked(number_of_systems=4)

    table = analytic_total_efficient_curve(params, raised_precision=raised_precision)

    first = table.iloc[0]
    assert stocks_at(first, "pump") == (2, 0, 1) and stocks_at(first, "radar") == (0, 0, 0)
    assert first["cumulative_cost"] == 0 and first["units_purchased"] == 0 and first["item_purchased"] is None
    ebos = []
    for item, stock in zip(params.items, [(2, 0, 1), (0, 0, 0)], strict=True):
        # Model 3's own tables at the depot stock held
        alone = as_model_3(params, item).model_copy(update={"cost_cap": 10 * item.unit_price})
        depot = depot_table(alone).loc[stock[0]]
        tables = base_tables(alone, stock[0], depot["expected_backorders"], depot["backorder_variance"])
        ebos.append(sum(tables[base]["expected_backorders"].loc[s] for base, s in zip(("n", "s"), stock[1:], strict=True)))
    assert first["expected_backorders"] == pytest.approx(sum(ebos), rel=1e-12)
    assert first["availability"] == pytest.approx((1 - ebos[0] / 4) * (1 - ebos[1] / 4), rel=1e-12)


def test_the_list_from_no_stock_holds_less_somewhere_than_the_existing_quantity():
    pump, radar = small().items
    free = analytic_total_efficient_curve(small())
    # three pumps at base n, which the list from no stock spreads over the depot and both bases
    params = small(items=[held(pump, n=3), radar])

    table = analytic_total_efficient_curve(params)

    dearer = free[free["cumulative_cost"] > 3 * pump.unit_price]
    assert (dearer["stock_level_pump_n"] < 3).any()
    assert (table["stock_level_pump_n"] >= 3).all()


@pytest.mark.parametrize("cost_cap", [1.0, 3.4, 5.1, 6.0])
def test_the_cost_cap_is_for_what_is_bought(cost_cap):
    everything = analytic_total_efficient_curve(stocked())

    params = stocked(cost_cap=cost_cap)
    table = analytic_total_efficient_curve(params)

    within = everything[everything["cumulative_cost"] <= cost_cap + 1e-9]
    assert (table["cumulative_cost"] <= cost_cap + 1e-9).all()
    assert table_rows(params) >= len(table) >= len(within) > 1
    stock = [column for column in table.columns if column.startswith("stock_level_")]
    pd.testing.assert_frame_equal(table[stock].iloc[: len(within)], within[stock])
    # a cap between the three pumps left to the horizon of 6 and the horizon buys no more than those three
    assert table[[column for column in stock if "_pump_" in column]].sum(axis=1).max() <= 6
    assert most_spares(params, params.items[0]) == min(6, 3 + math.floor(cost_cap))


def test_the_curve_of_an_lru_ends_at_its_horizon_whatever_it_starts_with():
    params = stocked()

    last = analytic_total_efficient_curve(params).iloc[-1]

    assert sum(stocks_at(last, "pump")) == 6 and sum(stocks_at(last, "radar")) == 5

    def ended(cost_cap: float) -> list[str]:
        return [check.item for check in precompute(None, stocked(cost_cap=cost_cap)) if "max_stock_level" in check.finding]

    # three pumps of 1 to buy up to its 6, five radars of 1.7
    assert ended(4.0) == ["pump"]
    assert ended(3.9) == []


@pytest.mark.parametrize("cost_cap", [None, 100.0])
def test_lrus_all_at_their_horizon_give_step_0_alone(cost_cap):
    raw = with_stock(
        raw_input([{"item_name": "x", "mtbr_hours": 120.0, "max_stock_level": 4}, {"item_name": "y", "mtbr_hours": 60.0, "max_stock_level": 0, "unit_price": 7.0}], cost_cap=cost_cap),
        [("x", "s", 3)],
        x=1,
    )

    params = resolve(raw)
    table = analytic_total_efficient_curve(params)

    assert params.cost_cap == (cost_cap or 7.0)
    assert len(table) == table_rows(params) == 1
    assert stocks_at(table.iloc[0], "x") == (1, 0, 3) and stocks_at(table.iloc[0], "y") == (0, 0, 0)


def test_existing_quantity_that_meets_a_target_costs_nothing_and_one_short_of_the_fleet_is_blank():
    pump, radar = small().items
    deep = {"max_stock_level": 20}
    params = small(
        items=[held(pump.model_copy(update=deep), 4, n=3, s=2), held(radar.model_copy(update=deep), 3, n=2, s=3)],
        number_of_systems=20,
    )
    table = analytic_total_efficient_curve(params)
    baskets = basket_for_availability_targets(table, [0.8, 0.95])
    assert table["availability"].iloc[0] > 0.95
    assert baskets["cumulative_cost"].tolist() == [0.0, 0.0] and baskets["stock_level_pump_depot"].tolist() == [4, 4]

    # one pump at the depot leaves more of each than the fleet of 2 waiting
    short = small(items=[held(pump, 1), radar], number_of_systems=2)
    table = analytic_total_efficient_curve(short)
    assert math.isnan(table["availability"].iloc[0]) and table["availability"].iloc[-1] > 0
    (warning,) = [check for check in postcheck(short, table) if check.level == "warning"]
    assert warning.item == "pump, radar" and warning.finding.startswith("availability is blank in")


@pytest.mark.parametrize("raised_precision", [False, True])
def test_the_existing_quantity_is_recorded_once_without_names(raised_precision):
    checks = precompute(None, stocked(), raised_precision=raised_precision)

    (check,) = [check for check in checks if "Spares already owned" in check.finding]
    assert check.level == "info" and "already owned: 3 in all" in check.finding
    assert "cumulative_cost and cost_cap count what is bought above them" in check.decision
    assert not any(name in check.finding + check.decision for name in ("pump", "radar", "depot"))
    # with stock at the depot the bases' pipelines are never as long as with none
    largest = [check.finding for check in checks if "were none already owned" in check.finding]
    assert len(largest) == (0 if raised_precision else 1)
    assert not [check for check in precompute(None, small()) if "already owned" in check.finding]


def test_the_defaults_start_from_the_existing_quantity():
    items = [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "y", "mtbr_hours": 60.0, "unit_price": 3.0}]
    none = resolve(raw_input(items))
    default = none.items[0].max_stock_level

    params = resolve(with_stock(raw_input(items), [("x", "n", default), ("y", "s", 2), ("y", "n", 0)], x=5, y=1))

    x, y = params.items
    assert x.existing_quantity == {"depot": 5, "n": default, "s": 0} and y.existing_quantity == {"depot": 1, "n": 0, "s": 2}
    # as many left to buy as with none already owned, at the same cost
    assert (x.max_stock_level, y.max_stock_level) == (2 * default + 5, none.items[1].max_stock_level + 3)
    assert params.cost_cap == none.cost_cap


def test_stock_at_one_base_takes_nothing_off_a_blank_horizon():
    blank = {"cost_cap": None, "items": [item.model_copy(update={"max_stock_level": None}) for item in EXAMPLE.items]}
    raw = EXAMPLE.model_copy(update=blank)
    defaults = {item.item_name: item.max_stock_level for item in resolve(raw).items}
    raw = with_stock(raw, [(name, "north", stock) for name, stock in defaults.items()])

    params = resolve(raw)
    table = analytic_total_efficient_curve(params)

    assert list(defaults.values()) == [86, 51, 59]
    assert [item.max_stock_level for item in params.items] == [172, 102, 118]
    assert params.cost_cap == 1_179_000 == resolve(EXAMPLE.model_copy(update=blank)).cost_cap
    values = raw.model_dump()
    for item in values["items"]:
        item["max_stock_level"] = 2 * defaults[item["item_name"]]
    given = resolve(DepotMultiBaseMultiLRURawInput.model_validate(values | {"cost_cap": 1_179_000}))
    pd.testing.assert_frame_equal(table, analytic_total_efficient_curve(given), check_exact=True)
    assert len(table) > 1
    baskets = basket_for_availability_targets(table, [0.8, 0.9, 0.95])
    assert baskets["cumulative_cost"].tolist() == [137_500, 184_500, 226_500]
    assert not [check for check in precompute(raw, params) if check.level == "warning"]


@pytest.mark.parametrize("depot", [0, 120])
def test_what_removes_a_raised_precision_residue_is_not_a_lower_cap_with_existing_quantity(depot):
    pump, radar = (item.model_copy(update={"max_stock_level": 130}) for item in small().items)
    params = small(items=[held(pump, depot), radar])
    curve = analytic_total_efficient_curve(params).assign(expected_backorders=-1e-46)

    (warning, *_) = postcheck(params, curve, raised_precision=True)

    assert warning.level == "warning" and "read them as zero" in warning.decision
    assert ("lower cost_cap" in warning.decision) == (depot == 0)


def test_a_curve_from_deep_existing_quantity_at_raised_precision_is_not_told_to_lower_the_cap():
    pump, radar = (item.model_copy(update={"max_stock_level": 130}) for item in small().items)
    params = small(items=[held(pump, 120), radar], cost_cap=5.0)

    checks = postcheck(params, analytic_total_efficient_curve(params, raised_precision=True), raised_precision=True)

    warnings = [check for check in checks if check.level == "warning" and check.item == "pump"]
    assert warnings and all("read their values as zero." in check.decision for check in warnings)


def test_a_existing_quantity_above_the_horizon_is_refused_by_name():
    pump, _ = small().items
    with pytest.raises(ValidationError, match="pump: its existing quantity, 7, is above its max_stock_level, 6"):
        held(pump, 4, n=1, s=2)
    held(pump, 4, n=1, s=1)

    stocks = pd.DataFrame({"item_name": ["sensor_pod"] * 2, "base_name": ["north", "east"], "existing_quantity": [6, 3]})
    items = example_sheet("items").assign(max_stock_level=[None, 10, 10], depot_existing_quantity=[900, 10, 2])
    assert problems(frames(items=items, base_stocks=stocks)) == [
        (
            "items",
            2,
            None,
            "stock_above_horizon",
            "sensor_pod: its existing quantity, 11, is above its max_stock_level, 10, the most to consider of it",
        )
    ]


def test_wrong_base_stocks_rows_are_refused_at_their_row():
    stocks = pd.DataFrame(
        [
            {"item_name": "sensor_pod", "base_name": "south", "existing_quantity": 1},
            {"item_name": "sensor_pod", "base_name": "south", "existing_quantity": 1},
            {"item_name": "senser_pod", "base_name": "south", "existing_quantity": 1},
            {"item_name": "sensor_pod", "base_name": "{west}", "existing_quantity": 1},
        ]
    )

    assert problems(frames(base_stocks=stocks)) == [
        ("base_stocks", 1, None, "repeated_base_stock", "sensor_pod at south has more than one row"),
        ("base_stocks", 2, "item_name", "unknown_base_stocks_name", "senser_pod is not on the items sheet"),
        ("base_stocks", 3, "base_name", "unknown_base_stocks_name", "{west} is not on the bases sheet"),
    ]
    with pytest.raises(TabularInputError, match="existing_quantity"):
        read_frames(SPEC, frames(base_stocks=stocks.iloc[:1].assign(existing_quantity=1.5)))


def test_the_final_input_refuses_stock_at_a_base_it_lacks_or_given_twice():
    pump, _ = small().items
    with pytest.raises(ValidationError, match="pump: its base_stocks name west, not among its bases"):
        held(pump, west=1)
    twice = [BaseStock(base_name="n", existing_quantity=1)] * 2
    with pytest.raises(ValidationError, match="base_name must be unique across the base_stocks of pump"):
        LRUItem(**{name: getattr(pump, name) for name in LRUItem.model_fields} | {"base_stocks": twice})


def test_base_stocks_is_a_sheet_the_model_can_do_without():
    filled = with_stock(EXAMPLE, [("sensor_pod", "south", 2), ("avionics_module", "north", 1)], hydraulic_pump=3)

    given = SPEC.tabular.to_frames(filled)

    assert SPEC.tabular.from_frames(given) == filled
    assert filled.base_stocks[0] == BaseStockRawInput(item_name="sensor_pod", base_name="south", existing_quantity=2)
    assert given["base_stocks"].columns.tolist() == ["item_name", "base_name", "existing_quantity"]
    without = {name: sheet for name, sheet in given.items() if name != "base_stocks"}
    for sheets in (without, without | {"base_stocks": given["base_stocks"].iloc[:0]}):
        result = eligibility(sheets)
        assert result.can_run and not result.missing
        assert read_frames(SPEC, sheets).base_stocks == []


def test_plots_name_every_lru_and_place():
    table = analytic_total_efficient_curve(small())

    assert plot_efficient_curve(table).axes
    labels = [line.get_label() for line in plot_stock_levels_by_item_and_location(table).axes[0].get_lines()]
    assert labels == [f"{name}_{place}" for name in ("pump", "radar") for place in PLACES]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_the_curve_is_that_of_the_same_existing_quantity_and_paid_for(raised_precision):
    # the pump's pipelines are 3.2, 2.5 and 1.5 units, the radar's 1.8, 1 and 2, and some of the
    # pump is already owned
    off = small(transit_time_depot_to_base=5.0, cost_cap=30.0)
    pump, radar = (item.model_copy(update={"max_stock_level": 12}) for item in off.items)
    pump = pump.model_copy(update={"base_stocks": [BaseStock(base_name="n", existing_quantity=4)], "depot_existing_quantity": 1})
    off = off.model_copy(update={"items": [pump, radar], "number_of_systems": 20})
    on = off.model_copy(update={"items": [i.model_copy(update={"start_at_pipeline_mean": True}) for i in off.items]})
    starts = {"pump": (3, 4, 1), "radar": (1, 1, 2)}
    cost = (2 + 1) * 1.0 + 4 * 1.7
    held = [
        item.model_copy(
            update={
                "depot_existing_quantity": starts[item.item_name][0],
                "base_stocks": [
                    BaseStock(base_name=base, existing_quantity=stock)
                    for base, stock in zip(("n", "s"), starts[item.item_name][1:], strict=True)
                ],
            }
        )
        for item in off.items
    ]

    table = analytic_total_efficient_curve(on, raised_precision=raised_precision)

    expected = analytic_total_efficient_curve(
        off.model_copy(update={"items": held, "cost_cap": 30.0 - cost}), raised_precision=raised_precision
    )
    pd.testing.assert_frame_equal(
        table, expected.assign(cumulative_cost=expected["cumulative_cost"] + cost), check_exact=True
    )
    assert {name: stocks_at(table.iloc[0], name) for name in starts} == starts and len(table) > 5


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

    # every LRU at the depot and at every base in the cheapest basket, one of them by its demand_rates rows
    assert (baskets.loc[0.80].filter(like="stock_level_") > 0).all()
    assert {row.item_name for row in EXAMPLE.demand_rates} == {"sensor_pod"}
    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_item_and_location.png"):
        assert (output_dir / name).exists()
