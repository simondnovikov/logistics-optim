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
    ArrivalRawInput,
    BaseRawInput,
    DepotMultiBaseMultiLRUInput,
    DepotMultiBaseMultiLRURawInput,
    ItemRawInput,
    LRUItem,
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
from logistics_optim.models.depot_multi_base_multi_lru.plots import (
    plot_efficient_curve,
    plot_stock_levels_by_item_and_location,
)
from logistics_optim.models.depot_multi_base_single_lru import (
    Base,
    analytic_efficient_curve,
)
from logistics_optim.models.depot_multi_base_single_lru import (
    postcheck as model_3_postcheck,
)
from logistics_optim.tabular import TabularInputError

PLACES = ("depot", "n", "s")


def lru(name: str, rates: tuple[float, ...], *, unit_cost: float, max_stock_level: int, mean_repair_time: float = 3.0) -> LRUItem:
    return LRUItem(
        item_name=name,
        unit_cost=unit_cost,
        mean_repair_time=mean_repair_time,
        bases=[Base(base_name=base, arrival_rate=rate) for base, rate in zip(("n", "s"), rates, strict=True)],
        max_stock_level=max_stock_level,
    )


def small(**update) -> DepotMultiBaseMultiLRUInput:
    values = {
        "items": [
            lru("pump", (0.5, 0.3), unit_cost=1.0, max_stock_level=6),
            lru("radar", (0.2, 0.4), unit_cost=1.7, max_stock_level=5, mean_repair_time=2.0),
        ],
        "transport_time_base_to_depot": 1.0,
        "transport_time_depot_to_base": 0.5,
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
    total_rate = sum(base.arrival_rate for base in item.bases)
    depot_mean = total_rate * (params.transport_time_base_to_depot + item.mean_repair_time)
    ebo_0, vbo_0 = backorder_moments(lambda k: poisson_pmf(depot_mean, k), stock[0])
    total = 0.0
    for base, base_stock in zip(item.bases, stock[1:], strict=True):
        share = base.arrival_rate / total_rate
        in_transit = base.arrival_rate * params.transport_time_depot_to_base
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
        points.append([(item.unit_cost * sum(s), direct_backorders(params, item, s)) for s in splits])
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


def raw_input(items: list[dict], arrivals: list[tuple] = (), **update) -> DepotMultiBaseMultiLRURawInput:
    values = {
        "items": [ItemRawInput(**{"unit_cost": 10.0, "mean_repair_time": 5.0} | item) for item in items],
        "bases": [
            BaseRawInput(base_name="n", number_of_systems=10, utilization_per_system=6.0),
            BaseRawInput(base_name="s", number_of_systems=4, utilization_per_system=21.0, utilization_time_unit="week"),
        ],
        "arrivals": [ArrivalRawInput(item_name=i, base_name=b, arrival_rate=r, arrival_rate_time_unit=u) for i, b, r, u in arrivals],
        "transport_time_base_to_depot": 12.0,
        "transport_time_base_to_depot_unit": "hour",
        "transport_time_depot_to_base": 1.0,
    }
    return DepotMultiBaseMultiLRURawInput(**values | update)


# each LRU by one path: the fleets fly 60 and 12 hours a day
BY_PATH = {
    "direct": ({}, [("x", "n", 7.0, "week"), ("x", "s", 0.5, "day")], (1.0, 0.5)),
    "derived": ({"mtbr_hours": 120.0}, [], (0.5, 0.1)),
    "calendar": ({"mtbr_calendar_time": 4.0, "mtbr_calendar_time_unit": "week"}, [], (10 / 28, 4 / 28)),
    "removal_rate": ({"removals_per_1000_hours": 5.0}, [], (0.3, 0.06)),
}


@pytest.mark.parametrize("path", BY_PATH)
def test_each_path_gives_the_rate_at_every_base(path):
    columns, arrivals, rates = BY_PATH[path]
    raw = raw_input([{"item_name": "x"} | columns, {"item_name": "other", "mtbr_hours": 60.0}], arrivals)

    params = resolve(raw)

    x, other = params.items
    assert [base.arrival_rate for base in x.bases] == pytest.approx(rates)
    assert [base.arrival_rate for base in other.bases] == pytest.approx([1.0, 0.2])
    assert (params.transport_time_base_to_depot, params.transport_time_depot_to_base) == (0.5, 1.0)
    assert params.number_of_systems == 14
    # Model 3's default horizon, of the whole fleet's pipeline
    pipeline = sum(rates) * (5.0 + 0.5 + 1.0)
    assert x.max_stock_level == math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10)
    assert params.cost_cap == 10.0 * (x.max_stock_level + other.max_stock_level)
    used = {check.item: check.decision for check in precompute(raw, params) if "arrival rate" in check.finding}
    assert used["x, all bases"].startswith(f"It is taken from the {path} path: {sum(rates):g} per day")


def test_the_first_complete_path_is_used_and_a_different_one_warned_about_at_its_base():
    # the same total, 0.6 a day, by both paths, and different rates at each base
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0, "removals_per_1000_hours": 1000 / 120.1}, {"item_name": "other", "mtbr_hours": 60.0}],
        [("x", "n", 0.1, "day"), ("x", "s", 0.5, "day")],
    )

    assert [base.arrival_rate for base in resolve(raw).items[0].bases] == pytest.approx([0.1, 0.5])
    checks = [check for check in precompute(raw, resolve(raw)) if "arrival rate" in check.finding]
    assert checks[0].finding == "The arrival rate can be computed from: direct, derived, removal_rate."
    assert [(check.item, check.level) for check in checks if check.level == "warning"] == [
        ("x at n", "warning"),
        ("x at n", "warning"),
        ("x at s", "warning"),
        ("x at s", "warning"),
    ]
    # derived and removal_rate are within 1% of each other: no warning once direct is gone
    alone = raw.model_copy(update={"arrivals": []})
    assert not [check for check in precompute(alone, resolve(alone)) if check.level == "warning"]


def test_arrivals_that_miss_a_base_are_ignored_when_another_path_is_complete():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}], [("x", "n", 99.0, "day")]
    )

    assert [base.arrival_rate for base in resolve(raw).items[0].bases] == pytest.approx([0.5, 0.1])
    assert precompute(raw, resolve(raw))[0].finding == "The arrival rate can be computed from: derived."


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


def test_wrong_arrivals_rows_are_refused_at_their_row():
    arrivals = example_sheet("arrivals")
    extra = pd.DataFrame(
        [
            {"item_name": "sensor_pod", "base_name": "south", "arrival_rate": 1.0},
            {"item_name": "senser_pod", "base_name": "south", "arrival_rate": 1.0},
            {"item_name": "sensor_pod", "base_name": "{west}", "arrival_rate": 1.0},
        ]
    )

    assert problems(frames(arrivals=pd.concat([arrivals, extra], ignore_index=True))) == [
        ("arrivals", 3, None, "repeated_arrival", "sensor_pod at south has more than one row"),
        ("arrivals", 4, "item_name", "unknown_arrivals_name", "senser_pod is not on the items sheet"),
        ("arrivals", 5, "base_name", "unknown_arrivals_name", "{west} is not on the bases sheet"),
    ]


def test_names_that_give_two_stocks_one_column_are_refused():
    items = [{"item_name": "a", "mtbr_hours": 60.0}, {"item_name": "a_b", "mtbr_hours": 60.0}]
    bases = [BaseRawInput(base_name=name, number_of_systems=1, utilization_per_system=1.0) for name in ("c", "b_c")]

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
        return item.model_copy(update={"bases": [Base(base_name=name, arrival_rate=1.0) for name in names]} | update)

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
    "an arrivals row missing for one base": (lambda: frames(arrivals=example_sheet("arrivals").iloc[:2]), False),
    "arrivals missing a base of an LRU with another path": (
        lambda: frames(arrivals=pd.concat([example_sheet("arrivals"), example_sheet("arrivals").iloc[:1].assign(item_name="hydraulic_pump")])),
        True,
    ),
    "arrivals for an LRU with another path only": (
        lambda: frames(arrivals=example_sheet("arrivals").assign(item_name="hydraulic_pump")),
        False,
    ),
    "no arrivals": (lambda: frames(arrivals=example_sheet("arrivals").iloc[:0]), False),
    "no arrivals, every LRU with another path": (
        lambda: frames(arrivals=example_sheet("arrivals").iloc[:0], items=example_sheet("items").assign(mtbr_hours=100.0)),
        True,
    ),
    "an arrivals row without a rate": (
        lambda: frames(arrivals=example_sheet("arrivals").assign(arrival_rate=[None, 1.0, 1.0])),
        False,
    ),
    "no fleet at the bases": (lambda: frames(bases=blank("bases", "number_of_systems")), False),
    "no flying hours at one base": (
        lambda: frames(bases=example_sheet("bases").assign(utilization_per_system=[6.0, None, 6.0])),
        False,
    ),
    "no flying hours, a calendar path": (
        lambda: frames(
            bases=blank("bases", "utilization_per_system"), items=example_sheet("items").assign(mtbr_calendar_time=20.0)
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
    with_rows = eligibility(frames(arrivals=example_sheet("arrivals").iloc[1:2]))
    assert with_rows.missing == ()
    (problem,) = with_rows.problems
    assert (problem.sheet, problem.row, problem.kind) == ("items", 2, "uncovered_arrival_rate")
    assert problem.message.startswith(
        "sensor_pod: give its arrival_rate on the arrivals sheet for every base (it has none for north, east), or mtbr_hours + "
    )

    # with no rows at all it is missing data, as an incomplete path is in every model
    without = eligibility(frames(arrivals=example_sheet("arrivals").iloc[:0]))
    assert without.problems == ()
    (missing,) = without.missing
    assert (missing.sheet, missing.target, missing.rows) == ("items", "arrival_rate", (2,))
    assert missing.alternatives[0] == ("arrivals.arrival_rate",)


@pytest.mark.parametrize(
    ("item", "arrivals", "message"),
    [
        ({"mtbr_calendar_time": 1e-323, "mtbr_calendar_time_unit": "hour"}, [], "x at n: mtbr_calendar_time is zero"),
        ({}, [("x", "n", 1.0, "day"), ("x", "s", 1e307, "hour")], "x at s: its arrival rate per day, from the direct path, comes out as inf"),
        ({"mtbr_hours": 1.0, "mean_repair_time": 1e-323, "mean_repair_time_unit": "hour"}, [], "x: mean_repair_time, in days, comes out as 0"),
        ({"mtbr_hours": 1e-10, "mean_repair_time": 1e300}, [], "x: its arrival rates at the bases times"),
        ({"mtbr_hours": 1.0, "max_stock_level": 10, "unit_cost": 1e308}, [], "x: cost_cap is left blank"),
    ],
)
def test_an_input_that_cannot_be_resolved_names_the_lru_and_the_base(item, arrivals, message):
    raw = raw_input([{"item_name": "x"} | item, {"item_name": "other", "mtbr_hours": 60.0}], arrivals)

    with pytest.raises(ValueError, match=f"^{message}"):
        resolve(raw)


# --- the checks ---


def test_a_pipeline_that_cannot_be_computed_is_refused_by_lru_and_place():
    pump, radar = small().items
    huge = small(items=[pump, radar.model_copy(update={"mean_repair_time": 1e50})])

    for computed in (lambda: precompute(None, huge, raised_precision=True), lambda: analytic_total_efficient_curve(huge, raised_precision=True)):
        with pytest.raises(ValueError, match="^radar at the depot: the mean number of units in its pipeline"):
            computed()
    slow = small(items=[pump, radar], transport_time_depot_to_base=1e50)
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
    # no transport to the bases and a stock far past the depot's pipeline: the recursions lose its backorders
    params = small(transport_time_depot_to_base=0.0)
    pump, radar = params.items
    params = small(transport_time_depot_to_base=0.0, items=[pump.model_copy(update={"max_stock_level": 60}), radar])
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

    def recorded(params, *, raised_precision=False):
        asked.append((params.item_name, raised_precision))
        return original(params, raised_precision=raised_precision)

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

    # every LRU at the depot and at every base in the cheapest basket, one of them by its arrivals
    assert (baskets.loc[0.80].filter(like="stock_level_") > 0).all()
    assert {row.item_name for row in EXAMPLE.arrivals} == {"sensor_pod"}
    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels_by_item_and_location.png"):
        assert (output_dir / name).exists()
