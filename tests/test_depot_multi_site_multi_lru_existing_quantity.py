"""Model 10: the curve from an existing quantity or the pipelines' means."""

import itertools
import math

import pandas as pd
import pytest
from depot_multi_site_multi_lru_cases import (
    direct_backorders,
    raw_input,
    small,
    stocks_at,
)
from direct_sums import lower_hull
from pydantic import ValidationError
from sheets import eligibility, example_sheet, frames, problems

from logistics_optim.eligibility import read_frames
from logistics_optim.models.depot_multi_site_multi_lru import (
    EXAMPLE,
    SPEC,
    DepotMultiSiteMultiLRUInput,
    DepotMultiSiteMultiLRURawInput,
    LRUItem,
    SiteStock,
    SiteStockRawInput,
    analytic_total_efficient_curve,
    as_model_3,
    basket_for_availability_targets,
    most_spares,
    postcheck,
    precompute,
    resolve,
    table_rows,
    work,
)
from logistics_optim.models.depot_multi_site_single_lru import depot_table, site_tables
from logistics_optim.tabular import TabularInputError

# --- existing quantity ---


def held(item: LRUItem, depot: int = 0, **sites: int) -> LRUItem:
    stocks = [SiteStock(site_name=name, existing_quantity=stock) for name, stock in sites.items()]
    values = {name: getattr(item, name) for name in LRUItem.model_fields}
    return LRUItem(**values | {"depot_existing_quantity": depot, "site_stocks": stocks})


def stocked(**update) -> DepotMultiSiteMultiLRUInput:
    """`small` with two pumps at the depot and one at site s, and no radar."""
    pump, radar = small().items
    return small(items=[held(pump, 2, s=1), radar], **update)


def with_stock(raw: DepotMultiSiteMultiLRURawInput, site_stocks: list[tuple] | None = None, **depot: int) -> DepotMultiSiteMultiLRURawInput:
    """The raw input again, validated, with these stocks at the depot by LRU and these rows of `site_stocks`."""
    values = raw.model_dump()
    for item in values["items"]:
        item["depot_existing_quantity"] = depot.get(item["item_name"], 0)
    values["site_stocks"] = [
        {"item_name": item, "site_name": site, "existing_quantity": stock} for item, site, stock in site_stocks or []
    ]
    return DepotMultiSiteMultiLRURawInput.model_validate(values)


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("update", [{}, {"cost_cap": 9e4, "number_of_systems": None}], ids=["example", "a cost cap"])
def test_no_existing_quantity_written_out_is_none_given(update, raised_precision):
    raw = EXAMPLE.model_copy(update=update)
    values = raw.model_dump(exclude={"site_stocks"})
    for item in values["items"]:
        del item["depot_existing_quantity"]
    left_out = DepotMultiSiteMultiLRURawInput.model_validate(values)
    zeros = with_stock(raw, [(item.item_name, site.site_name, 0) for item in raw.items for site in raw.sites])
    precision = {"raised_precision": raised_precision}

    one, other = resolve(left_out), resolve(zeros)

    assert one == other and left_out.site_stocks == [] and len(zeros.site_stocks) == 9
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
        tables = site_tables(alone, stock[0], depot["expected_backorders"], depot["backorder_variance"])
        ebos.append(sum(tables[site]["expected_backorders"].loc[s] for site, s in zip(("n", "s"), stock[1:], strict=True)))
    assert first["expected_backorders"] == pytest.approx(sum(ebos), rel=1e-12)
    assert first["availability"] == pytest.approx((1 - ebos[0] / 4) * (1 - ebos[1] / 4), rel=1e-12)


def test_the_list_from_no_stock_holds_less_somewhere_than_the_existing_quantity():
    pump, radar = small().items
    free = analytic_total_efficient_curve(small())
    # three pumps at site n, which the list from no stock spreads over the depot and both sites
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
    # with stock at the depot the sites' pipelines are never as long as with none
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


def test_stock_at_one_site_takes_nothing_off_a_blank_horizon():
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
    given = resolve(DepotMultiSiteMultiLRURawInput.model_validate(values | {"cost_cap": 1_179_000}))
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

    stocks = pd.DataFrame({"item_name": ["sensor_pod"] * 2, "site_name": ["north", "east"], "existing_quantity": [6, 3]})
    items = example_sheet(SPEC, "items").assign(max_stock_level=[None, 10, 10], depot_existing_quantity=[900, 10, 2])
    assert problems(SPEC, frames(SPEC, items=items, site_stocks=stocks)) == [
        (
            "items",
            2,
            None,
            "stock_above_horizon",
            "sensor_pod: its existing quantity, 11, is above its max_stock_level, 10, the most to consider of it",
        )
    ]


def test_wrong_site_stocks_rows_are_refused_at_their_row():
    stocks = pd.DataFrame(
        [
            {"item_name": "sensor_pod", "site_name": "south", "existing_quantity": 1},
            {"item_name": "sensor_pod", "site_name": "south", "existing_quantity": 1},
            {"item_name": "senser_pod", "site_name": "south", "existing_quantity": 1},
            {"item_name": "sensor_pod", "site_name": "{west}", "existing_quantity": 1},
        ]
    )

    assert problems(SPEC, frames(SPEC, site_stocks=stocks)) == [
        ("site_stocks", 1, None, "repeated_site_stock", "sensor_pod at south has more than one row"),
        ("site_stocks", 2, "item_name", "unknown_site_stocks_name", "senser_pod is not on the items sheet"),
        ("site_stocks", 3, "site_name", "unknown_site_stocks_name", "{west} is not on the sites sheet"),
    ]
    with pytest.raises(TabularInputError, match="existing_quantity"):
        read_frames(SPEC, frames(SPEC, site_stocks=stocks.iloc[:1].assign(existing_quantity=1.5)))


def test_the_final_input_refuses_stock_at_a_site_it_lacks_or_given_twice():
    pump, _ = small().items
    with pytest.raises(ValidationError, match="pump: its site_stocks name west, not among its sites"):
        held(pump, west=1)
    twice = [SiteStock(site_name="n", existing_quantity=1)] * 2
    with pytest.raises(ValidationError, match="site_name must be unique across the site_stocks of pump"):
        LRUItem(**{name: getattr(pump, name) for name in LRUItem.model_fields} | {"site_stocks": twice})


def test_site_stocks_is_a_sheet_the_model_can_do_without():
    filled = with_stock(EXAMPLE, [("sensor_pod", "south", 2), ("avionics_module", "north", 1)], hydraulic_pump=3)

    given = SPEC.tabular.to_frames(filled)

    assert SPEC.tabular.from_frames(given) == filled
    assert filled.site_stocks[0] == SiteStockRawInput(item_name="sensor_pod", site_name="south", existing_quantity=2)
    assert given["site_stocks"].columns.tolist() == ["item_name", "site_name", "existing_quantity"]
    without = {name: sheet for name, sheet in given.items() if name != "site_stocks"}
    for sheets in (without, without | {"site_stocks": given["site_stocks"].iloc[:0]}):
        result = eligibility(SPEC, sheets)
        assert result.can_run and not result.missing
        assert read_frames(SPEC, sheets).site_stocks == []


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_the_curve_is_that_of_the_same_existing_quantity_and_paid_for(raised_precision):
    # the pump's pipelines are 3.2, 2.5 and 1.5 units, the radar's 1.8, 1 and 2, and some of the
    # pump is already owned
    off = small(transit_time_depot_to_site=5.0, cost_cap=30.0)
    pump, radar = (item.model_copy(update={"max_stock_level": 12}) for item in off.items)
    pump = pump.model_copy(update={"site_stocks": [SiteStock(site_name="n", existing_quantity=4)], "depot_existing_quantity": 1})
    off = off.model_copy(update={"items": [pump, radar], "number_of_systems": 20})
    on = off.model_copy(update={"items": [i.model_copy(update={"start_at_pipeline_mean": True}) for i in off.items]})
    starts = {"pump": (3, 4, 1), "radar": (1, 1, 2)}
    cost = (2 + 1) * 1.0 + 4 * 1.7
    held = [
        item.model_copy(
            update={
                "depot_existing_quantity": starts[item.item_name][0],
                "site_stocks": [
                    SiteStock(site_name=site, existing_quantity=stock)
                    for site, stock in zip(("n", "s"), starts[item.item_name][1:], strict=True)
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
