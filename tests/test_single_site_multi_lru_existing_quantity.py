"""Model 2: the raw input, and the list from an existing quantity or the pipelines' means."""

import itertools
import math

import pandas as pd
import pytest
import single_site_multi_lru_cases as cases
from pydantic import ValidationError
from pydantic_core import PydanticCustomError

from logistics_optim.models.single_site_multi_lru import (
    SPEC,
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
    postcheck,
    precompute,
    resolve,
    table_rows,
)
from logistics_optim.tabular import TabularInputError

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params
way = cases.way


def test_rejects_duplicate_item_names():
    with pytest.raises(ValidationError):
        SingleSiteMultiLRUInput(
            items=[
                LRUItem(item_name="engine", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=10.0, max_stock_level=10),
                LRUItem(item_name="engine", demand_rate=2.0, repair_turnaround_time=1.0, unit_price=20.0, max_stock_level=10),
            ],
            cost_cap=100.0,
        )


def test_rejects_single_item():
    with pytest.raises(ValidationError):
        SingleSiteMultiLRUInput(
            items=[LRUItem(item_name="engine", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=10.0, max_stock_level=10)],
            cost_cap=100.0,
        )


def test_resolve_reuses_model_1_per_item_and_auto_computes_cost_cap():
    raw = SingleSiteMultiLRURawInput(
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
        resolve(SingleSiteMultiLRURawInput(items=[pump, valve]))

    (error,) = caught.value.errors()
    assert error["loc"] == ("items", 1, "demand_rate")
    assert (error["type"], error["msg"], error["ctx"]) == ("greater_than", "Input should be greater than 0", {"gt": 0.0})


@pytest.mark.parametrize("kind", ["odd_value", "greater_than", "missing"])
def test_a_custom_refusal_while_resolving_an_item_names_the_item(monkeypatch, kind):
    from logistics_optim.models.single_site_multi_lru import raw_schema

    def refuse(item):
        raise ValidationError.from_exception_data(
            "SingleSiteSingleLRUInput",
            [{"type": PydanticCustomError(kind, "odd {x}", {"x": 5}), "loc": ("unit_price",), "input": 3}],
        )

    monkeypatch.setattr(raw_schema, "resolve_item", refuse)
    items = [
        ItemRawInput(demand_rate=1.0, repair_turnaround_time=10.0, unit_price=10.0, item_name=name)
        for name in ("pump", "valve")
    ]

    with pytest.raises(ValidationError) as caught:
        resolve(SingleSiteMultiLRURawInput(items=items))

    (error,) = caught.value.errors()
    assert (error["type"], error["loc"], error["msg"]) == (kind, ("items", 0, "unit_price"), "odd 5")
    assert caught.value.title == "SingleSiteMultiLRURawInput"


@pytest.mark.parametrize("field", ["demand_rate", "repair_turnaround_time", "unit_price"])
def test_final_input_rejects_non_finite_numbers(field):
    values = {"item_name": "pump", "demand_rate": 2.0, "repair_turnaround_time": 1.0, "unit_price": 10.0, "max_stock_level": 5}

    with pytest.raises(ValidationError, match="finite"):
        LRUItem(**values | {field: float("inf")})
    with pytest.raises(ValidationError, match="finite"):
        SingleSiteMultiLRUInput(items=[LRUItem(**values), LRUItem(**values | {"item_name": "rotor"})], cost_cap=float("inf"))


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


# --- existing quantity ---


def holding(params: SingleSiteMultiLRUInput, *stocks: int, **update) -> SingleSiteMultiLRUInput:
    items = [item.model_copy(update={"existing_quantity": s}) for item, s in zip(params.items, stocks, strict=True)]
    return SingleSiteMultiLRUInput(**params.model_dump() | {"items": [item.model_dump() for item in items]} | update)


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
    left_out = SingleSiteMultiLRURawInput(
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
    params = SingleSiteMultiLRUInput(items=items, cost_cap=1000.0)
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

    params = resolve(SingleSiteMultiLRURawInput(items=items, cost_cap=cost_cap))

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
    deep = SingleSiteMultiLRUInput(**values | {"items": [item | {"max_stock_level": 120} for item in values["items"]]})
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
