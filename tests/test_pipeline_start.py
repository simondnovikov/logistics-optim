"""The option `start_at_pipeline_mean`, for every model that has it alike: where the
table starts, what it costs, its limits, its records and the restart. What
each model computes from the start on is in its own test file."""

import math
from collections.abc import Callable
from typing import NamedTuple, get_args

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel

from logistics_optim.eligibility import read_frames
from logistics_optim.pipeline_start import (
    FIELD,
    START_DESCRIPTION,
    ItemStart,
    pay_for_start,
    restart_below_start,
    start_checks,
    starting_stocks,
    without_start,
)
from logistics_optim.registry import ModelSpec, get_model, list_models
from logistics_optim.tabular import TabularInputError

# its designs with fewer spares and more channels are what a start would leave out
WITHOUT_THE_OPTION = "finite_fleet_repair_channels"
SPECS = {spec.name: spec for spec in list_models() if spec.name != WITHOUT_THE_OPTION}


class Place(NamedTuple):
    """One stock of an item: its column of the table, the mean of its
    pipeline, its price and the existing quantity."""

    item: str
    column: str
    mean: float
    price: float
    held: int = 0


def of_one_item(p: BaseModel) -> list[Place]:
    return [Place(p.item_name, "", p.demand_rate * p.repair_turnaround_time, p.unit_price)]


def of_items(p: BaseModel) -> list[Place]:
    return [
        Place(i.item_name, f"stock_level_{i.item_name}", i.demand_rate * i.repair_turnaround_time, i.unit_price, i.existing_quantity)
        for i in p.items
    ]


def lru_repair_time(row: BaseModel) -> str:
    """The name of an LRU's repair time, which is another one in a model with SRUs."""
    with_srus = "repair_turnaround_time_sru_in_stock"
    return with_srus if with_srus in type(row).model_fields else "repair_turnaround_time"


def _lru_means(p: BaseModel, item: BaseModel) -> dict[str, float]:
    at_depot = p.transit_time_site_to_depot + getattr(item, lru_repair_time(item))
    means = {"depot": sum(site.demand_rate for site in item.sites) * at_depot}
    return means | {site.site_name: site.demand_rate * p.transit_time_depot_to_site for site in item.sites}


def of_one_lru_at_sites(p: BaseModel) -> list[Place]:
    prices = {"depot": getattr(p, "depot_unit_price", None) or p.unit_price}
    prices |= {site.site_name: getattr(site, "unit_price", prices["depot"]) for site in p.sites}
    places = [Place(p.item_name, f"stock_level_{at}", mean, prices[at]) for at, mean in _lru_means(p, p).items()]
    return places + of_srus(p)


def of_srus(p: BaseModel) -> list[Place]:
    return [
        Place(p.item_name, f"stock_level_{s.sru_name}", s.demand_rate * s.repair_turnaround_time, s.unit_price)
        for s in getattr(p, "srus", [])
    ]


def of_an_lru_and_its_srus(p: BaseModel) -> list[Place]:
    in_repair = sum(sru.demand_rate for sru in p.srus) * p.repair_turnaround_time_sru_in_stock
    return [Place(p.item_name, f"stock_level_{p.item_name}", in_repair, p.unit_price), *of_srus(p)]


def of_lrus_at_sites(p: BaseModel) -> list[Place]:
    places = []
    for item in p.items:
        name, held = item.item_name, item.existing_quantity
        places += [
            Place(name, f"stock_level_{name}_{at}", mean, item.unit_price, held[at])
            for at, mean in _lru_means(p, item).items()
        ]
        places += [
            Place(name, f"stock_level_{name}_{s.sru_name}", s.demand_rate * s.repair_turnaround_time, s.unit_price, held[s.sru_name])
            for s in getattr(item, "srus", [])
        ]
    return places


def of_an_operating_program(p: BaseModel) -> list[Place]:
    """The means after a long time of the same hours every day, the only program these tests use."""
    (period,) = p.operating_program
    places = []
    for i in p.items:
        demand = i.removals_per_operating_hour * i.quantity_per_system * period.operating_hours_per_day
        at_site, away = (1 - i.depot_repair_share) * i.site_repair_turnaround_time, i.depot_repair_share * (i.order_and_shipping_time + i.depot_repair_and_transit_time)
        places.append(Place(i.item_name, f"stock_level_{i.item_name}", demand * (at_site + away), i.unit_price))
    return places


PLACES: dict[str, Callable[[BaseModel], list[Place]]] = {
    "single_site_single_lru": of_one_item,
    "single_site_multi_lru": of_items,
    "depot_multi_site_single_lru": of_one_lru_at_sites,
    "single_site_single_lru_multi_sru": of_an_lru_and_its_srus,
    "depot_multi_site_single_lru_multi_sru": of_one_lru_at_sites,
    "depot_multi_site_single_lru_lateral": of_one_lru_at_sites,
    "single_site_multi_lru_aircraft_availability": of_items,
    "depot_single_site_multi_lru_operating_program": of_an_operating_program,
    "depot_multi_site_multi_lru": of_lrus_at_sites,
    "depot_multi_site_multi_lru_multi_sru": of_lrus_at_sites,
}

EACH_MODEL = pytest.mark.parametrize("name", sorted(SPECS))
AT_BOTH_PRECISIONS = pytest.mark.parametrize("raised", [False, True])


def example(name: str) -> BaseModel:
    params = SPECS[name].resolve(SPECS[name].example)
    if name == "depot_single_site_multi_lru_operating_program":
        program = [params.operating_program[-1].model_copy(update={"from_day": 0})]
        params = params.model_copy(update={"operating_program": program, "evaluation_day": 100})
    return params


def switched(params: BaseModel, *names: str) -> BaseModel:
    """`params` with the option on for these items, or for every one."""
    if FIELD in type(params).model_fields:
        return params.model_copy(update={FIELD: True})
    items = [item.model_copy(update={FIELD: not names or item.item_name in names}) for item in params.items]
    return params.model_copy(update={"items": items})


def with_transit(params: BaseModel, **times: float) -> BaseModel:
    return params.model_copy(update={f"transit_time_{way}": time for way, time in times.items()})


def with_stock_at(item: BaseModel, depot: int, sites: dict[str, int], srus: dict[str, int] | None = None) -> BaseModel:
    update = {"depot_existing_quantity": depot, "site_stocks": [{"site_name": k, "existing_quantity": v} for k, v in sites.items()]}
    if srus is not None:
        update["sru_stocks"] = [{"sru_name": k, "existing_quantity": v} for k, v in srus.items()]
    return type(item)(**item.model_dump() | update)


def with_items(params: BaseModel, *items: BaseModel) -> BaseModel:
    return params.model_copy(update={"items": [*items, *params.items[len(items) :]]})


def cases(name: str) -> dict[str, BaseModel]:
    """Inputs in which every place decides something: means of several
    spares at one place and below 1 at another, everything at one place, a
    time of 0, and existing quantity above the mean and below it."""
    p = example(name)
    inputs = {"example": p}
    if name in ("depot_multi_site_single_lru", "depot_multi_site_multi_lru"):
        # a long way to the sites, whose means then differ by whole spares
        inputs["long transit"] = with_transit(p, depot_to_site=9.0)
    if name.startswith("depot_multi_site"):
        together = {"lateral_transit_time": 0.0} if hasattr(p, "lateral_transit_time") else {}
        inputs["all at the depot"] = with_transit(p.model_copy(update=together), depot_to_site=0.0)
        fast = {lru_repair_time(p.items[0] if hasattr(p, "items") else p): 1e-3}
        nearly_none = p.model_copy(
            update={"items": [item.model_copy(update=fast) for item in p.items]} if hasattr(p, "items") else fast
        )
        inputs["none at the depot"] = with_transit(nearly_none, site_to_depot=0.0, depot_to_site=7.0)
    if name == "single_site_single_lru_multi_sru":
        inputs["none of the LRU"] = p.model_copy(update={"repair_turnaround_time_sru_in_stock": 0.0})
        inputs["all of the LRU"] = p.model_copy(
            update={"repair_turnaround_time_sru_in_stock": 12.0, "srus": [s.model_copy(update={"repair_turnaround_time": 0.5}) for s in p.srus]}
        )
    if name.startswith("single_site_multi_lru"):
        first, second = (item.model_copy(update={"existing_quantity": stock}) for item, stock in zip(p.items, (3, 14)))
        inputs["existing quantity"] = with_items(p, first, second)
    if name == "depot_multi_site_multi_lru":
        inputs["existing quantity"] = with_items(
            with_transit(p, depot_to_site=9.0),
            with_stock_at(p.items[0], 25, {"north": 2, "east": 6}),
            with_stock_at(p.items[1], 1, {"south": 5}),
        )
    if name == "depot_multi_site_multi_lru_multi_sru":
        inputs["existing quantity"] = with_items(
            with_transit(p, depot_to_site=6.0),
            with_stock_at(p.items[0], 14, {"north": 2, "east": 6}, {"compressor": 9, "turbine": 1}),
            with_stock_at(p.items[1], 1, {"south": 5}, {"receiver": 4, "transmitter": 2}),
        )
    return inputs


CASES = [(name, label) for name in sorted(SPECS) for label in cases(name)]


def stocks(name: str, table: pd.DataFrame, params: BaseModel) -> pd.DataFrame:
    """The table's stock at each place; Model 1's is its index."""
    columns = [place.column for place in PLACES[name](params)]
    return table.index.to_frame(name="") if columns == [""] else table[columns]


def started_at(place: Place) -> int:
    return max(place.held, math.floor(place.mean))


def option_checks(name: str, params: BaseModel) -> list:
    return [check for check in SPECS[name].precompute(None, params) if FIELD in check.finding or "pipeline mean" in check.finding]


def assert_same(one: pd.DataFrame, other: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(one, other, check_exact=True)


def test_every_model_has_its_places_here():
    assert set(PLACES) == set(SPECS)


def test_every_model_but_one_has_the_option():
    def has_it(spec: ModelSpec) -> set[bool]:
        """Whether its guide, its template and its final input have the column."""
        final = spec.final_input.model_fields
        rows = get_args(final["items"].annotation)[0].model_fields if "items" in final else final
        items = spec.tabular.template_frames()["items"]
        return {FIELD in set(spec.tabular.column_docs()["column"]), FIELD in items.columns, FIELD in rows}

    assert {spec.name: has_it(spec) for spec in list_models()} == {
        spec.name: {spec.name != WITHOUT_THE_OPTION} for spec in list_models()
    }


def test_the_model_without_the_option_reads_the_column_as_another_models():
    spec = get_model(WITHOUT_THE_OPTION)
    frames = spec.tabular.to_frames(spec.example)
    given = frames | {"items": frames["items"].assign(**{FIELD: True})}

    assert read_frames(spec, given) == read_frames(spec, frames) == spec.example
    with pytest.raises(TabularInputError) as caught:
        spec.tabular.from_frames(given)
    assert [(p.sheet, p.column, p.kind) for p in caught.value.problems] == [("items", FIELD, "unknown_column")]


def test_the_model_without_the_option_never_restarts():
    spec = get_model(WITHOUT_THE_OPTION)
    params = spec.resolve(spec.example)
    table = spec.core_table(params)
    first = float(table["availability"].iloc[0])

    for targets in ([0.0], [first], [0.8, 0.9, 0.95], []):
        assert restart_below_start(params, table, targets) is None


@AT_BOTH_PRECISIONS
@pytest.mark.parametrize(("name", "case"), CASES)
def test_the_table_starts_at_the_mean_of_every_pipeline_and_pays_for_it(name, case, raised):
    spec, off = SPECS[name], cases(name)[case]
    params, places = switched(off), PLACES[name](off)
    expected = [started_at(place) for place in places]
    assert any(expected)

    table = spec.core_table(params, raised_precision=raised)

    held = stocks(name, table, off)
    assert held.iloc[0].tolist() == expected
    assert (held >= expected).all(axis=None)
    bought = held - [place.held for place in places]
    costs = (bought * [place.price for place in places]).sum(axis=1)
    assert table["cumulative_cost"].tolist() == pytest.approx(costs.tolist(), rel=1e-12)
    assert len(table) > 1
    assert len(table) <= spec.table_rows(params, raised_precision=raised) <= spec.table_rows(off, raised_precision=raised)
    assert spec.work(params, raised_precision=raised) <= spec.work(off, raised_precision=raised)


@EACH_MODEL
def test_an_item_with_the_option_off_starts_as_without_it(name):
    off = cases(name).get("existing quantity", example(name))
    if FIELD in type(off).model_fields:
        assert_same(SPECS[name].core_table(off), SPECS[name].core_table(without_start(switched(off))))
        return
    on = off.items[0].item_name

    table = SPECS[name].core_table(switched(off, on))

    places = PLACES[name](off)
    expected = [started_at(place) if place.item == on else place.held for place in places]
    assert stocks(name, table, off).iloc[0].tolist() == expected
    paid = sum((started_at(place) - place.held) * place.price for place in places if place.item == on)
    assert table["cumulative_cost"].iloc[0] == pytest.approx(paid) and paid > 0


@EACH_MODEL
def test_precompute_records_the_start_once_however_many_items(name):
    off = cases(name).get("existing quantity", example(name))
    places = PLACES[name](off)
    spares = sum(started_at(place) - place.held for place in places)
    cost = sum((started_at(place) - place.held) * place.price for place in places)

    (record,) = option_checks(name, switched(off))

    assert record.level == "info" and record.stage == "precompute"
    for part in ("rounded down", f"{spares:,} spares are bought", f"{cost:,.15g} in all", "cumulative_cost counts", "not listed"):
        assert part in record.decision
    assert option_checks(name, off) == []


def test_the_record_does_not_grow_with_the_input():
    def record(items: int) -> str:
        rows = [ItemStart(f"i{k}", True, {"depot": 3.0, "n": 1.0}, {"depot": 1.0, "n": 1.0}) for k in range(items)]
        (check,) = start_checks(starting_stocks(rows, 1e9))
        return check.item + check.finding + check.decision

    assert len(record(1000)) < len(record(2)) + 20


@pytest.mark.parametrize(
    "name", ["single_site_multi_lru", "depot_multi_site_multi_lru", "depot_multi_site_multi_lru_multi_sru"]
)
def test_the_record_of_the_existing_quantity_does_not_say_the_table_starts_there(name):
    off = cases(name)["existing quantity"]

    def decision(params: BaseModel) -> str:
        checks = SPECS[name].precompute(None, params)
        (check,) = [check for check in checks if check.finding.startswith("Spares already owned")]
        return check.decision

    assert "at a cumulative_cost of 0" in decision(off)
    assert "cumulative_cost of 0" not in decision(switched(off)) and "above them" in decision(switched(off))


# the advice to lower a limit, where a value came out wrong, by what the table shows
RESIDUES = {"expected_backorders": -1e-9}


@EACH_MODEL
def test_no_check_advises_to_lower_a_limit_that_the_start_is_bought_within(name):
    spec, off = SPECS[name], example(name)
    advised = False
    for params in (off, switched(off)):
        for raised in (False, True):
            table = spec.core_table(params, raised_precision=raised).assign(**RESIDUES)
            checks = spec.postcheck(params, table, raised_precision=raised)
            assert any(check.level == "warning" for check in checks)
            lower = any("lower cost_cap" in check.decision or "lower max_stock_level" in check.decision for check in checks)
            advised |= lower
            assert not (lower and params is not off)
    assert advised


def capped(params: BaseModel, places: list[Place], less: float) -> BaseModel:
    """`params` with a `cost_cap` this much below what every start costs."""
    cost = sum((started_at(place) - place.held) * place.price for place in places)
    return params.model_copy(update={"cost_cap": cost - less})


@pytest.mark.parametrize("name", sorted(name for name, spec in SPECS.items() if "cost_cap" in spec.final_input.model_fields))
def test_starts_that_leave_nothing_of_the_cost_cap_are_not_made(name):
    spec, p = SPECS[name], example(name)
    places = PLACES[name](p)
    cheapest = min(place.price for place in places)
    for less, fits in ((0.0, False), (cheapest, False), (-cheapest, True)):
        off = capped(p, places, less)
        checks = option_checks(name, switched(off))
        table = spec.core_table(switched(off))
        if fits:
            assert [check.level for check in checks] == ["info"]
            assert stocks(name, table, off).iloc[0].tolist() == [started_at(place) for place in places]
        else:
            (warning,) = checks
            assert warning.level == "warning" and "cost_cap" in warning.finding
            assert_same(table, spec.core_table(off))
            assert spec.work(switched(off)) == spec.work(off) and spec.table_rows(switched(off)) == spec.table_rows(off)
            assert spec.postcheck(switched(off), table) == spec.postcheck(off, table)


def items_with(params: BaseModel, update: dict, first: dict | None = None) -> BaseModel:
    return with_items(params, params.items[0].model_copy(update=first or update), *params.items[1:])


@pytest.mark.parametrize("name", sorted(name for name in SPECS if "max_stock_level" in str(SPECS[name].final_input.model_json_schema())))
def test_an_item_whose_start_is_above_its_highest_stock_level_starts_as_without_the_option(name):
    spec, p = SPECS[name], example(name)
    places = PLACES[name](p)
    first = places[0].item
    start = sum(started_at(place) for place in places if place.item == first)

    def limited(level: int) -> BaseModel:
        return p.model_copy(update={"max_stock_level": level}) if hasattr(p, "max_stock_level") else items_with(p, {"max_stock_level": level})

    (record,) = option_checks(name, switched(limited(start)))
    assert record.level == "info"

    off = limited(start - 1)
    checks = option_checks(name, switched(off))
    table = spec.core_table(switched(off))
    assert checks[0].level == "warning" and "max_stock_level" in checks[0].finding and first in checks[0].finding
    if hasattr(p, "items"):
        others = [item.item_name for item in p.items[1:]]
        assert [check.level for check in checks] == ["warning", "info"]
        assert_same(table, spec.core_table(switched(off, *others)))
        assert stocks(name, table, off).iloc[0].tolist() == [0 if q.item == first else started_at(q) for q in places]
    else:
        assert len(checks) == 1
        assert_same(table, spec.core_table(off))


def test_an_item_whose_start_costs_more_than_its_max_item_cost_starts_as_without_the_option():
    name = "depot_multi_site_multi_lru_multi_sru"
    spec, p = SPECS[name], example(name)
    first = p.items[0].item_name
    cost = sum(started_at(place) * place.price for place in PLACES[name](p) if place.item == first)

    # all of max_item_cost goes to the start: nothing more is bought of the item
    whole = switched(items_with(p, {"max_item_cost": cost}))
    (record,) = option_checks(name, whole)
    table = spec.core_table(whole)
    assert record.level == "info" and first not in set(table["item_purchased"].iloc[1:]) and len(table) > 1
    assert spec.postcheck(whole, table)[0].level == "info"

    off = items_with(p, {"max_item_cost": cost - 1})
    warning, record = option_checks(name, switched(off))
    assert (warning.level, record.level) == ("warning", "info")
    assert "max_item_cost" in warning.finding and first in warning.finding
    assert_same(spec.core_table(switched(off)), spec.core_table(switched(off, *(i.item_name for i in p.items[1:]))))


def test_the_starts_left_out_of_a_limit_do_not_count_in_the_cost_cap():
    items = [
        ItemStart("a", True, {"a": 5.0}, {"a": 10.0}, max_stock_level=4),
        ItemStart("b", True, {"b": 3.5}, {"b": 10.0}, held={"b": 1}, max_stock_level=9),
    ]
    start = starting_stocks(items, cost_cap=30.0)

    assert start.stocks == {"a": {"a": 0}, "b": {"b": 3}}
    assert (start.on, start.cost, start.spares, start.costs) == (("b",), 20.0, 2, {"a": 0.0, "b": 20.0})
    none = starting_stocks(items, cost_cap=20.0)
    assert none.stocks == {"a": {"a": 0}, "b": {"b": 1}} and none.on == () and len(none.beyond) == 2


@AT_BOTH_PRECISIONS
@EACH_MODEL
def test_a_target_met_by_the_first_row_restarts_the_table_without_the_option(name, raised):
    spec = SPECS[name]
    off = cases(name).get("existing quantity", example(name))
    params = switched(off)
    table = spec.core_table(params, raised_precision=raised)
    first = float(table["availability"].iloc[0])

    assert restart_below_start(params, table, [min(1.0, first + 1e-9)]) is None
    assert restart_below_start(params, table, []) is None
    # met exactly
    assert restart_below_start(params, table, [first + 1e-9, first])[0] == off
    again, warning = restart_below_start(params, table, [first + 1e-9, first, 0.01])

    assert warning.level == "warning" and f"{first:.6g}" in warning.finding and "target of 0.01" in warning.finding
    assert again == off
    assert_same(spec.core_table(again, raised_precision=raised), spec.core_table(off, raised_precision=raised))
    assert restart_below_start(off, table, [0.01]) is None
    assert restart_below_start(params, table.drop(columns="availability"), [0.01]) is None
    blank = table.assign(availability=[math.nan, *table["availability"].iloc[1:]])
    assert restart_below_start(params, blank, [0.01]) is None


def with_low_demand(name: str) -> BaseModel:
    """The example with every mean below 1."""
    if name == "depot_single_site_multi_lru_operating_program":
        p = example(name)
        items = [i.model_copy(update={"site_repair_turnaround_time": 0.0, "order_and_shipping_time": 0.0, "depot_repair_and_transit_time": 0.0}) for i in p.items]
        return with_items(p, *items)
    return scaled(example(name), 1e-3)


def scaled(model: BaseModel, factor: float) -> BaseModel:
    """`model` with every demand rate in it times `factor`."""
    update = {}
    for field in type(model).model_fields:
        value = getattr(model, field)
        if field == "demand_rate":
            update[field] = value * factor
        elif isinstance(value, list) and value and isinstance(value[0], BaseModel):
            update[field] = [scaled(row, factor) for row in value]
    return model.model_copy(update=update)


@EACH_MODEL
def test_a_start_that_buys_nothing_restarts_nothing(name):
    spec, off = SPECS[name], with_low_demand(name)
    params = switched(off)
    table = spec.core_table(params)

    assert "0 spares are bought" in option_checks(name, params)[0].decision
    assert_same(table, spec.core_table(off))
    assert table["availability"].iloc[0] > 0
    assert restart_below_start(params, table, [0.0]) is None


@pytest.mark.parametrize(
    "name", ["single_site_multi_lru", "depot_multi_site_multi_lru", "depot_multi_site_multi_lru_multi_sru"]
)
def test_a_target_met_by_the_existing_quantity_restarts_nothing_where_the_start_is_not_made(name):
    off = cases(name)["existing quantity"].model_copy(update={"cost_cap": 1.0})
    params = switched(off)
    table = SPECS[name].core_table(params)

    assert option_checks(name, params)[0].level == "warning" and table["availability"].iloc[0] > 0
    assert restart_below_start(params, table, [0.0]) is None


@EACH_MODEL
def test_the_restarted_input_is_the_raw_input_with_the_column_blank(name):
    spec = SPECS[name]
    frames = spec.tabular.to_frames(spec.example)
    assert not frames["items"][FIELD].any()
    off = spec.resolve(spec.example)
    frames["items"][FIELD] = True
    on = spec.resolve(spec.tabular.from_frames(frames))

    assert on == switched(off) and on != off
    assert without_start(on) == off


@pytest.mark.parametrize("cell", [True, "TRUE", "true", 1, 1.0, "1", np.True_])
@EACH_MODEL
def test_the_column_is_read_from_the_items_sheet(name, cell):
    layout = SPECS[name].tabular
    frames = layout.template_frames() | layout.to_frames(SPECS[name].example)
    rows = len(frames["items"])
    frames["items"][FIELD] = pd.Series([cell, *[None] * (rows - 1)], dtype=object)

    raw = layout.from_frames(frames)

    rows_on = [raw] if FIELD in type(raw).model_fields else raw.items
    assert [getattr(row, FIELD) for row in rows_on] == [True, *[False] * (rows - 1)]


@pytest.mark.parametrize("cell", ["maybe", 2, 0.5])
@EACH_MODEL
def test_a_cell_that_is_no_boolean_is_a_problem_at_its_row_and_column(name, cell):
    layout = SPECS[name].tabular
    frames = layout.to_frames(SPECS[name].example)
    last = len(frames["items"]) - 1
    frames["items"][FIELD] = pd.Series([None] * last + [cell], dtype=object)

    with pytest.raises(TabularInputError) as caught:
        layout.from_frames(frames)

    assert [(p.sheet, p.row, p.column) for p in caught.value.problems] == [("items", last, FIELD)]


@EACH_MODEL
def test_the_guide_describes_the_column_alike_in_every_model(name):
    guide = SPECS[name].tabular.column_docs()
    (row,) = guide[guide["column"] == FIELD].to_dict("records")

    assert row["sheet"] == "items" and row["description"] == START_DESCRIPTION


def test_a_table_is_paid_for_without_changing_the_one_given():
    table = pd.DataFrame({"cumulative_cost": [0.0, 2.0], "expected_backorders": [3.0, 1.0]})

    paid = pay_for_start(table, 5.0)

    assert paid["cumulative_cost"].tolist() == [5.0, 7.0] and table["cumulative_cost"].tolist() == [0.0, 2.0]
    assert pay_for_start(table, 0.0) is table


def test_model_8_refused_at_its_existing_quantity_runs_from_its_start():
    spec = get_model("single_site_multi_lru_aircraft_availability")
    p = spec.resolve(spec.example)
    # one item with more units in its pipeline than the fleet has slots
    crowded = items_with(p, {"demand_rate": 6.0, "max_stock_level": 400, "unit_price": 100.0})
    name = crowded.items[0].item_name

    for refuse in (spec.precompute, spec.core_table):
        with pytest.raises(ValueError, match=f"{name}.*{FIELD}"):
            refuse(*([None] if refuse is spec.precompute else []), crowded)

    params = switched(crowded, name)
    table = spec.core_table(params)
    assert spec.precompute(None, params)
    assert table[f"stock_level_{name}"].iloc[0] == 120 and table["availability"].iloc[0] > 0
    # the input to restart with is the one refused: a caller keeps the table it has
    again, _ = restart_below_start(params, table, [0.0])
    with pytest.raises(ValueError, match=FIELD):
        spec.core_table(again)


@pytest.mark.parametrize(
    ("limit", "update", "caps"),
    [("cost_cap", {}, {"cost_cap": 11_000.0}), ("max_stock_level", {"max_stock_level": 100}, {})],
)
def test_model_8_refused_where_the_start_is_not_made_names_the_limit(limit, update, caps):
    spec = get_model("single_site_multi_lru_aircraft_availability")
    p = spec.resolve(spec.example)
    crowded = items_with(p, {"demand_rate": 6.0, "max_stock_level": 400, "unit_price": 100.0} | update)
    name = crowded.items[0].item_name
    params = switched(crowded.model_copy(update=caps), name)

    for refused in (lambda: spec.precompute(None, params), lambda: spec.core_table(params)):
        with pytest.raises(ValueError, match=f"{name} on .*{FIELD} is on.* a higher {limit} makes room") as caught:
            refused()
        assert "or start from a stock that is bought" not in str(caught.value)


def test_model_8_does_not_advise_a_started_item_to_lower_its_highest_stock_level():
    spec = get_model("single_site_multi_lru_aircraft_availability")
    p = spec.resolve(spec.example)
    # raised precision's recursions leave residue far beyond an item's mean
    far = p.model_copy(
        update={"items": [i.model_copy(update={"max_stock_level": 400, "unit_price": 1.0}) for i in p.items], "cost_cap": 1e9}
    )

    def advised(params: BaseModel) -> bool:
        checks = spec.postcheck(params, spec.core_table(params, raised_precision=True), raised_precision=True)
        assert any("read entries beyond stock level" in check.decision for check in checks)
        return any("lower max_stock_level" in check.decision for check in checks)

    assert advised(far) and not advised(switched(far))
