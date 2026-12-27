"""Sheets and columns under the names that earlier versions gave them."""

import pandas as pd
import pytest
from raw_examples import RAW_EXAMPLES

from logistics_optim.eligibility import check_eligibility, read_frames
from logistics_optim.registry import get_model, list_models
from logistics_optim.tabular import (
    RETIRED_COLUMNS,
    RETIRED_SHEETS,
    RETIRED_WITH_SRUS,
    TabularInputError,
)

# every column that versions 0.31.0, 0.32.0 and 0.33.0 renamed: (sheet, old, new), a renamed sheet under its new
# name, and a column renamed twice under both old ones with today's
RENAMED = [
    # version 0.31.0
    ("items", "unit_cost", "unit_price"),
    ("items", "utilization_per_system", "operating_hours_per_system"),
    ("items", "utilization_time_unit", "operating_hours_time_unit"),
    ("items", "stock_on_hand", "existing_quantity"),
    ("items", "depot_stock_on_hand", "depot_existing_quantity"),
    ("sites", "unit_cost", "unit_price"),
    ("sites", "utilization_per_system", "operating_hours_per_system"),
    ("sites", "utilization_time_unit", "operating_hours_time_unit"),
    ("srus", "unit_cost", "unit_price"),
    ("srus", "stock_on_hand", "existing_quantity"),
    ("site_stocks", "stock_on_hand", "existing_quantity"),
    ("settings", "depot_unit_cost", "depot_unit_price"),
    ("product_variants", "subtype_name", "product_variant_name"),
    ("product_variants", "utilization_per_system", "operating_hours_per_system"),
    ("product_variants", "utilization_time_unit", "operating_hours_time_unit"),
    ("applications", "subtype_name", "product_variant_name"),
    ("applications", "qpa", "quantity_per_system"),
    ("operating_program", "flying_hours_per_day", "operating_hours_per_day"),
    # version 0.32.0; an LRU's repair time has another name in the models with SRUs
    ("items", "mean_repair_time", "repair_turnaround_time"),
    ("items", "mean_repair_time_unit", "repair_turnaround_time_unit"),
    ("items", "mean_repair_time", "repair_turnaround_time_sru_in_stock"),
    ("items", "mean_repair_time_unit", "repair_turnaround_time_sru_in_stock_unit"),
    ("srus", "mean_repair_time", "repair_turnaround_time"),
    ("srus", "mean_repair_time_unit", "repair_turnaround_time_unit"),
    ("items", "base_repair_time", "site_repair_turnaround_time"),
    ("items", "base_repair_time_unit", "site_repair_turnaround_time_unit"),
    ("items", "depot_repair_time", "depot_repair_and_transit_time"),
    ("items", "depot_repair_time_unit", "depot_repair_and_transit_time_unit"),
    ("items", "order_and_ship_time", "order_and_shipping_time"),
    ("items", "order_and_ship_time_unit", "order_and_shipping_time_unit"),
    ("settings", "transport_time_base_to_depot", "transit_time_site_to_depot"),
    ("settings", "transport_time_base_to_depot_unit", "transit_time_site_to_depot_unit"),
    ("settings", "transport_time_depot_to_base", "transit_time_depot_to_site"),
    ("settings", "transport_time_depot_to_base_unit", "transit_time_depot_to_site_unit"),
    ("settings", "lateral_supply_time", "lateral_transit_time"),
    ("settings", "lateral_supply_time_unit", "lateral_transit_time_unit"),
    ("items", "arrival_rate", "demand_rate"),
    ("items", "arrival_rate_time_unit", "demand_rate_time_unit"),
    ("sites", "arrival_rate", "demand_rate"),
    ("sites", "arrival_rate_time_unit", "demand_rate_time_unit"),
    ("srus", "arrival_rate", "demand_rate"),
    ("srus", "arrival_rate_time_unit", "demand_rate_time_unit"),
    ("demand_rates", "arrival_rate", "demand_rate"),
    ("demand_rates", "arrival_rate_time_unit", "demand_rate_time_unit"),
    ("srus", "share_of_lru_failures", "share_of_lru_removals"),
    ("items", "nrts_share", "depot_repair_share"),
    # version 0.33.0
    ("sites", "base_name", "site_name"),
    ("demand_rates", "base_name", "site_name"),
    ("site_stocks", "base_name", "site_name"),
    ("settings", "transit_time_base_to_depot", "transit_time_site_to_depot"),
    ("settings", "transit_time_base_to_depot_unit", "transit_time_site_to_depot_unit"),
    ("settings", "transit_time_depot_to_base", "transit_time_depot_to_site"),
    ("settings", "transit_time_depot_to_base_unit", "transit_time_depot_to_site_unit"),
    ("items", "base_repair_turnaround_time", "site_repair_turnaround_time"),
    ("items", "base_repair_turnaround_time_unit", "site_repair_turnaround_time_unit"),
    ("items", "base_mean_repair_time", "site_mean_repair_time"),
    ("items", "base_mean_repair_time_unit", "site_mean_repair_time_unit"),
    ("items", "max_base_channels", "max_site_channels"),
    ("items", "base_channel_cost", "site_channel_cost"),
    ("items", "share_to_base_repair", "share_to_site_repair"),
    ("items", "share_base_repair_to_depot", "share_site_repair_to_depot"),
]
RENAMED_SHEETS = [
    ("single_site_multi_lru_aircraft_availability", "subtypes", "product_variants"),
    ("depot_single_site_multi_lru_operating_program", "flying_program", "operating_program"),
    ("depot_multi_site_multi_lru", "arrivals", "demand_rates"),
    ("depot_multi_site_multi_lru_multi_sru", "arrivals", "demand_rates"),
    ("depot_multi_site_single_lru", "bases", "sites"),
    ("depot_multi_site_single_lru_lateral", "bases", "sites"),
    ("depot_multi_site_single_lru_multi_sru", "bases", "sites"),
    ("depot_multi_site_multi_lru", "bases", "sites"),
    ("depot_multi_site_multi_lru_multi_sru", "bases", "sites"),
    ("depot_multi_site_multi_lru", "base_stocks", "site_stocks"),
    ("depot_multi_site_multi_lru_multi_sru", "base_stocks", "site_stocks"),
]
# each with every model that reads the new name on that sheet
RETIRED_ON = [
    (spec.name, sheet, old, new)
    for sheet, old, new in RENAMED
    for spec in list_models()
    if new in spec.tabular.template_frames().get(sheet, ())
]


def filled_frames(name: str) -> dict[str, pd.DataFrame]:
    """The model's example, with a row on the sheets it leaves empty."""
    frames = get_model(name).tabular.to_frames(RAW_EXAMPLES[name])
    if "site_stocks" in frames:
        item, site = frames["items"].loc[0, "item_name"], frames["sites"].loc[0, "site_name"]
        frames["site_stocks"] = pd.DataFrame([{"item_name": item, "site_name": site, "existing_quantity": 1}])
    return frames


def read_both_ways(name: str, frames: dict[str, pd.DataFrame]) -> list:
    """The problems of `from_frames`, which are those of `read_frames` too."""
    spec = get_model(name)
    with pytest.raises(TabularInputError) as alone:
        spec.tabular.from_frames(frames)
    with pytest.raises(TabularInputError) as among_all:
        read_frames(spec, frames)
    assert alone.value.problems == among_all.value.problems
    return alone.value.problems


def test_the_retired_names_are_those_renamed_and_every_one_has_a_model():
    assert {(sheet, old) for _, sheet, old, _ in RETIRED_ON} == {(sheet, old) for sheet, old, _ in RENAMED}
    old_sheet = {new: old for _, old, new in RENAMED_SHEETS}
    assert RETIRED_SHEETS == {old: new for _, old, new in RENAMED_SHEETS}
    recorded = {(sheet, old, new) for sheet, columns in RETIRED_COLUMNS.items() for old, new in columns.items()}
    recorded |= {("items", old, new) for old, new in RETIRED_WITH_SRUS.items()}
    assert recorded == {(name, old, new) for sheet, old, new in RENAMED for name in (sheet, old_sheet.get(sheet, sheet))}


def test_no_retired_name_leads_to_one_that_is_itself_retired():
    assert not set(RETIRED_SHEETS.values()) & set(RETIRED_SHEETS)
    for columns in RETIRED_COLUMNS.values():
        assert not set(columns.values()) & set(columns)
    assert not set(RETIRED_WITH_SRUS.values()) & set(RETIRED_COLUMNS["items"])


@pytest.mark.parametrize(
    ("name", "sheet", "old", "new"),
    [
        *(
            ("depot_multi_site_single_lru", "settings", f"{old}{unit}", f"{new}{unit}")
            for old, new in [
                ("transport_time_base_to_depot", "transit_time_site_to_depot"),
                ("transport_time_depot_to_base", "transit_time_depot_to_site"),
            ]
            for unit in ("", "_unit")
        ),
        *(
            ("depot_single_site_multi_lru_operating_program", "items", f"base_repair_time{unit}", f"site_repair_turnaround_time{unit}")
            for unit in ("", "_unit")
        ),
        ("depot_multi_site_single_lru", "bases", "unit_cost", "unit_price"),
        ("depot_multi_site_multi_lru", "arrivals", "base_name", "site_name"),
    ],
)
def test_a_name_from_before_the_last_one_leads_to_todays(name, sheet, old, new):
    frames = filled_frames(name)
    frames[sheet] = frames.get(sheet, pd.DataFrame(index=[0])).assign(**{old: 1})

    told = [p.message for p in read_both_ways(name, frames) if (p.sheet, p.column) == (sheet, old)]

    assert told == [f"unknown column: {old} is now named {new}"]


def test_every_model_with_a_repair_time_on_its_items_is_told_its_own_name_for_it():
    told = {name: new for name, sheet, old, new in RETIRED_ON if (sheet, old) == ("items", "mean_repair_time")}
    with_srus = {
        "single_site_single_lru_multi_sru",
        "depot_multi_site_single_lru_multi_sru",
        "depot_multi_site_multi_lru_multi_sru",
    }
    assert told == {
        spec.name: "repair_turnaround_time_sru_in_stock" if spec.name in with_srus else "repair_turnaround_time"
        for spec in list_models()
        if spec.name not in READ_NEITHER_REPAIR_TIME
    }


@pytest.mark.parametrize(("name", "sheet", "old", "new"), RETIRED_ON)
@pytest.mark.parametrize("written", ["{}", " {} "], ids=["as_it_was", "in_capitals_and_spaces"])
def test_a_retired_column_is_refused_with_its_new_name(name, sheet, old, new, written):
    frames = filled_frames(name)
    assert get_model(name).tabular.from_frames(frames)
    header = written.format(old if written == "{}" else old.upper())
    frames[sheet] = frames[sheet].rename(columns={new: header})

    problems = read_both_ways(name, frames)

    (retired,) = [p for p in problems if p.kind == "unknown_column"]
    assert (retired.sheet, retired.row, retired.column) == (sheet, None, old)
    assert retired.message == f"unknown column: {old} is now named {new}"
    (result,) = [r for r in check_eligibility(frames) if r.model.name == name]
    assert not result.can_run and retired in result.problems


READ_NEITHER_REPAIR_TIME = ["finite_fleet_repair_channels", "depot_single_site_multi_lru_operating_program"]


@pytest.mark.parametrize("unit", ["", "_unit"])
@pytest.mark.parametrize("name", READ_NEITHER_REPAIR_TIME)
def test_a_model_that_reads_neither_new_repair_time_is_told_both(name, unit):
    frames = filled_frames(name)
    old = f"mean_repair_time{unit}"
    frames["items"][old] = "day" if unit else 10.0

    (problem,) = read_both_ways(name, frames)

    assert (problem.sheet, problem.column, problem.kind) == ("items", old, "unknown_column")
    assert problem.message == (
        f"unknown column: {old} is now named repair_turnaround_time{unit}, "
        f"or repair_turnaround_time_sru_in_stock{unit} for an LRU with SRUs"
    )
    (result,) = [r for r in check_eligibility(frames) if r.model.name == name]
    assert not result.can_run and result.problems == (problem,)


def test_a_column_that_never_was_one_is_given_no_new_name():
    frames = filled_frames("single_site_multi_lru")
    frames["items"]["qpa"] = 1

    (problem,) = read_both_ways("single_site_multi_lru", frames)

    assert str(problem) == "items, column qpa: unknown column"


@pytest.mark.parametrize("both", [False, True], ids=["old_sheet_alone", "new_sheet_too"])
@pytest.mark.parametrize("written", [str, lambda sheet: f" {sheet.title()}"], ids=["as_it_was", "in_capitals_and_spaces"])
@pytest.mark.parametrize(("name", "old", "new"), RENAMED_SHEETS)
def test_a_retired_sheet_is_refused_with_its_retired_columns(name, old, new, written, both):
    frames = filled_frames(name)
    old_names = {new_column: column for sheet, column, new_column in RENAMED if sheet == new}
    renamed = [column for column in frames[new].columns if column in old_names]
    retired = frames[new].rename(columns=old_names).assign(remarks="none")
    if not both:
        del frames[new]
    frames[written(old)] = retired

    problems = read_both_ways(name, frames)

    expected = [(old, None, "retired_sheet", f"unknown sheet: {old} is now named {new}")] + [
        (old, old_names[column], "unknown_column", f"unknown column: {old_names[column]} is now named {column}")
        for column in renamed
    ]
    assert [(p.sheet, p.column, p.kind, p.message) for p in problems if p.sheet == old] == expected
    # with the new sheet there, or without the stocks, which the example can do without, that is all there is to say
    assert (both or new == "site_stocks") == (len(problems) == len(expected))
    for result in check_eligibility(frames):
        named = [p for p in result.problems if p.sheet == old]
        reads_it = new in result.model.tabular.template_frames()
        assert named == ([p for p in problems if p.sheet == old] if reads_it else [])


@pytest.mark.parametrize("name", ["depot_multi_site_multi_lru", "depot_multi_site_multi_lru_multi_sru"])
def test_the_retired_sheet_of_the_sites_stocks_is_refused_though_the_model_can_do_without_it(name):
    frames = filled_frames(name)
    del frames["site_stocks"]
    assert get_model(name).tabular.from_frames(frames)
    frames["base_stocks"] = pd.DataFrame([{"item_name": "pump", "base_name": "north", "existing_quantity": 1}])

    assert [(str(p), p.kind) for p in read_both_ways(name, frames)] == [
        ("base_stocks: unknown sheet: base_stocks is now named site_stocks", "retired_sheet"),
        ("base_stocks, column base_name: unknown column: base_name is now named site_name", "unknown_column"),
    ]
    (result,) = [r for r in check_eligibility(frames) if r.model.name == name]
    assert not result.can_run


@pytest.mark.parametrize("name", ["depot_multi_site_multi_lru", "depot_multi_site_multi_lru_multi_sru"])
def test_the_retired_sheet_of_demand_rates_is_refused_though_no_lru_needs_it(name):
    frames = filled_frames(name)
    frames["items"]["mtbr_hours"] = 100.0
    retired = frames.pop("demand_rates")
    assert get_model(name).tabular.from_frames(frames)
    frames["arrivals"] = retired

    (problem,) = read_both_ways(name, frames)

    assert str(problem) == "arrivals: unknown sheet: arrivals is now named demand_rates"
    assert problem.kind == "retired_sheet"


@pytest.mark.parametrize(("name", "old", "new"), RENAMED_SHEETS)
def test_a_retired_sheet_is_ignored_by_the_models_that_never_read_it(name, old, new):
    frames = filled_frames("single_site_multi_lru")
    frames[old] = filled_frames(name)[new]

    assert read_frames(get_model("single_site_multi_lru"), frames) == RAW_EXAMPLES["single_site_multi_lru"]
