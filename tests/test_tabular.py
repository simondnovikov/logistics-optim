import re
from typing import get_args

import numpy as np
import pandas as pd
import pytest
from pydantic import BaseModel
from raw_examples import RAW_EXAMPLES

from logistics_optim.eligibility import check_eligibility, read_frames
from logistics_optim.models.single_site_single_lru import SingleSiteSingleLRURawInput
from logistics_optim.registry import get_model, list_models
from logistics_optim.tabular import (
    RETIRED_COLUMNS,
    RETIRED_SHEETS,
    RETIRED_WITH_SRUS,
    TabularInputError,
)

MODEL_1 = get_model("single_site_single_lru").tabular
MODEL_2 = get_model("single_site_multi_lru").tabular


def problems(layout, frames) -> list[tuple]:
    with pytest.raises(TabularInputError) as error:
        layout.from_frames(frames)
    return [(p.sheet, p.row, p.column) for p in error.value.problems]


@pytest.mark.parametrize("spec", list_models(), ids=lambda spec: spec.name)
def test_raw_to_frames_and_back_is_the_identity(spec):
    raw = RAW_EXAMPLES[spec.name]
    frames = spec.tabular.to_frames(raw)
    assert spec.tabular.from_frames(frames) == raw
    assert {sheet: list(f.columns) for sheet, f in frames.items()} == {
        sheet: list(f.columns) for sheet, f in spec.tabular.template_frames().items()
    }


# the columns of the existing quantity, by sheet, after which the example's rows are filled
EXISTING_QUANTITY = {
    "single_site_multi_lru": {"items": "existing_quantity"},
    "depot_multi_site_multi_lru": {"items": "depot_existing_quantity"},
    "depot_multi_site_multi_lru_multi_sru": {"items": "depot_existing_quantity", "srus": "existing_quantity"},
}


@pytest.mark.parametrize("name", EXISTING_QUANTITY)
def test_the_existing_quantity_goes_to_frames_and_back(name):
    spec = get_model(name)
    frames = spec.tabular.to_frames(RAW_EXAMPLES[name])
    for sheet, column in EXISTING_QUANTITY[name].items():
        assert (frames[sheet][column] == 0).all()
        frames[sheet][column] = range(1, len(frames[sheet]) + 1)
    if "site_stocks" in frames:
        assert frames["site_stocks"].empty
        pairs = [(item, site) for item in frames["items"]["item_name"] for site in frames["sites"]["site_name"]]
        frames["site_stocks"] = pd.DataFrame(
            [{"item_name": item, "site_name": site, "existing_quantity": k} for k, (item, site) in enumerate(pairs)]
        )

    raw = spec.tabular.from_frames(frames)

    assert spec.tabular.from_frames(spec.tabular.to_frames(raw)) == raw
    for sheet, frame in spec.tabular.to_frames(raw).items():
        assert frame.astype(object).equals(frames[sheet].astype(object)), sheet
    # a blank cell is none
    for sheet, column in EXISTING_QUANTITY[name].items():
        frames[sheet] = frames[sheet].astype({column: object})
        frames[sheet].loc[0, column] = None
        assert getattr(getattr(spec.tabular.from_frames(frames), sheet)[0], column) == 0


def test_sheets_are_one_row_per_list_element_plus_one_row_of_scalars():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    assert list(frames) == ["items", "settings"]
    assert len(frames["items"]) == 3
    assert frames["settings"].to_dict("records") == [{"cost_cap": 500_000.0, "number_of_systems": 40}]
    assert list(MODEL_1.template_frames()) == ["items"]


def test_filled_template_converts_with_spreadsheet_quirks():
    template = MODEL_2.template_frames()
    rows = [
        # whole numbers arrive as floats, blanks as NaN or empty strings
        {"item_name": "pump", "demand_rate": 2.0, "repair_turnaround_time": 10.0, "unit_price": 8500.0},
        {},
        {
            "item_name": "module",
            "operating_hours_per_system": 6.0,
            "mtbr_hours": 240.0,
            "number_of_systems": np.float64(40.0),
            "repair_turnaround_time": 120.0,
            "repair_turnaround_time_unit": "hour",
            "unit_price": 3000.0,
            "demand_rate_time_unit": "  ",
        },
    ]
    items = pd.DataFrame(rows, columns=template["items"].columns)

    raw = MODEL_2.from_frames({"items": items, "notes": pd.DataFrame({"anything": [1]})})

    assert [item.item_name for item in raw.items] == ["pump", "module"]
    assert raw.items[0].demand_rate_time_unit == "day"
    assert raw.items[1].number_of_systems == 40
    assert raw.items[1].demand_rate_time_unit == "day"
    assert raw.cost_cap is None and raw.number_of_systems is None


def test_field_errors_name_sheet_row_and_column():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    frames["items"].loc[1, "unit_price"] = -5.0
    frames["items"].loc[2, "repair_turnaround_time_unit"] = "fortnight"
    frames["settings"].loc[0, "cost_cap"] = 0.0
    assert problems(MODEL_2, frames) == [
        ("items", 1, "unit_price"),
        ("items", 2, "repair_turnaround_time_unit"),
        ("settings", 0, "cost_cap"),
    ]


def test_input_path_errors_name_the_row_and_keep_its_position_past_blank_rows():
    items = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])["items"]
    blank = pd.DataFrame([{}], columns=items.columns)
    items = pd.concat([items.iloc[:1], blank, items.iloc[1:]], ignore_index=True)
    items.loc[2, "mtbr_hours"] = None

    with pytest.raises(TabularInputError) as error:
        MODEL_2.from_frames({"items": items})

    (problem,) = error.value.problems
    assert (problem.sheet, problem.row, problem.column) == ("items", 2, None)
    assert problem.message == (
        "give demand_rate, or operating_hours_per_system + mtbr_hours + number_of_systems, "
        "or mtbr_calendar_time + number_of_systems, "
        "or operating_hours_per_system + removals_per_1000_hours + number_of_systems"
    )
    assert str(problem).startswith("items, row 3: give demand_rate")


def test_wrong_row_count_is_reported_instead_of_validating():
    frame = MODEL_1.to_frames(RAW_EXAMPLES["single_site_single_lru"])["items"]

    assert problems(MODEL_1, {"items": pd.concat([frame, frame])}) == [("items", None, None)]
    assert problems(MODEL_2, {"items": frame}) == [("items", None, None)]
    assert ("items", None, "unit_price") in problems(MODEL_1, {})


def test_unknown_column_is_reported_together_with_invalid_values():
    frame = MODEL_1.to_frames(RAW_EXAMPLES["single_site_single_lru"])["items"]
    frame = frame.rename(columns={"item_name": "notes"})
    frame.loc[0, "unit_price"] = -1.0

    assert problems(MODEL_1, {"items": frame}) == [("items", None, "notes"), ("items", 0, "unit_price")]


def test_scalar_sheet_problem_keeps_its_position_past_a_blank_row():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    blank = pd.DataFrame([{}], columns=frames["settings"].columns)
    frames["settings"] = pd.concat([blank, frames["settings"]], ignore_index=True)
    frames["settings"].loc[1, "cost_cap"] = 0.0

    assert problems(MODEL_2, frames) == [("settings", 1, "cost_cap")]


def test_sheet_and_column_names_match_ignoring_case_and_spaces():
    raw = RAW_EXAMPLES["single_site_multi_lru"]
    frames = MODEL_2.to_frames(raw)
    renamed = {
        " Items": frames["items"].rename(columns={"unit_price": "Unit_Price ", "item_name": " ITEM_NAME"}),
        "Settings ": frames["settings"],
    }

    assert MODEL_2.from_frames(renamed) == raw
    assert MODEL_2.missing_inputs(renamed) == []


@pytest.mark.parametrize(("cell", "name"), [(4711, "4711"), (4711.0, "4711"), (47.5, "47.5"), (True, "True")])
def test_item_name_typed_as_a_number_is_read_as_text(cell, name):
    frame = MODEL_1.to_frames(RAW_EXAMPLES["single_site_single_lru"])["items"].astype({"item_name": object})
    frame.loc[0, "item_name"] = cell

    assert MODEL_1.from_frames({"items": frame}).item_name == name


@pytest.mark.parametrize("cell", [float("inf"), "Infinity", "inf", "-inf", "nan"])
@pytest.mark.parametrize("column", ["demand_rate", "unit_price", "repair_turnaround_time"])
def test_non_finite_numbers_are_rejected(cell, column):
    frame = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])["items"].astype({column: object})
    frame.loc[2, column] = cell

    assert problems(MODEL_2, {"items": frame}) == [("items", 2, column)]


def test_items_sharing_a_name_are_rejected_on_the_items_sheet():
    frame = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])["items"]
    frame.loc[[0, 2], "item_name"] = None

    with pytest.raises(TabularInputError) as error:
        MODEL_2.from_frames({"items": frame})

    (problem,) = error.value.problems
    assert (problem.sheet, problem.row, problem.column, problem.kind) == ("items", None, None, "repeated_item_name")
    assert problem.message == "item_name must differ between items; repeated: item"


def test_two_columns_with_the_same_name_are_a_problem_not_a_choice():
    frame = MODEL_1.to_frames(RAW_EXAMPLES["single_site_single_lru"])["items"]
    frame["Unit_Price "] = 1.0
    frame["My Notes"] = "x"
    frame["my notes "] = "y"

    with pytest.raises(TabularInputError) as error:
        MODEL_1.from_frames({"items": frame})

    assert [(p.column, p.kind) for p in error.value.problems] == [
        ("unit_price", "duplicate_column"),
        ("my notes", "unknown_column"),
    ]


def test_nothing_is_validated_from_a_column_that_occurs_twice():
    frame = MODEL_1.to_frames(RAW_EXAMPLES["single_site_single_lru"])["items"]
    frame["Unit_Price "] = frame["unit_price"]
    frame["unit_price"] = -5.0

    with pytest.raises(TabularInputError) as error:
        MODEL_1.from_frames({"items": frame})

    assert [(p.column, p.kind) for p in error.value.problems] == [("unit_price", "duplicate_column")]


def test_two_sheets_with_the_same_name_are_a_problem_not_a_choice():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])

    with pytest.raises(TabularInputError) as error:
        MODEL_2.from_frames(frames | {" Items": frames["items"].iloc[:0], "Notes": frames["items"], "notes": frames["items"]})

    assert [(p.sheet, p.column, p.kind) for p in error.value.problems] == [("items", None, "duplicate_sheet")]


@pytest.mark.parametrize("column", ["Unit_Price ", "my notes"])
@pytest.mark.parametrize("odd_copy_first", [True, False])
def test_a_repeated_sheet_is_reported_alone_whatever_its_copies_hold(column, odd_copy_first):
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    odd = frames["items"].assign(**{column: 1.0})
    first, second = (odd, frames["items"]) if odd_copy_first else (frames["items"], odd)

    with pytest.raises(TabularInputError) as error:
        MODEL_2.from_frames({"items": first, "settings": frames["settings"], "Items ": second})

    assert [(p.sheet, p.column, p.kind) for p in error.value.problems] == [("items", None, "duplicate_sheet")]


def test_a_sheet_name_occurring_three_times_is_reported_once():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])

    with pytest.raises(TabularInputError) as error:
        MODEL_2.from_frames(frames | {"ITEMS": frames["items"], "Items ": frames["items"]})

    assert [(p.sheet, p.kind) for p in error.value.problems] == [("items", "duplicate_sheet")]


def test_single_row_sheet_cannot_supply_a_row_sheet_through_a_column():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    frames["settings"]["items"] = "anything"

    assert problems(MODEL_2, frames) == [("settings", None, "items")]


def test_non_finite_number_is_rejected_on_the_single_row_sheet():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    frames["settings"] = frames["settings"].astype({"cost_cap": object})
    frames["settings"].loc[0, "cost_cap"] = "Infinity"

    assert problems(MODEL_2, frames) == [("settings", 0, "cost_cap")]


PATH_VALUES = {
    "demand_rate": 2.0,
    "operating_hours_per_system": 6.0,
    "mtbr_hours": 120.0,
    "number_of_systems": 40,
    "mtbr_calendar_time": 20.0,
    "removals_per_1000_hours": 8.0,
}
DEMAND_RATE_PATHS = SingleSiteSingleLRURawInput.INPUT_PATHS["demand_rate"].values()


@pytest.mark.parametrize(
    "given",
    [tuple(c for i, c in enumerate(PATH_VALUES) if mask >> i & 1) for mask in range(2 ** len(PATH_VALUES))],
    ids=lambda given: "+".join(given) or "nothing",
)
def test_every_alternative_missing_inputs_offers_is_accepted_once_added(given):
    row = {"repair_turnaround_time": 10.0, "unit_price": 8500.0} | {c: PATH_VALUES[c] for c in given}
    frames = {"items": pd.DataFrame([row])}
    complete = [path for path in DEMAND_RATE_PATHS if set(path) <= set(given)]

    missing = MODEL_1.missing_inputs(frames)

    assert bool(missing) == (not complete)
    if complete:
        MODEL_1.from_frames(frames)
    else:
        with pytest.raises(TabularInputError) as error:
            MODEL_1.from_frames(frames)
        assert [p.kind for p in error.value.problems] == ["missing_input_path"]
    offered = missing[0].alternatives if missing else ()
    # the fewest columns that complete some path, each offered once
    assert len(set(offered)) == len(offered)
    assert not any(set(a) < set(b) for a in offered for b in offered)
    for alternative in offered:
        completed = {"items": pd.DataFrame([row | {c: PATH_VALUES[c] for c in alternative}])}
        MODEL_1.from_frames(completed)


def test_a_column_completing_two_paths_is_offered_once():
    row = {"repair_turnaround_time": 10.0, "unit_price": 8500.0, "mtbr_hours": 120.0, "removals_per_1000_hours": 8.0}
    frames = {"items": pd.DataFrame([row | {"number_of_systems": 40}])}

    (missing,) = MODEL_1.missing_inputs(frames)

    # the operating hours complete the derived and the removal-rate path at once
    assert missing.alternatives == (("demand_rate",), ("operating_hours_per_system",), ("mtbr_calendar_time",))


@pytest.mark.parametrize("spec", list_models(), ids=lambda spec: spec.name)
def test_column_docs_cover_every_template_column(spec):
    docs = spec.tabular.column_docs()
    template = spec.tabular.template_frames()
    assert list(zip(docs["sheet"], docs["column"])) == [
        (sheet, column) for sheet, frame in template.items() for column in frame.columns
    ]
    for sheet in docs.loc[docs["input_path"].notna(), "sheet"].unique():
        rows = docs[(docs["sheet"] == sheet) & docs["input_path"].notna()]
        path_of = dict(zip(rows["column"], rows["input_path"]))
        model = spec.tabular.row_models.get(sheet, spec.raw_input)
        expected: dict[str, str] = {}
        for target, ways in model.INPUT_PATHS.items():
            # a column of another sheet (`product_variants.operating_hours_per_system`) is not this
            # sheet's
            for column in {field for fields in ways.values() for field in fields if "." not in field}:
                expected[column] = f"{target}: " + ", ".join(way for way, fields in ways.items() if column in fields)
        assert path_of == expected
        if model.INPUT_PATHS != SingleSiteSingleLRURawInput.INPUT_PATHS:
            continue
        if spec.name == "depot_single_site_multi_lru_operating_program":
            assert path_of == {
                "mtbr_hours": "removals_per_operating_hour: mtbr",
                "removals_per_1000_hours": "removals_per_operating_hour: removal_rate",
            }
            continue
        assert set(path_of) == set(PATH_VALUES)
        assert path_of["number_of_systems"] == "demand_rate: derived, calendar, removal_rate"
        assert path_of["operating_hours_per_system"] == "demand_rate: derived, removal_rate"
        assert path_of["mtbr_hours"] == "demand_rate: derived"


DEMAND_FIGURES = [
    "demand_rate",
    "demand_rate_per_system",
    "mtbr_hours",
    "mtbr_calendar_time",
    "removals_per_1000_hours",
    "removals_per_operating_hour",
]


def descriptions(model: type[BaseModel]) -> dict[str, str]:
    """Every field's description, by class and field, those of the rows in its lists too."""
    found = {}
    for name, field in model.model_fields.items():
        for row in get_args(field.annotation):
            if isinstance(row, type) and issubclass(row, BaseModel):
                found |= descriptions(row)
        if field.description:
            found[f"{model.__name__}.{name}"] = field.description
    return found


@pytest.mark.parametrize("spec", list_models(), ids=lambda spec: spec.name)
def test_descriptions_say_removal_and_demand_and_what_a_demand_figure_counts(spec):
    documented = spec.tabular.column_docs().set_index(["sheet", "column"])["description"]
    raw, final = descriptions(spec.raw_input), descriptions(spec.final_input)
    assert set(documented) == set(raw.values()) and final
    for where, text in (raw | final).items():
        # the warning about another figure, and a source's own symbol
        plain = text.replace("mean time between failures (MTBF)", "").replace("(NRTS in the source)", "")
        assert not re.search("defect|fail|arrival rate|transport|repair shop|NRTS", plain, re.IGNORECASE), where
        field = where.split(".")[1]
        if field in DEMAND_FIGURES:
            assert "every removal that sends a unit to the workshop counts, scheduled ones included" in text.lower(), where
        if field in ("mtbr_hours", "mtbr_calendar_time"):
            assert text.startswith("Mean time between removals (MTBR)"), where
            assert "A mean time between failures (MTBF) is another figure" in text, where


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
