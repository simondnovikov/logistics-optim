import numpy as np
import pandas as pd
import pytest
from examples import RAW_EXAMPLES

from logistics_optim.registry import get_model, list_models
from logistics_optim.tabular import TabularInputError

MODEL_1 = get_model("single_base_single_lru").tabular
MODEL_2 = get_model("single_base_multi_lru").tabular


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


def test_sheets_are_one_row_per_list_element_plus_one_row_of_scalars():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_base_multi_lru"])
    assert list(frames) == ["items", "settings"]
    assert len(frames["items"]) == 3
    assert frames["settings"].to_dict("records") == [{"cost_cap": 500_000.0, "number_of_systems": 40}]
    assert list(MODEL_1.template_frames()) == ["items"]


def test_filled_template_converts_with_spreadsheet_quirks():
    template = MODEL_2.template_frames()
    rows = [
        # whole numbers arrive as floats, blanks as NaN or empty strings
        {"item_name": "pump", "arrival_rate": 2.0, "mean_repair_time": 10.0, "unit_cost": 8500.0},
        {},
        {
            "item_name": "module",
            "utilization_per_system": 6.0,
            "mtbr_hours": 240.0,
            "number_of_systems": np.float64(40.0),
            "mean_repair_time": 120.0,
            "mean_repair_time_unit": "hour",
            "unit_cost": 3000.0,
            "arrival_rate_time_unit": "  ",
        },
    ]
    items = pd.DataFrame(rows, columns=template["items"].columns)

    raw = MODEL_2.from_frames({"items": items, "notes": pd.DataFrame({"anything": [1]})})

    assert [item.item_name for item in raw.items] == ["pump", "module"]
    assert raw.items[0].arrival_rate_time_unit == "day"
    assert raw.items[1].number_of_systems == 40
    assert raw.items[1].arrival_rate_time_unit == "day"
    assert raw.cost_cap is None and raw.number_of_systems is None


def test_field_errors_name_sheet_row_and_column():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_base_multi_lru"])
    frames["items"].loc[1, "unit_cost"] = -5.0
    frames["items"].loc[2, "mean_repair_time_unit"] = "fortnight"
    frames["settings"].loc[0, "cost_cap"] = 0.0
    assert problems(MODEL_2, frames) == [
        ("items", 1, "unit_cost"),
        ("items", 2, "mean_repair_time_unit"),
        ("settings", 0, "cost_cap"),
    ]


def test_input_path_errors_name_the_row_and_keep_its_position_past_blank_rows():
    items = MODEL_2.to_frames(RAW_EXAMPLES["single_base_multi_lru"])["items"]
    blank = pd.DataFrame([{}], columns=items.columns)
    items = pd.concat([items.iloc[:1], blank, items.iloc[1:]], ignore_index=True)
    items.loc[2, "mtbr_hours"] = None

    with pytest.raises(TabularInputError) as error:
        MODEL_2.from_frames({"items": items})

    (problem,) = error.value.problems
    assert (problem.sheet, problem.row, problem.column) == ("items", 2, None)
    assert problem.message.startswith("provide either arrival_rate directly")
    assert str(problem).startswith("items, row 3: provide either")


def test_structural_problems_are_reported_before_validation():
    frame = MODEL_1.to_frames(RAW_EXAMPLES["single_base_single_lru"])["items"]

    assert problems(MODEL_1, {"items": frame.rename(columns={"mtbr_hours": "mtbr"})}) == [("items", None, "mtbr")]
    assert problems(MODEL_1, {"items": pd.concat([frame, frame])}) == [("items", None, None)]
    assert ("items", None, "unit_cost") in problems(MODEL_1, {})
    assert problems(MODEL_2, {"items": frame}) == [("items", None, None)]


@pytest.mark.parametrize("spec", list_models(), ids=lambda spec: spec.name)
def test_column_docs_cover_every_template_column(spec):
    docs = spec.tabular.column_docs()
    template = spec.tabular.template_frames()
    assert list(zip(docs["sheet"], docs["column"])) == [
        (sheet, column) for sheet, frame in template.items() for column in frame.columns
    ]
    path_columns = set(docs.loc[docs["input_path"].notna(), "column"])
    assert path_columns == {"arrival_rate", "utilization_per_system", "mtbr_hours", "number_of_systems"}
