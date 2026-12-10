import pandas as pd
import pytest
from raw_examples import RAW_EXAMPLES

from logistics_optim.eligibility import check_eligibility
from logistics_optim.registry import get_model
from logistics_optim.tabular import MissingInput, TabularInputError

MODEL_2 = get_model("single_base_multi_lru").tabular


def by_model(frames: dict[str, pd.DataFrame]) -> dict:
    return {result.model.name: result for result in check_eligibility(frames)}


def three_items() -> pd.DataFrame:
    return MODEL_2.to_frames(RAW_EXAMPLES["single_base_multi_lru"])["items"]


def test_one_complete_item_runs_model_1_but_not_model_2():
    results = by_model({"items": three_items().iloc[:1]})

    assert results["single_base_single_lru"].can_run
    multi = results["single_base_multi_lru"]
    assert not multi.can_run
    assert multi.missing == ()
    assert [(p.sheet, p.row, p.kind) for p in multi.problems] == [("items", None, "too_short")]
    assert str(multi.problems[0]) == "items: expected at least 2 rows, found 1"


def test_several_complete_items_run_model_2_but_not_model_1():
    results = by_model({"items": three_items()})

    assert results["single_base_multi_lru"].can_run
    single = results["single_base_single_lru"]
    assert single.missing == ()
    assert [p.kind for p in single.problems] == ["row_count"]


def test_incomplete_input_path_lists_what_each_alternative_still_needs():
    items = three_items()
    items.loc[1, "mtbr_hours"] = None
    items.loc[0, ["mtbr_hours", "number_of_systems"]] = None

    multi = by_model({"items": items})["single_base_multi_lru"]

    assert not multi.can_run
    assert multi.problems == ()
    assert multi.missing == (
        MissingInput(
            "items",
            "arrival_rate",
            (
                ("arrival_rate",),
                ("mtbr_hours", "number_of_systems"),
                ("mtbr_calendar_time", "number_of_systems"),
                ("removals_per_1000_hours", "number_of_systems"),
            ),
            (0,),
        ),
        # number_of_systems is there: one more column completes a path
        MissingInput(
            "items",
            "arrival_rate",
            (("arrival_rate",), ("mtbr_hours",), ("mtbr_calendar_time",), ("removals_per_1000_hours",)),
            (1,),
        ),
    )


def test_missing_required_columns_are_grouped_over_rows():
    items = three_items().drop(columns="unit_cost")

    multi = by_model({"items": items})["single_base_multi_lru"]

    assert multi.missing == (MissingInput("items", "unit_cost", (("unit_cost",),), (0, 1, 2)),)
    assert multi.problems == ()


def test_invalid_values_are_reported_apart_from_missing_data():
    items = three_items()
    items.loc[0, "unit_cost"] = -1.0
    items.loc[1, "mean_repair_time"] = None
    # the third example item gives arrival_rate directly; completing the other path conflicts
    items.loc[2, ["utilization_per_system", "mtbr_hours", "number_of_systems"]] = [6.0, 80.0, 40]

    multi = by_model({"items": items})["single_base_multi_lru"]

    assert multi.missing == (MissingInput("items", "mean_repair_time", (("mean_repair_time",),), (1,)),)
    assert [(p.row, p.column, p.kind) for p in multi.problems] == [
        (0, "unit_cost", "greater_than"),
        (2, None, "conflicting_input_paths"),
    ]


def test_no_data_at_all_reports_every_required_input_without_rows():
    results = by_model({})

    for result in results.values():
        assert not result.can_run
        assert {(m.target, m.rows) for m in result.missing} == {
            ("mean_repair_time", None),
            ("unit_cost", None),
            ("arrival_rate", None),
        }
    arrival = next(m for m in results["single_base_single_lru"].missing if m.target == "arrival_rate")
    assert arrival.alternatives == (
        ("arrival_rate",),
        ("utilization_per_system", "mtbr_hours", "number_of_systems"),
        ("mtbr_calendar_time", "number_of_systems"),
        ("utilization_per_system", "removals_per_1000_hours", "number_of_systems"),
    )


@pytest.mark.parametrize("empty_first", [True, False])
def test_nothing_is_concluded_from_a_sheet_that_occurs_twice(empty_first):
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_base_multi_lru"])
    items, empty = frames["items"], frames["items"].iloc[:0]
    first, second = (empty, items) if empty_first else (items, empty)

    results = by_model(frames | {"items": first, " Items": second})

    for result in results.values():
        assert result.missing == ()
        assert [(p.sheet, p.kind) for p in result.problems] == [("items", "duplicate_sheet")]


def test_nothing_is_concluded_from_a_column_that_occurs_twice():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_base_multi_lru"])
    frames["items"]["Unit_Cost "] = frames["items"]["unit_cost"]
    frames["items"]["unit_cost"] = None

    results = by_model(frames)

    for result in results.values():
        assert result.missing == ()
        assert [(p.column, p.kind) for p in result.problems] == [("unit_cost", "duplicate_column")]


@pytest.mark.parametrize("drop", [[], ["mtbr_hours"], ["unit_cost"], ["mtbr_hours", "unit_cost", "mean_repair_time"]])
def test_missing_inputs_agree_with_validation(drop):
    items = three_items().iloc[:2].drop(columns=drop)

    missing = MODEL_2.missing_inputs({"items": items})
    try:
        MODEL_2.from_frames({"items": items})
        missing_kinds = set()
    except TabularInputError as error:
        missing_kinds = {p.kind for p in error.problems}

    assert bool(missing) == bool(missing_kinds)
    assert missing_kinds <= {"missing", "missing_input_path"}
