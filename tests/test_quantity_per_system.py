import pandas as pd
import pytest
from pydantic import BaseModel

from logistics_optim.eligibility import read_frames
from logistics_optim.input_paths import complete_path
from logistics_optim.models.single_base_single_lru.raw_schema import (
    arrival_rate_columns,
    arrival_rate_from_path,
)
from logistics_optim.registry import ModelSpec, get_model

MODELS = [
    "single_base_single_lru",
    "single_base_multi_lru",
    "depot_multi_base_single_lru",
    "single_base_single_lru_multi_sru",
    "depot_multi_base_single_lru_multi_sru",
    "depot_multi_base_single_lru_lateral",
    "finite_fleet_repair_channels",
]
QUANTITY = 4
PATHS = ["direct", "derived", "calendar", "removal_rate"]
RATE_COLUMNS = ("arrival_rate", "operating_hours_per_system", "mtbr_hours", "mtbr_calendar_time", "removals_per_1000_hours")


def item_rows(data: dict) -> list[dict]:
    """The rows of the `items` sheet, where `quantity_per_system` is."""
    return data.get("items", [data])


def rate_rows(data: dict) -> list[dict]:
    """The rows that give an arrival rate: the bases where a model has them, else the items."""
    return data.get("bases", item_rows(data))


def variant(spec: ModelSpec, quantity: int, *, path: str | None = None) -> BaseModel:
    """The model's example with `quantity` on every item and, with `path`, every row that gives an arrival rate
    giving the same rate per day by that path alone."""
    data = spec.example.model_dump()
    for row in item_rows(data):
        row["quantity_per_system"] = quantity
    if path is not None:
        rows = rate_rows(data)
        rates = [rate_per_day(row) for row in rows]
        for row, rate in zip(rows, rates, strict=True):
            by_path(row, rate, path)
    return spec.raw_input.model_validate(data)


def rate_per_day(row: dict) -> float:
    columns = {name: value for name, value in row.items() if name != "quantity_per_system"}
    model_1 = arrival_rate_columns(_Row(**columns), "row")
    return arrival_rate_from_path(model_1, complete_path(model_1, "arrival_rate"))


class _Row(BaseModel, extra="allow"):
    pass


def by_path(row: dict, rate: float, path: str) -> None:
    """`row` changed in place to give `rate` per day by `path` and no other."""
    fleet = row.get("number_of_systems") or 10
    row.update(dict.fromkeys(RATE_COLUMNS))
    row.update(arrival_rate_time_unit="day", operating_hours_time_unit="day", mtbr_calendar_time_unit="day")
    if path == "direct":
        row["arrival_rate"] = rate
        return
    row["number_of_systems"] = fleet
    if path == "calendar":
        row["mtbr_calendar_time"] = fleet / rate
        return
    row["operating_hours_per_system"] = rate * 100 / fleet
    if path == "derived":
        row["mtbr_hours"] = 100.0
    else:
        row["removals_per_1000_hours"] = 10.0


def table(spec: ModelSpec, raw: BaseModel) -> pd.DataFrame:
    return spec.core_table(spec.resolve(raw))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("name", MODELS)
def test_the_quantity_enters_no_rate_on_any_path(name, path):
    spec = get_model(name)

    one, several = variant(spec, 1, path=path), variant(spec, QUANTITY, path=path)

    rows = getattr(several, "bases", None) or getattr(several, "items", None) or [several]
    assert {complete_path(arrival_rate_columns(row, "row"), "arrival_rate") for row in rows} == {path}
    assert spec.resolve(several) == spec.resolve(one)
    pd.testing.assert_frame_equal(table(spec, several), table(spec, one), check_exact=True)


@pytest.mark.parametrize("name", MODELS)
def test_a_quantity_of_1_is_the_default_and_leaves_the_example_as_it_was(name):
    spec = get_model(name)

    assert {row["quantity_per_system"] for row in item_rows(spec.example.model_dump())} == {1}
    assert spec.resolve(variant(spec, 1)) == spec.resolve(spec.example)


@pytest.mark.parametrize("name", MODELS)
def test_the_items_sheets_quantity_is_read_not_left_to_model_9(name):
    spec = get_model(name)
    frames = spec.tabular.to_frames(variant(spec, 1))
    frames["items"]["quantity_per_system"] = QUANTITY

    assert {row["quantity_per_system"] for row in item_rows(read_frames(spec, frames).model_dump())} == {QUANTITY}


def pooled_warnings(spec: ModelSpec, raw: BaseModel) -> list:
    return [check for check in spec.precompute(raw, spec.resolve(raw)) if "quantity_per_system" in check.finding]


@pytest.mark.parametrize("name", MODELS[:-1])
def test_models_1_to_6_warn_once_per_item_with_several_units(name):
    spec = get_model(name)

    warnings = pooled_warnings(spec, variant(spec, 2))

    assert [check.item for check in warnings] == [row["item_name"] for row in item_rows(spec.example.model_dump())]
    assert {(check.stage, check.level) for check in warnings} == {("precompute", "warning")}
    assert warnings[0].finding.startswith("quantity_per_system is 2: each system carries 2 units of this item")
    assert "not the share of systems with all their units installed" in warnings[0].decision
    assert pooled_warnings(spec, variant(spec, 1)) == []


def test_model_7_does_not_warn_its_availability_is_exact_for_any_quantity():
    spec = get_model("finite_fleet_repair_channels")

    assert pooled_warnings(spec, variant(spec, 2)) == []


def test_no_warning_without_an_availability_column():
    spec = get_model("single_base_single_lru")
    raw = spec.raw_input(arrival_rate=2.0, mean_repair_time=10.0, unit_price=1.0, quantity_per_system=2)

    assert "availability" not in table(spec, raw).columns
    assert pooled_warnings(spec, raw) == []


@pytest.mark.parametrize("quantity", [0, 1.5])
@pytest.mark.parametrize("name", MODELS)
def test_the_quantity_is_a_whole_number_of_at_least_1(name, quantity):
    spec = get_model(name)

    with pytest.raises(ValueError, match="quantity_per_system"):
        variant(spec, quantity)
