import pandas as pd
import pytest
from pydantic import BaseModel

from logistics_optim.eligibility import read_frames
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
# a power of 2, so that dividing an MTBR by it and multiplying the rate by it round alike
QUANTITY = 4


def item_rows(data: dict) -> list[dict]:
    """The rows of the `items` sheet, where `quantity_per_system` is."""
    return data.get("items", [data])


def rate_rows(data: dict) -> list[dict]:
    """The rows that give an arrival rate: the bases where a model has them, else the items."""
    return data.get("bases", item_rows(data))


def variant(spec: ModelSpec, quantity: int, *, mtbr_over: int = 1) -> BaseModel:
    """The model's example with `quantity` on every item and every given `mtbr_hours` divided by `mtbr_over`."""
    data = spec.example.model_dump()
    for row in item_rows(data):
        row["quantity_per_system"] = quantity
    for row in rate_rows(data):
        if row.get("mtbr_hours") is not None:
            row["mtbr_hours"] /= mtbr_over
    return spec.raw_input.model_validate(data)


def table(spec: ModelSpec, raw: BaseModel) -> pd.DataFrame:
    return spec.core_table(spec.resolve(raw))


@pytest.mark.parametrize("name", MODELS)
def test_a_quantity_of_1_is_the_default_and_leaves_the_example_as_it_was(name):
    spec = get_model(name)

    assert {row["quantity_per_system"] for row in item_rows(spec.example.model_dump())} == {1}
    assert spec.resolve(variant(spec, 1)) == spec.resolve(spec.example)


@pytest.mark.parametrize("name", MODELS)
def test_a_quantity_with_the_per_unit_mtbr_is_one_unit_with_the_mtbr_divided_by_it(name):
    spec = get_model(name)

    per_unit = variant(spec, QUANTITY)
    per_system = variant(spec, 1, mtbr_over=QUANTITY)

    assert spec.resolve(per_unit) == spec.resolve(per_system)
    assert spec.resolve(per_unit) != spec.resolve(spec.example)
    pd.testing.assert_frame_equal(table(spec, per_unit), table(spec, per_system), check_exact=True)


@pytest.mark.parametrize("name", MODELS)
def test_a_direct_arrival_rate_is_not_multiplied_and_agrees_with_the_per_unit_path_it_stands_for(name):
    spec = get_model(name)
    data = variant(spec, QUANTITY).model_dump()
    # the first row giving its rate from operating hours, now given its rate over the fleet directly as well
    row = next(row for row in rate_rows(data) if row.get("mtbr_hours") is not None)
    row["arrival_rate"] = QUANTITY * row["number_of_systems"] * row["utilization_per_system"] / row["mtbr_hours"]
    direct = spec.raw_input.model_validate(data)
    for one in item_rows(data):
        one["quantity_per_system"] = 1
    for other in rate_rows(data):
        if other is not row and other.get("mtbr_hours") is not None:
            other["mtbr_hours"] /= QUANTITY

    assert spec.resolve(direct) == spec.resolve(spec.raw_input.model_validate(data))
    checks = spec.precompute(direct, spec.resolve(direct))
    assert not [check for check in checks if check.level == "warning" and " path " in check.finding]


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
    raw = spec.raw_input(arrival_rate=2.0, mean_repair_time=10.0, unit_cost=1.0, quantity_per_system=2)

    assert "availability" not in table(spec, raw).columns
    assert pooled_warnings(spec, raw) == []
