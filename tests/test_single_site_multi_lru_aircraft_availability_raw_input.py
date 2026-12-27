"""Model 8: the raw input and what is refused."""

import pytest
import single_site_multi_lru_aircraft_availability_cases as cases
from pydantic import ValidationError

from logistics_optim.eligibility import check_eligibility
from logistics_optim.models.single_site_multi_lru_aircraft_availability import (
    EXAMPLE,
    SPEC,
    AircraftAvailabilityInput,
    AircraftAvailabilityRawInput,
    ApplicationRawInput,
    Item,
    ItemRawInput,
    ProductVariantRawInput,
    resolve,
)

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params


def test_final_input_rejects_inconsistent_sheets(params):
    values = params.model_dump()
    with pytest.raises(ValidationError, match="applied to at least one product variant"):
        AircraftAvailabilityInput(**values | {"applications": values["applications"][:3]})
    with pytest.raises(ValidationError, match="name an item and a product variant"):
        AircraftAvailabilityInput(**values | {"applications": [*values["applications"], {**values["applications"][0], "product_variant_name": "c"}]})
    with pytest.raises(ValidationError, match="every product variant or for none"):
        AircraftAvailabilityInput(**values | {"product_variants": [values["product_variants"][0], {**values["product_variants"][1], "operating_hours_per_system": None}]})
    with pytest.raises(ValidationError, match="at most max_stock_level"):
        Item(item_name="x", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=2, existing_quantity=3)


def raw(**update) -> AircraftAvailabilityRawInput:
    return EXAMPLE.model_copy(update=update)


def test_resolve_derives_each_items_rate_from_its_installed_units_and_their_hours():
    params = resolve(EXAMPLE)
    rates = {item.item_name: item.demand_rate for item in params.items}

    # radar: once on all 40 aircraft, 30 operating 1.5 h a day and 10 operating 1 h: 55 h a day, one
    # removal per 150 h
    assert rates["radar"] == pytest.approx(55 / 150)
    # pump: twice per aircraft, 110 h a day, 10 removals per 1,000 h
    assert rates["hydraulic_pump"] == pytest.approx(110 * 10 / 1000)
    assert rates["cargo_door_actuator"] == pytest.approx(0.1)
    # pod: on 15 aircraft, one removal per 2 months each
    assert rates["satcom_terminal"] == pytest.approx(15 / (2 * 30.4375))
    assert params.items[3].repair_turnaround_time == pytest.approx(15.0)
    assert params.number_of_systems == EXAMPLE.number_of_systems == 40


def test_an_item_without_applications_is_installed_once_on_every_aircraft():
    params = resolve(raw(applications=[]))

    assert [(a.item_name, a.product_variant_name, a.quantity_per_system, a.application_share) for a in params.applications][:2] == [
        ("radar", "passenger", 1, 1.0),
        ("radar", "freighter", 1, 1.0),
    ]
    assert len(params.applications) == 8


def test_defaults_fill_the_horizon_from_the_existing_quantity_and_the_cost_cap_from_it():
    items = [item.model_copy(update={"existing_quantity": 50}) if item.item_name == "radar" else item for item in EXAMPLE.items]
    params = resolve(raw(items=items, cost_cap=None))

    radar = params.items[0]
    assert radar.max_stock_level == 50 and radar.existing_quantity == 50
    assert params.cost_cap == pytest.approx(sum((i.max_stock_level - i.existing_quantity) * i.unit_price for i in params.items))


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        ({"product_variants": [ProductVariantRawInput(product_variant_name="a", number_of_systems=4)] * 2}, "repeated_product_variant_name"),
        (
            {"product_variants": [ProductVariantRawInput(product_variant_name="a", number_of_systems=4, operating_hours_per_system=1.0), ProductVariantRawInput(product_variant_name="b", number_of_systems=4)]},
            "partial_operating_hours",
        ),
        ({"product_variants": [ProductVariantRawInput(product_variant_name="passenger", number_of_systems=30)]}, "missing_input_path"),
        ({"applications": [ApplicationRawInput(item_name="radar", product_variant_name="combi")]}, "unknown_application_name"),
        ({"applications": [ApplicationRawInput(item_name="radar", product_variant_name="freighter")] * 2}, "repeated_application"),
    ],
)
def test_raw_input_names_the_sheet_of_an_inconsistency(change, kind):
    data = EXAMPLE.model_dump() | {k: [v.model_dump() for v in value] for k, value in change.items()}
    with pytest.raises(ValidationError) as error:
        AircraftAvailabilityRawInput.model_validate(data)
    (problem,) = error.value.errors()
    assert problem["type"] == kind and problem["loc"] == (next(iter(change)),)


def test_raw_item_needs_one_demand_rate_path():
    with pytest.raises(ValidationError, match="give demand_rate, or mtbr_hours"):
        ItemRawInput(item_name="x", repair_turnaround_time=1.0, unit_price=1.0)


def test_eligibility_asks_for_the_product_variants_operating_hours_of_items_removed_per_operating_hour():
    frames = SPEC.tabular.to_frames(EXAMPLE)
    frames["product_variants"] = frames["product_variants"].drop(columns=["operating_hours_per_system", "operating_hours_time_unit"])
    (result,) = [r for r in check_eligibility(frames) if r.model is SPEC]

    assert not result.can_run and result.problems == ()
    # radar (mtbr_hours) and hydraulic_pump (removals_per_1000_hours); the other two need no hours
    assert [(m.sheet, m.target, m.rows) for m in result.missing] == [("items", "demand_rate", (0,)), ("items", "demand_rate", (1,))]
    for missing in result.missing:
        assert set(missing.alternatives) == {("demand_rate",), ("product_variants.operating_hours_per_system",), ("mtbr_calendar_time",)}


def test_path_checks_warn_when_two_paths_disagree():
    items = [EXAMPLE.items[0].model_copy(update={"removals_per_1000_hours": 1000 / 150 * 1.05}), *EXAMPLE.items[1:]]
    checks = raw(items=items).path_checks()

    warnings = [c for c in checks if c.level == "warning"]
    assert [c.item for c in warnings] == ["radar"] and "removal_rate path" in warnings[0].finding


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({0: {"max_stock_level": 10**400}}, "radar"),
        ({0: {"max_stock_level": 10**300, "unit_price": 1e10}}, "radar"),
        ({i: {"max_stock_level": 10**300, "unit_price": 1.5e8} for i in (0, 1)}, "every item"),
        ({0: {"demand_rate": 1e300, "mtbr_hours": None, "repair_turnaround_time": 1e6, "unit_price": 1e3}}, "radar"),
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
