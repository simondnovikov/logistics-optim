"""Model 9: the raw input and its sheets, and the plots."""

import pytest
from depot_single_site_multi_lru_operating_program_cases import small
from pydantic import ValidationError

from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    EXAMPLE,
    DepotSingleSiteMultiLRUOperatingProgramRawInput,
    ItemRawInput,
    OperatingPeriodRawInput,
    analytic_shopping_list,
    resolve,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program.plots import (
    plot_availability_curve,
    plot_efficient_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError

NAME = "depot_single_site_multi_lru_operating_program"


# --- raw input ---


def raw_item(**update) -> ItemRawInput:
    values = {
        "item_name": "x",
        "unit_price": 1.0,
        "mtbr_hours": 100.0,
        "depot_repair_share": 0.5,
        "site_repair_turnaround_time": 2.0,
        "order_and_shipping_time": 3.0,
        "depot_repair_and_transit_time": 4.0,
    }
    return ItemRawInput(**(values | update))


def test_removal_rate_paths_and_their_disagreement():
    both = raw_item(removals_per_1000_hours=12.0)
    (used, other) = both.path_checks()

    assert raw_item(mtbr_hours=None, removals_per_1000_hours=10.0).path_checks()[0].decision.startswith(
        "They are taken from the removal_rate path: 0.01"
    )
    assert used.level == "info" and other.level == "warning"
    assert raw_item(removals_per_1000_hours=10.0).path_checks()[1:] == []
    with pytest.raises(ValidationError, match="mtbr_hours, or removals_per_1000_hours"):
        raw_item(mtbr_hours=None)


def test_times_convert_to_whole_days_or_are_refused():
    assert raw_item(site_repair_turnaround_time=1.0, site_repair_turnaround_time_unit="week").days("site_repair_turnaround_time") == 7
    assert raw_item(order_and_shipping_time=72.0, order_and_shipping_time_unit="hour").days("order_and_shipping_time") == 3
    with pytest.raises(ValidationError, match="depot_repair_and_transit_time must be a whole number of days.*round it"):
        raw_item(depot_repair_and_transit_time=36.0, depot_repair_and_transit_time_unit="hour")


def test_a_time_too_large_to_convert_is_a_validation_error_on_its_sheet():
    with pytest.raises(ValidationError) as error:
        raw_item(depot_repair_and_transit_time=1e307)
    assert error.value.errors()[0]["type"] == "too_many_days"

    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)
    frames["items"].loc[1, "depot_repair_and_transit_time"] = 1e307
    with pytest.raises(TabularInputError) as error:
        spec.tabular.from_frames(frames)
    (problem,) = error.value.problems
    assert (problem.sheet, problem.row) == ("items", 1)


@pytest.mark.parametrize(
    ("days", "kind"),
    [([0, 3, 3], "repeated_from_day"), ([1, 4], "no_day_0")],
)
def test_the_program_needs_day_0_and_distinct_days(days, kind):
    with pytest.raises(ValidationError) as error:
        DepotSingleSiteMultiLRUOperatingProgramRawInput.model_validate(
            EXAMPLE.model_dump() | {"operating_program": [{"from_day": d, "operating_hours_per_day": 1.0} for d in days]}
        )
    assert error.value.errors()[0]["type"] == kind


def test_item_names_must_differ():
    with pytest.raises(ValidationError, match="repeated: x"):
        DepotSingleSiteMultiLRUOperatingProgramRawInput(
            items=[raw_item(), raw_item()],
            operating_program=[OperatingPeriodRawInput(from_day=0, operating_hours_per_day=1.0)],
            evaluation_day=0,
            number_of_systems=1,
        )


def test_resolve_fills_horizons_and_cost_cap_and_reads_the_approximation_in_any_case():
    raw = DepotSingleSiteMultiLRUOperatingProgramRawInput.model_validate(EXAMPLE.model_dump() | {"approximation": " METRIC "})
    params = resolve(raw)

    assert params.approximation == "metric"
    assert [item.max_stock_level for item in params.items] == [60, 46, 38, 44]
    assert params.cost_cap == sum(item.max_stock_level * item.unit_price for item in params.items)
    hydraulic = params.items[2]
    assert (hydraulic.site_repair_turnaround_time, hydraulic.order_and_shipping_time) == (2, 7)


def test_the_example_round_trips_through_its_sheets():
    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)

    assert set(frames) == {"items", "operating_program", "settings"}
    assert len(frames["operating_program"]) == 3
    assert spec.tabular.from_frames(frames) == EXAMPLE


def test_a_bad_period_is_located_on_the_operating_program_sheet():
    spec = get_model(NAME)
    frames = spec.tabular.to_frames(EXAMPLE)
    frames["operating_program"].loc[1, "operating_hours_per_day"] = -1.0

    with pytest.raises(TabularInputError) as error:
        spec.tabular.from_frames(frames)
    (problem,) = error.value.problems
    assert (problem.sheet, problem.row, problem.column) == ("operating_program", 1, "operating_hours_per_day")


def test_plots_return_figures():
    table = analytic_shopping_list(small())

    assert plot_availability_curve(table).axes
    assert plot_efficient_curve(table).axes
    assert [line.get_label() for line in plot_stock_levels_by_item(table).axes[0].get_lines()] == ["a", "b"]


@pytest.mark.parametrize(
    ("change", "refused"),
    [
        ({0: {"max_stock_level": 10**400}}, "radar"),
        ({0: {"max_stock_level": 10**300, "unit_price": 1e10}}, "radar"),
        ({i: {"max_stock_level": 10**300, "unit_price": 1.5e8} for i in (0, 1)}, "every item"),
        ({0: {"mtbr_hours": 1e-303, "unit_price": 1e3}}, "radar"),
    ],
    ids=["horizon_beyond_doubles", "item_cost_beyond_doubles", "total_beyond_doubles", "default_horizon"],
)
def test_a_default_cost_cap_beyond_doubles_is_refused(change, refused):
    spec = get_model(NAME)
    values = spec.example.model_dump() | {"cost_cap": None}
    for index, update in change.items():
        values["items"][index] |= update

    with pytest.raises(ValueError) as error:
        spec.resolve(spec.raw_input.model_validate(values))
    message = str(error.value)
    total = "cost_cap is left blank, and its default, the cost of buying every item up to its max_stock_level"
    item = f"{refused}: cost_cap is left blank, and its default, the cost of buying this item up to its max_stock_level"
    assert message.startswith(total if refused == "every item" else item)
    assert "is not a finite number" in message and message.endswith("give cost_cap, or a lower max_stock_level")
    assert "Input" not in message
    assert spec.resolve(spec.raw_input.model_validate(values | {"cost_cap": 1e6})).cost_cap == 1e6
