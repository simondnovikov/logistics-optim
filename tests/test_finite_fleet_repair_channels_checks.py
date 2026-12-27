"""Model 7: the raw input, what is refused, and the checks made before and after the computation."""

import math

import numpy as np
import pandas as pd
import pytest
from finite_fleet_repair_channels_cases import small
from pydantic import ValidationError

from logistics_optim.models.finite_fleet_repair_channels import (
    EXAMPLE,
    FiniteFleetRepairChannelsRawInput,
    analytic_efficient_designs,
    box,
    cheapest_designs,
    check_computable,
    design_table,
    expectations,
    postcheck,
    precompute,
    resolve,
    table_rows,
    work,
)
from logistics_optim.registry import get_model


def test_precompute_records_the_paths_defaults_utilizations_and_arithmetic():
    params = resolve(EXAMPLE)

    checks = precompute(EXAMPLE, params)

    assert [check.level for check in checks] == ["info"] * len(checks)
    findings = " ".join(check.finding for check in checks)
    assert "derived path" in " ".join(check.decision for check in checks)
    for bound in ("max_stock_level", "max_site_channels", "max_depot_channels"):
        assert f"{bound} was not given." in findings
    assert "x_U = 20.8333, x_B = 1, x_D = 4.83333" in findings
    assert "carried as its logarithm" in checks[-1].decision
    assert "decimal arithmetic" in precompute(EXAMPLE, params, raised_precision=True)[-1].decision


def test_precompute_records_no_default_for_a_bound_given():
    raw = EXAMPLE.model_copy(update={"max_stock_level": 5, "max_site_channels": 3, "max_depot_channels": 4})

    checks = precompute(raw, resolve(raw))

    assert not any("was not given" in check.finding for check in checks)
    assert not any("exceed number_of_systems" in check.finding for check in checks)


def test_postcheck_flags_values_outside_their_range_and_suggests_raised_precision():
    params = small()
    table = analytic_efficient_designs(params)
    table.loc[0, "availability"] = -2e-16
    table.loc[1, "prob_all_operating"] = 1 + 2e-16

    checks = postcheck(params, table)
    raised = postcheck(params, table, raised_precision=True)

    # the second also puts prob_all_operating above availability
    assert [check.level for check in checks] == ["warning"] * 3
    assert all(check.suggests_raised_precision for check in checks)
    assert not any(check.suggests_raised_precision for check in raised)
    assert [check.level for check in postcheck(params, analytic_efficient_designs(params))] == ["info"]


def test_postcheck_warns_of_missing_values_and_of_all_operating_above_availability():
    params = small()
    table = analytic_efficient_designs(params)
    table.loc[2, "expected_backorders"] = np.nan
    table.loc[1, "prob_all_operating"] = table.loc[1, "availability"] + 1e-9

    checks = postcheck(params, table)

    assert [check.level for check in checks] == ["warning", "warning"]
    assert "expected_backorders is NaN in 1 of" in checks[0].finding and not checks[0].suggests_raised_precision
    assert "prob_all_operating is above availability" in checks[1].finding and checks[1].suggests_raised_precision
    table.loc[1, "prob_all_operating"] = table.loc[1, "availability"] + 1e-13
    assert len(postcheck(params, table)) == 1
    table.loc[1, "prob_all_operating"] = table.loc[1, "availability"] + 1e-9
    raised = postcheck(params, table, raised_precision=True)
    assert "prob_all_operating is above availability" in raised[1].finding
    assert "Report the input" in raised[1].decision and not raised[1].suggests_raised_precision


def test_channel_bounds_above_every_lru_cost_no_work_and_are_recorded():
    params = small(max_stock_level=2)
    ceiling = params.number_of_systems + params.max_stock_level
    clamped = params.model_copy(update={"max_site_channels": ceiling, "max_depot_channels": ceiling})
    huge = params.model_copy(update={"max_site_channels": 10**9, "max_depot_channels": 10**9})

    assert box(huge) == (2, ceiling, ceiling)
    assert work(huge) == work(clamped)
    assert table_rows(huge) == table_rows(clamped)
    pd.testing.assert_frame_equal(design_table(huge), design_table(clamped))
    assert any("are lowered to it" in check.decision for check in precompute(None, huge))


def test_resolve_converts_every_time_to_days_and_derives_the_demand_rate_per_system():
    raw = FiniteFleetRepairChannelsRawInput(
        number_of_systems=10,
        demand_rate=3.0,
        demand_rate_time_unit="week",
        share_to_site_repair=0.4,
        share_site_repair_to_depot=0.1,
        site_mean_repair_time=36.0,
        site_mean_repair_time_unit="hour",
        depot_mean_repair_time=2.0,
        depot_mean_repair_time_unit="week",
        unit_price=1.0,
        site_channel_cost=2.0,
        depot_channel_cost=3.0,
        max_stock_level=7,
        max_site_channels=4,
        max_depot_channels=6,
    )

    params = resolve(raw)

    assert params.demand_rate_per_system == pytest.approx(3.0 / 7 / 10)
    assert params.site_mean_repair_time == pytest.approx(1.5)
    assert params.depot_mean_repair_time == pytest.approx(14.0)
    assert (params.max_stock_level, params.max_site_channels, params.max_depot_channels) == (7, 4, 6)


def test_default_bounds_are_model_1s_horizon_on_the_pipeline_and_loads():
    params = resolve(EXAMPLE)
    rate = 24 * 3.0 / 150.0
    site_load, depot_load = rate * 0.6 * 4.0, rate * (0.4 + 0.6 * 0.3) * 20.0

    def horizon(load: float) -> int:
        return math.ceil(load + 10 * math.sqrt(load) + 10)

    assert params.max_stock_level == horizon(site_load + depot_load)
    assert params.max_site_channels == horizon(site_load)
    assert params.max_depot_channels == min(horizon(depot_load), 24 + params.max_stock_level)


def test_a_workshop_no_lru_reaches_defaults_to_one_channel():
    raw = EXAMPLE.model_copy(update={"share_to_site_repair": 1.0, "share_site_repair_to_depot": 0.0})

    params = resolve(raw)

    assert params.max_depot_channels == 1 and params.max_site_channels > 1
    assert any("no removed LRU reaches the depot" in check.decision for check in precompute(raw, params))


def test_a_channel_default_is_capped_at_the_most_lrus_in_repair():
    raw = EXAMPLE.model_copy(update={"max_stock_level": 0, "number_of_systems": 2, "operating_hours_per_system": 36.0})

    params = resolve(raw)

    assert params.max_site_channels == params.max_depot_channels == 2


def huge_load(**update) -> FiniteFleetRepairChannelsRawInput:
    """Three systems whose site load, demand rate times repair time, is
    1e200 * 1e200 / 2: infinite in doubles, though each input is finite."""
    values = {
        "item_name": "pump",
        "number_of_systems": 3,
        "demand_rate": 1e200,
        "share_to_site_repair": 0.5,
        "share_site_repair_to_depot": 0.2,
        "site_mean_repair_time": 1e200,
        "depot_mean_repair_time": 2.0,
        "unit_price": 1.0,
        "site_channel_cost": 1.0,
        "depot_channel_cost": 1.0,
    }
    return FiniteFleetRepairChannelsRawInput(**(values | update))


def test_an_infinite_load_needs_no_default_when_every_bound_is_given():
    raw = huge_load(max_stock_level=3, max_site_channels=2, max_depot_channels=2)

    params = resolve(raw)

    assert (params.max_stock_level, params.max_site_channels, params.max_depot_channels) == (3, 2, 2)
    assert not analytic_efficient_designs(params).empty
    assert not any("was not given" in check.finding for check in precompute(raw, params))


def test_an_infinite_load_sets_its_channels_to_every_lru_in_repair():
    raw = huge_load(max_stock_level=3)

    params = resolve(raw)

    assert params.max_site_channels == params.max_depot_channels == 3 + 3
    decisions = [check.decision for check in precompute(raw, params) if "channels was not given" in check.finding]
    assert "It is set to 6: the site's load" in decisions[0] and "not finite in doubles" in decisions[0]
    assert "Model 1's horizon on the depot's load" in decisions[1]


def test_an_infinite_pipeline_cannot_set_the_stock_bound():
    with pytest.raises(ValueError, match="pump: .* so max_stock_level cannot be set from it; give it"):
        resolve(huge_load(max_site_channels=2, max_depot_channels=2))


@pytest.mark.parametrize(
    "update, name",
    [
        ({"share_to_site_repair": 0.0, "site_mean_repair_time": 1e308, "site_mean_repair_time_unit": "year"},
         "site_mean_repair_time"),
        ({"depot_mean_repair_time": 5e-324, "depot_mean_repair_time_unit": "hour"}, "depot_mean_repair_time"),
    ],
)
@pytest.mark.parametrize("bounds", [{}, {"max_stock_level": 2, "max_site_channels": 1, "max_depot_channels": 2}])
def test_a_rate_or_time_out_of_range_in_days_is_refused_naming_it(update, name, bounds):
    raw = huge_load(**({"demand_rate": 1.0, "site_mean_repair_time": 1.0} | update | bounds))

    with pytest.raises(ValueError, match=f"pump: {name} is not a positive finite number once converted to days"):
        resolve(raw)
    with pytest.raises(ValueError, match=f"pump: {name} is not a positive finite number"):
        raw.precompute_checks()


@pytest.mark.parametrize(
    "update, columns",
    [
        ({"demand_rate": 1e308, "demand_rate_time_unit": "hour"}, "demand_rate \\(the direct path\\)"),
        ({"demand_rate": 5e-324}, "demand_rate \\(the direct path\\)"),
        (
            {"demand_rate": None, "mtbr_calendar_time": 1e308, "mtbr_calendar_time_unit": "year"},
            "mtbr_calendar_time, number_of_systems \\(the calendar path\\)",
        ),
        (
            {"demand_rate": None, "operating_hours_per_system": 1e308, "mtbr_hours": 1e-300},
            "operating_hours_per_system, mtbr_hours, number_of_systems \\(the derived path\\)",
        ),
    ],
)
@pytest.mark.parametrize("bounds", [{}, {"max_stock_level": 2, "max_site_channels": 1, "max_depot_channels": 2}])
def test_a_demand_rate_out_of_range_is_refused_naming_its_columns(update, columns, bounds):
    raw = huge_load(**({"site_mean_repair_time": 1.0} | update | bounds))

    with pytest.raises(ValueError, match=f"pump: the demand rate of one system per day, from {columns}, is not a"):
        resolve(raw)


def test_a_load_that_underflows_is_not_taken_for_a_workshop_no_lru_reaches():
    raw = huge_load(demand_rate=1e-200, site_mean_repair_time=1e-200, depot_mean_repair_time=1e-200)

    params = resolve(raw)

    # Model 1's horizon on a load of 0, not the 1 channel of a workshop no LRU is routed to
    assert params.max_site_channels == params.max_depot_channels == 10
    decisions = " ".join(check.decision for check in raw.precompute_checks())
    assert "no removed LRU reaches" not in decisions
    assert "site repair under the same assumptions (0)" in decisions and "the depot's load (0)" in decisions


def test_no_removal_sent_to_site_repair_is_a_valid_raw_input():
    raw = EXAMPLE.model_copy(update={"share_to_site_repair": 0.0})
    field = FiniteFleetRepairChannelsRawInput.model_fields["share_to_site_repair"]

    assert not analytic_efficient_designs(resolve(raw)).empty
    assert "above 0" not in field.description


def test_a_box_no_array_can_hold_is_refused_naming_the_item():
    # a workshop load of about 1e300, finite, sets max_stock_level to about that
    raw = huge_load(demand_rate=1e150, site_mean_repair_time=1e150)
    params = resolve(raw)

    assert params.max_stock_level > 10**299 and work(params) == math.inf
    for run in (
        lambda: precompute(raw, params),
        lambda: analytic_efficient_designs(params),
        lambda: cheapest_designs(params, [0.9]),
        lambda: expectations(params, {}),
    ):
        with pytest.raises(ValueError, match="pump: the network's 5e\\+299 states .* and the box's over"):
            run()


def test_a_box_is_refused_for_its_designs_or_its_states_alone():
    designs = small(max_stock_level=2 * 10**6, max_site_channels=10**9, max_depot_channels=10**9)
    states = small(max_stock_level=2**62, max_site_channels=1, max_depot_channels=1)
    fleet = small(number_of_systems=2**62)

    with pytest.raises(ValueError, match="item: the box's 8e\\+18 designs .* are more than"):
        check_computable(designs)
    with pytest.raises(ValueError, match="item: the network's 4.61e\\+18 states .* are more than"):
        check_computable(states)
    with pytest.raises(ValueError, match="number_of_systems \\(4.61e\\+18\\) is more than"):
        check_computable(fleet)
    # within the limit: refused, if at all, by the machine's memory
    check_computable(small(max_stock_level=10**5, max_site_channels=10**5, max_depot_channels=10**5))


def test_a_box_is_refused_from_half_the_address_space():
    # 3 systems + y + 1 states of 8 bytes; numpy itself refuses from just below the whole of it
    at_limit = 2**59 - 5

    check_computable(small(max_stock_level=at_limit, max_site_channels=1, max_depot_channels=1))
    for stock in (at_limit + 1, 2**60 - 64):
        with pytest.raises(ValueError, match="item: the network's .* states"):
            check_computable(small(max_stock_level=stock, max_site_channels=1, max_depot_channels=1))


@pytest.mark.parametrize("dropped", ["share_to_site_repair", "site_mean_repair_time", "site_channel_cost"])
def test_required_columns_are_required(dropped):
    values = EXAMPLE.model_dump(exclude={dropped})

    with pytest.raises(ValidationError):
        FiniteFleetRepairChannelsRawInput(**values)


def test_a_demand_rate_needs_one_complete_path():
    values = EXAMPLE.model_dump(exclude={"mtbr_hours"})

    with pytest.raises(ValidationError, match="give demand_rate"):
        FiniteFleetRepairChannelsRawInput(**values)


def test_the_example_reads_back_from_its_sheet():
    layout = get_model("finite_fleet_repair_channels").tabular

    frames = layout.to_frames(EXAMPLE)

    assert list(frames) == ["items"] and len(frames["items"]) == 1
    assert layout.from_frames(frames) == EXAMPLE
