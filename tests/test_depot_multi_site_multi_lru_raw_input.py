"""Model 10: the raw input, what is refused, and when the model can be run."""

import math

import pandas as pd
import pytest
from depot_multi_site_multi_lru_cases import raw_input, small
from pydantic import ValidationError
from sheets import blank, eligibility, example_sheet, frames, problems

from logistics_optim.eligibility import read_frames
from logistics_optim.models.depot_multi_site_multi_lru import (
    SPEC,
    LRUItem,
    SiteRawInput,
    precompute,
    resolve,
)
from logistics_optim.models.depot_multi_site_single_lru import Site
from logistics_optim.tabular import TabularInputError

# each LRU by one path: the fleets operate 60 and 12 hours a day
BY_PATH = {
    "direct": ({}, [("x", "n", 7.0, "week"), ("x", "s", 0.5, "day")], (1.0, 0.5)),
    "derived": ({"mtbr_hours": 120.0}, [], (0.5, 0.1)),
    "calendar": ({"mtbr_calendar_time": 4.0, "mtbr_calendar_time_unit": "week"}, [], (10 / 28, 4 / 28)),
    "removal_rate": ({"removals_per_1000_hours": 5.0}, [], (0.3, 0.06)),
}


@pytest.mark.parametrize("path", BY_PATH)
def test_each_path_gives_the_rate_at_every_site(path):
    columns, demand_rates, rates = BY_PATH[path]
    raw = raw_input([{"item_name": "x"} | columns, {"item_name": "other", "mtbr_hours": 60.0}], demand_rates)

    params = resolve(raw)

    x, other = params.items
    assert [site.demand_rate for site in x.sites] == pytest.approx(rates)
    assert [site.demand_rate for site in other.sites] == pytest.approx([1.0, 0.2])
    assert (params.transit_time_site_to_depot, params.transit_time_depot_to_site) == (0.5, 1.0)
    assert params.number_of_systems == 14
    # Model 3's default horizon, of the whole fleet's pipeline
    pipeline = sum(rates) * (5.0 + 0.5 + 1.0)
    assert x.max_stock_level == math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10)
    assert params.cost_cap == 10.0 * (x.max_stock_level + other.max_stock_level)
    used = {check.item: check.decision for check in precompute(raw, params) if "demand rate" in check.finding}
    assert used["x, all sites"].startswith(f"It is taken from the {path} path: {sum(rates):g} per day")


def test_the_first_complete_path_is_used_and_a_different_one_warned_about_at_its_site():
    # the same total, 0.6 a day, by both paths, and different rates at each site
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0, "removals_per_1000_hours": 1000 / 120.1}, {"item_name": "other", "mtbr_hours": 60.0}],
        [("x", "n", 0.1, "day"), ("x", "s", 0.5, "day")],
    )

    assert [site.demand_rate for site in resolve(raw).items[0].sites] == pytest.approx([0.1, 0.5])
    checks = [check for check in precompute(raw, resolve(raw)) if "demand rate" in check.finding]
    assert checks[0].finding == "The demand rate can be computed from: direct, derived, removal_rate."
    assert [(check.item, check.level) for check in checks if check.level == "warning"] == [
        ("x at n", "warning"),
        ("x at n", "warning"),
        ("x at s", "warning"),
        ("x at s", "warning"),
    ]
    # derived and removal_rate are within 1% of each other: no warning once direct is gone
    alone = raw.model_copy(update={"demand_rates": []})
    assert not [check for check in precompute(alone, resolve(alone)) if check.level == "warning"]


def test_demand_rates_that_miss_a_site_are_ignored_when_another_path_is_complete():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}], [("x", "n", 99.0, "day")]
    )

    assert [site.demand_rate for site in resolve(raw).items[0].sites] == pytest.approx([0.5, 0.1])
    assert precompute(raw, resolve(raw))[0].finding == "The demand rate can be computed from: derived."


def test_a_repeated_name_is_refused():
    items, sites = example_sheet(SPEC, "items"), example_sheet(SPEC, "sites")
    items.loc[1, "item_name"] = "hydraulic_pump"
    assert problems(SPEC, frames(SPEC, items=items)) == [
        ("items", None, None, "repeated_item_name", "item_name must differ between items; repeated: hydraulic_pump")
    ]
    sites.loc[1, "site_name"] = "north"
    assert problems(SPEC, frames(SPEC, sites=sites)) == [
        ("sites", None, None, "repeated_site_name", "site_name must differ between sites; repeated: north")
    ]
    sites.loc[1, "site_name"] = "depot"
    assert [p[0:4:3] for p in problems(SPEC, frames(SPEC, sites=sites))] == [("sites", "reserved_site_name")]


def test_wrong_demand_rates_rows_are_refused_at_their_row():
    demand_rates = example_sheet(SPEC, "demand_rates")
    extra = pd.DataFrame(
        [
            {"item_name": "sensor_pod", "site_name": "south", "demand_rate": 1.0},
            {"item_name": "senser_pod", "site_name": "south", "demand_rate": 1.0},
            {"item_name": "sensor_pod", "site_name": "{west}", "demand_rate": 1.0},
        ]
    )

    assert problems(SPEC, frames(SPEC, demand_rates=pd.concat([demand_rates, extra], ignore_index=True))) == [
        ("demand_rates", 3, None, "repeated_demand_rate", "sensor_pod at south has more than one row"),
        ("demand_rates", 4, "item_name", "unknown_demand_rates_name", "senser_pod is not on the items sheet"),
        ("demand_rates", 5, "site_name", "unknown_demand_rates_name", "{west} is not on the sites sheet"),
    ]


def test_names_that_give_two_stocks_one_column_are_refused():
    items = [{"item_name": "a", "mtbr_hours": 60.0}, {"item_name": "a_b", "mtbr_hours": 60.0}]
    sites = [SiteRawInput(site_name=name, number_of_systems=1, operating_hours_per_system=1.0) for name in ("c", "b_c")]

    with pytest.raises(ValidationError) as caught:
        raw_input(items, sites=sites)

    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == (("items", 1, "item_name"), "shared_stock_column")
    assert error["msg"].startswith("a_b at c and a at b_c would share the result's column stock_level_a_b_c")
    # the same with the depot's column
    with pytest.raises(ValidationError, match="a_b at depot and a at b_depot"):
        raw_input(items, sites=[sites[0].model_copy(update={"site_name": "b_depot"})])
    # an underscore alone is no clash
    assert raw_input(items, sites=[sites[0]]).items[1].item_name == "a_b"


def test_the_final_input_refuses_the_same_names():
    pump, radar = small().items

    def refused(match: str, items: list[LRUItem]) -> None:
        with pytest.raises(ValidationError, match=match):
            small(items=items)

    def based(item: LRUItem, *names: str, **update) -> LRUItem:
        return item.model_copy(update={"sites": [Site(site_name=name, demand_rate=1.0) for name in names]} | update)

    refused("item_name must be unique", [pump, pump])
    refused("site_name must be unique", [based(pump, "n", "n"), based(radar, "n", "n")])
    refused("no site may be named 'depot'", [based(pump, "depot"), based(radar, "depot")])
    refused("radar: its sites must be those of pump", [pump, based(radar, "s", "n")])
    refused(
        "pump_x at c and pump at x_c would share", [based(pump, "c", "x_c"), based(radar, "c", "x_c", item_name="pump_x")]
    )


ELIGIBILITY = {
    "the example": (lambda: frames(SPEC), True),
    "a demand_rates row missing for one site": (lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:2]), False),
    "demand_rates missing a site of an LRU with another path": (
        lambda: frames(SPEC, demand_rates=pd.concat([example_sheet(SPEC, "demand_rates"), example_sheet(SPEC, "demand_rates").iloc[:1].assign(item_name="hydraulic_pump")])),
        True,
    ),
    "demand_rates for an LRU with another path only": (
        lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").assign(item_name="hydraulic_pump")),
        False,
    ),
    "no demand_rates": (lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:0]), False),
    "no demand_rates, every LRU with another path": (
        lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:0], items=example_sheet(SPEC, "items").assign(mtbr_hours=100.0)),
        True,
    ),
    "a demand_rates row without a rate": (
        lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").assign(demand_rate=[None, 1.0, 1.0])),
        False,
    ),
    "no fleet at the sites": (lambda: frames(SPEC, sites=blank(SPEC, "sites", "number_of_systems")), False),
    "no operating hours at one site": (
        lambda: frames(SPEC, sites=example_sheet(SPEC, "sites").assign(operating_hours_per_system=[6.0, None, 6.0])),
        False,
    ),
    "no operating hours, a calendar path": (
        lambda: frames(
            SPEC, sites=blank(SPEC, "sites", "operating_hours_per_system"), items=example_sheet(SPEC, "items").assign(mtbr_calendar_time=20.0)
        ),
        True,
    ),
    "one item": (lambda: frames(SPEC, items=example_sheet(SPEC, "items").iloc[2:]), False),
}


@pytest.mark.parametrize("case", ELIGIBILITY)
def test_the_model_can_run_exactly_when_its_tables_are_read(case):
    given, can_run = ELIGIBILITY[case][0](), ELIGIBILITY[case][1]

    try:
        read_frames(SPEC, given)
        read = True
    except TabularInputError:
        read = False

    assert eligibility(SPEC, given).can_run == read == can_run


def test_an_lru_without_a_path_is_named_with_the_sites_it_lacks():
    with_rows = eligibility(SPEC, frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[1:2]))
    assert with_rows.missing == ()
    (problem,) = with_rows.problems
    assert (problem.sheet, problem.row, problem.kind) == ("items", 2, "uncovered_demand_rate")
    assert problem.message.startswith(
        "sensor_pod: give its demand_rate on the demand_rates sheet for every site (it has none for north, east), or mtbr_hours + "
    )

    # with no rows at all it is missing data, as an incomplete path is in every model
    without = eligibility(SPEC, frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:0]))
    assert without.problems == ()
    (missing,) = without.missing
    assert (missing.sheet, missing.target, missing.rows) == ("items", "demand_rate", (2,))
    assert missing.alternatives[0] == ("demand_rates.demand_rate",)


@pytest.mark.parametrize(
    ("item", "demand_rates", "message"),
    [
        ({"mtbr_calendar_time": 1e-323, "mtbr_calendar_time_unit": "hour"}, [], "x at n: mtbr_calendar_time is zero"),
        ({}, [("x", "n", 1.0, "day"), ("x", "s", 1e307, "hour")], "x at s: its demand rate per day, from the direct path, comes out as inf"),
        ({"mtbr_hours": 1.0, "repair_turnaround_time": 1e-323, "repair_turnaround_time_unit": "hour"}, [], "x: repair_turnaround_time, in days, comes out as 0"),
        ({"mtbr_hours": 1e-10, "repair_turnaround_time": 1e300}, [], "x: its demand rates at the sites times"),
        ({"mtbr_hours": 1.0, "max_stock_level": 10, "unit_price": 1e308}, [], "x: cost_cap is left blank"),
    ],
)
def test_an_input_that_cannot_be_resolved_names_the_lru_and_the_site(item, demand_rates, message):
    raw = raw_input([{"item_name": "x"} | item, {"item_name": "other", "mtbr_hours": 60.0}], demand_rates)

    with pytest.raises(ValueError, match=f"^{message}"):
        resolve(raw)
