"""Model 11: the raw input, what is refused, and when the model can be run."""

import math

import pandas as pd
import pytest
from depot_multi_site_multi_lru_multi_sru_cases import small
from pydantic import ValidationError
from sheets import blank, eligibility, example_sheet, frames, problems

from logistics_optim.eligibility import read_frames
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru import (
    SPEC,
    DemandRateRawInput,
    DepotMultiSiteMultiLRUMultiSRURawInput,
    ItemRawInput,
    LRUItem,
    SiteRawInput,
    SRURawInput,
    precompute,
    resolve,
)
from logistics_optim.models.depot_multi_site_single_lru import Site
from logistics_optim.tabular import TabularInputError

# --- the raw input ---


def raw_input(items: list[dict], srus: list[dict], demand_rates: list[tuple] = (), **update) -> DepotMultiSiteMultiLRUMultiSRURawInput:
    values = {
        "items": [ItemRawInput(**{"unit_price": 10.0, "repair_turnaround_time_sru_in_stock": 1.0} | item) for item in items],
        "sites": [
            SiteRawInput(site_name="n", number_of_systems=10, operating_hours_per_system=6.0),
            SiteRawInput(site_name="s", number_of_systems=4, operating_hours_per_system=21.0, operating_hours_time_unit="week"),
        ],
        "demand_rates": [DemandRateRawInput(item_name=i, site_name=b, demand_rate=r, demand_rate_time_unit=u) for i, b, r, u in demand_rates],
        "srus": [SRURawInput(**{"unit_price": 2.0, "repair_turnaround_time": 4.0} | sru) for sru in srus],
        "transit_time_site_to_depot": 12.0,
        "transit_time_site_to_depot_unit": "hour",
        "transit_time_depot_to_site": 1.0,
    }
    return DepotMultiSiteMultiLRUMultiSRURawInput(**values | update)


def sru(name: str, item: str, **columns) -> dict:
    """An SRU's row, by its whole LRU's rate unless the columns give a path."""
    given = {"demand_rate", "share_of_lru_removals"} & set(columns)
    return {"sru_name": name, "item_name": item} | ({} if given else {"share_of_lru_removals": 1.0}) | columns


# each LRU by one path: the fleets operate 60 and 12 hours a day
BY_PATH = {
    "direct": ({}, [("x", "n", 7.0, "week"), ("x", "s", 0.5, "day")], (1.0, 0.5)),
    "derived": ({"mtbr_hours": 120.0}, [], (0.5, 0.1)),
    "calendar": ({"mtbr_calendar_time": 4.0, "mtbr_calendar_time_unit": "week"}, [], (10 / 28, 4 / 28)),
    "removal_rate": ({"removals_per_1000_hours": 5.0}, [], (0.3, 0.06)),
}


@pytest.mark.parametrize("path", BY_PATH)
def test_each_path_gives_the_rate_at_every_site_and_its_srus_shares(path):
    columns, demand_rates, rates = BY_PATH[path]
    srus = [
        sru("a", "x", share_of_lru_removals=0.25),
        sru("b", "x", demand_rate=2.0, demand_rate_time_unit="week"),
        sru("c", "other"),
    ]
    raw = raw_input([{"item_name": "x"} | columns, {"item_name": "other", "mtbr_hours": 60.0}], srus, demand_rates)

    params = resolve(raw)

    x, other = params.items
    assert [site.demand_rate for site in x.sites] == pytest.approx(rates)
    assert [site.demand_rate for site in other.sites] == pytest.approx([1.0, 0.2])
    assert [s.demand_rate for s in x.srus] == pytest.approx([0.25 * sum(rates), 2 / 7])
    assert [s.demand_rate for s in other.srus] == pytest.approx([1.2])
    assert (params.transit_time_site_to_depot, params.transit_time_depot_to_site) == (0.5, 1.0)
    assert params.number_of_systems == 14
    # Model 5's default cost cap of the family alone, its LRU's horizon at its price
    pipeline = sum(rates) * (1.0 + 0.5 + 1.0) + 0.25 * sum(rates) * 4.0 + 2 / 7 * 4.0
    assert x.max_item_cost == 10.0 * math.ceil(pipeline + 10 * math.sqrt(pipeline) + 10)
    used = {check.item: check.decision for check in precompute(raw, params) if "demand rate" in check.finding}
    assert used["x, all sites"].startswith(f"It is taken from the {path} path: {sum(rates):g} per day")
    assert used["a of x"].startswith("It is taken from the share path")
    assert used["b of x"].startswith("It is taken from the direct path")


def test_the_first_complete_path_is_used_and_another_one_over_1_percent_away_warned_about():
    # the LRU's rate by two paths at each site, and an SRU's by its own rate and its share
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}],
        [sru("a", "x", demand_rate=0.5, share_of_lru_removals=0.5), sru("b", "x", share_of_lru_removals=1 / 6), sru("c", "other")],
        [("x", "n", 0.1, "day"), ("x", "s", 0.5, "day")],
    )

    params = resolve(raw)

    assert [site.demand_rate for site in params.items[0].sites] == pytest.approx([0.1, 0.5])
    assert params.items[0].srus[0].demand_rate == 0.5
    warnings = [(check.item, check.finding) for check in precompute(raw, params) if check.level == "warning"]
    assert [item for item, _ in warnings] == ["x at n", "x at s", "a of x"]
    assert warnings[2][1] == "The share path gives a demand rate of 0.3 per day, more than 1% away from the direct path's 0.5."
    # no warning where the other path is within 1%
    b = raw.srus[1].model_copy(update={"share_of_lru_removals": 0.5})
    close = raw.model_copy(update={"srus": [raw.srus[0].model_copy(update={"demand_rate": 0.301}), b, raw.srus[2]], "demand_rates": []})
    assert not [check for check in precompute(close, resolve(close)) if check.level == "warning"]


def test_a_familys_srus_whose_rates_miss_its_lrus_are_warned_about_under_its_name():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0}, {"item_name": "other", "mtbr_hours": 60.0}],
        [sru("a", "x", demand_rate=0.3), sru("b", "x", demand_rate=0.2), sru("c", "other")],
    )

    # x's rate is 0.6 a day, its SRUs' 0.5
    (warning,) = [check for check in precompute(raw, resolve(raw)) if check.level == "warning"]
    assert warning.item == "x"
    assert warning.finding.startswith("The SRUs' demand rates add up to 0.5 per day, more than 1% away from the sites' added up, 0.6")
    within = raw.model_copy(update={"srus": [raw.srus[0].model_copy(update={"demand_rate": 0.402}), *raw.srus[1:]]})
    assert not [check for check in precompute(within, resolve(within)) if check.level == "warning"]


def test_blank_costs_are_recorded():
    raw = raw_input(
        [{"item_name": "x", "mtbr_hours": 120.0, "max_item_cost": 500.0}, {"item_name": "other", "mtbr_hours": 60.0}],
        [sru("a", "x"), sru("c", "other")],
    )
    params = resolve(raw)

    (check,) = [check for check in precompute(raw, params) if check.finding.startswith("No max_item_cost")]
    assert (check.item, check.level) == ("other", "info")
    assert check.decision.endswith(f"other at {params.items[1].max_item_cost:,.15g}.")
    assert params.cost_cap == 500.0 + params.items[1].max_item_cost


def test_a_repeated_or_reserved_name_is_refused():
    items, sites, srus = example_sheet(SPEC, "items"), example_sheet(SPEC, "sites"), example_sheet(SPEC, "srus")
    assert problems(SPEC, frames(SPEC, items=items.assign(item_name="engine"))) == [
        ("items", None, None, "repeated_item_name", "item_name must differ between items; repeated: engine")
    ]
    assert problems(SPEC, frames(SPEC, sites=sites.assign(site_name=["north", "north", "east"]))) == [
        ("sites", None, None, "repeated_site_name", "site_name must differ between sites; repeated: north")
    ]
    assert [p[0:4:3] for p in problems(SPEC, frames(SPEC, sites=sites.assign(site_name=["north", "depot", "east"])))] == [
        ("sites", "reserved_site_name")
    ]
    # an SRU's name differs across every LRU's SRUs
    renamed = srus.assign(sru_name=["compressor", "turbine", "fuel_control", "compressor", "receiver"])
    assert problems(SPEC, frames(SPEC, srus=renamed)) == [
        ("srus", None, None, "repeated_sru_name", "sru_name must differ between SRUs; repeated: compressor")
    ]
    depot = srus.assign(sru_name=["compressor", "turbine", "fuel_control", "depot", "receiver"])
    assert [p[0:4:3] for p in problems(SPEC, frames(SPEC, srus=depot))] == [("srus", "reserved_sru_name")]
    based = srus.assign(sru_name=["compressor", "turbine", "fuel_control", "south", "receiver"])
    assert problems(SPEC, frames(SPEC, srus=based)) == [
        ("srus", None, None, "sru_named_as_site", "no SRU may have a site's name; shared: south")
    ]


def test_wrong_demand_rates_rows_are_refused_at_their_row():
    demand_rates = example_sheet(SPEC, "demand_rates")
    extra = pd.DataFrame(
        [
            {"item_name": "radar", "site_name": "south", "demand_rate": 1.0},
            {"item_name": "rader", "site_name": "south", "demand_rate": 1.0},
            {"item_name": "radar", "site_name": "west", "demand_rate": 1.0},
        ]
    )

    assert problems(SPEC, frames(SPEC, demand_rates=pd.concat([demand_rates, extra], ignore_index=True))) == [
        ("demand_rates", 3, None, "repeated_demand_rate", "radar at south has more than one row"),
        ("demand_rates", 4, "item_name", "unknown_demand_rates_name", "rader is not on the items sheet"),
        ("demand_rates", 5, "site_name", "unknown_demand_rates_name", "west is not on the sites sheet"),
    ]


def test_an_sru_of_no_lru_and_an_lru_with_no_sru_are_refused_at_their_rows():
    srus = example_sheet(SPEC, "srus")

    assert problems(SPEC, frames(SPEC, srus=srus.assign(item_name=["engine", "engine", "engine", "radar", "rader"]))) == [
        ("srus", 4, "item_name", "unknown_sru_item", "receiver: its item_name, rader, is not on the items sheet"),
    ]
    assert problems(SPEC, frames(SPEC, srus=srus.assign(item_name="engine"))) == [
        ("items", 1, None, "lru_without_srus", "radar: no row of the srus sheet names it; give each LRU at least one SRU"),
    ]


def test_names_that_give_two_stocks_one_column_are_refused():
    items = [{"item_name": "a", "mtbr_hours": 60.0}, {"item_name": "a_b", "mtbr_hours": 60.0}]
    sites = [SiteRawInput(site_name=name, number_of_systems=1, operating_hours_per_system=1.0) for name in ("c", "b_c")]

    with pytest.raises(ValidationError) as caught:
        raw_input(items, [sru("s", "a"), sru("t", "a_b")], sites=sites)
    (error,) = caught.value.errors()
    assert (error["loc"], error["type"]) == (("items", 1, "item_name"), "shared_stock_column")
    assert error["msg"].startswith("a_b at c and a at b_c would share the result's column stock_level_a_b_c")
    # an SRU's column with a site's, and with another SRU's
    with pytest.raises(ValidationError, match="a_b at c and a's SRU b_c would share"):
        raw_input(items, [sru("b_c", "a"), sru("t", "a_b")], sites=sites[:1])
    with pytest.raises(ValidationError, match="a_b's SRU t and a's SRU b_t would share"):
        raw_input(items, [sru("b_t", "a"), sru("t", "a_b")], sites=sites[:1])
    # an underscore alone is no clash
    assert raw_input(items, [sru("s", "a"), sru("t", "a_b")], sites=sites[:1]).items[1].item_name == "a_b"


def test_the_final_input_refuses_the_same_names():
    pump, radar = small().items

    def refused(match: str, items: list[LRUItem], **update) -> None:
        with pytest.raises(ValidationError, match=match):
            small(items=items, **update)

    def based(item: LRUItem, *names: str, **update) -> LRUItem:
        return item.model_copy(update={"sites": [Site(site_name=name, demand_rate=1.0) for name in names]} | update)

    def with_srus(item: LRUItem, *names: str) -> LRUItem:
        return item.model_copy(update={"srus": [item.srus[0].model_copy(update={"sru_name": name}) for name in names]})

    refused("item_name must be unique", [pump, pump.model_copy(update={"srus": radar.srus})])
    refused("site_name must be unique", [based(pump, "n", "n"), based(radar, "n", "n")])
    refused("no site may be named 'depot'", [based(pump, "depot"), based(radar, "depot")])
    refused("radar: its sites must be those of pump", [pump, based(radar, "s", "n")])
    refused("sru_name must be unique across the SRUs of every LRU", [pump, with_srus(radar, "valve")])
    refused("no SRU may be named 'depot'", [pump, with_srus(radar, "depot")])
    refused("radar: its SRU s has a site's name", [pump, with_srus(radar, "s")])
    refused("pump_x at c and pump at x_c would share", [based(pump, "c", "x_c"), based(radar, "c", "x_c", item_name="pump_x")])
    refused("radar: its cost cap, the least of cost_cap and its max_item_cost, over the price", [pump, radar.model_copy(update={"unit_price": 1e-308})])
    with pytest.raises(ValidationError, match="srus"):
        LRUItem.model_validate(radar.model_dump() | {"srus": []})


ELIGIBILITY = {
    "the example": (lambda: frames(SPEC), True),
    "a demand_rates row missing for one site": (lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:2]), False),
    "demand_rates missing a site of an LRU with another path": (
        lambda: frames(SPEC, demand_rates=pd.concat([example_sheet(SPEC, "demand_rates"), example_sheet(SPEC, "demand_rates").iloc[:1].assign(item_name="engine")])),
        True,
    ),
    "demand_rates for an LRU with another path only": (
        lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").assign(item_name="engine")),
        False,
    ),
    "no demand_rates": (lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:0]), False),
    "no demand_rates, every LRU with another path": (
        lambda: frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:0], items=example_sheet(SPEC, "items").assign(mtbr_hours=100.0)),
        True,
    ),
    "no fleet at the sites": (lambda: frames(SPEC, sites=blank(SPEC, "sites", "number_of_systems")), False),
    "no operating hours, the radar by its demand_rates rows only": (lambda: frames(SPEC, sites=blank(SPEC, "sites", "operating_hours_per_system")), False),
    "no operating hours, a calendar path": (
        lambda: frames(
            SPEC, sites=blank(SPEC, "sites", "operating_hours_per_system"), items=example_sheet(SPEC, "items").assign(mtbr_calendar_time=20.0)
        ),
        True,
    ),
    "an SRU without a rate": (lambda: frames(SPEC, srus=blank(SPEC, "srus", "demand_rate")), False),
    "an SRU of no LRU": (lambda: frames(SPEC, srus=example_sheet(SPEC, "srus").assign(item_name="nothing")), False),
    "no srus": (lambda: frames(SPEC, srus=example_sheet(SPEC, "srus").iloc[:0]), False),
    "one item": (lambda: frames(SPEC, items=example_sheet(SPEC, "items").iloc[1:], srus=example_sheet(SPEC, "srus").iloc[3:]), False),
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
    assert (problem.sheet, problem.row, problem.kind) == ("items", 1, "uncovered_demand_rate")
    assert problem.message.startswith(
        "radar: give its demand_rate on the demand_rates sheet for every site (it has none for north, east), or mtbr_hours + "
    )

    without = eligibility(SPEC, frames(SPEC, demand_rates=example_sheet(SPEC, "demand_rates").iloc[:0]))
    assert without.problems == ()
    (missing,) = without.missing
    assert (missing.sheet, missing.target, missing.rows) == ("items", "demand_rate", (1,))


@pytest.mark.parametrize(
    ("item", "srus", "demand_rates", "message"),
    [
        ({"mtbr_calendar_time": 1e-323, "mtbr_calendar_time_unit": "hour"}, [], [], "x at n: mtbr_calendar_time is zero"),
        ({}, [], [("x", "n", 1.0, "day"), ("x", "s", 1e307, "hour")], "x at s: its demand rate per day, from the direct path, comes out as inf"),
        ({"mtbr_hours": 1.0, "repair_turnaround_time_sru_in_stock": 1e308, "repair_turnaround_time_sru_in_stock_unit": "year"}, [], [], "x: repair_turnaround_time_sru_in_stock, in days, is not a finite"),
        ({"mtbr_hours": 1000.0}, [{"share_of_lru_removals": 1e-323}], [], "a of x: its demand rate per day, from the share path, comes out as 0"),
        ({"mtbr_hours": 1.0}, [{"repair_turnaround_time": 1e-323, "repair_turnaround_time_unit": "hour"}], [], "a of x: repair_turnaround_time, in days, comes out as 0"),
        ({"mtbr_hours": 1e-10, "repair_turnaround_time_sru_in_stock": 1e300}, [], [], "x: its demand rates times the transit and repair times"),
        ({"mtbr_hours": 1.0, "unit_price": 1e308}, [], [], "x: max_item_cost is left blank"),
        ({"mtbr_hours": 1.0, "unit_price": 1e306, "max_item_cost": 1.7e308}, [], [], "cost_cap is left blank"),
    ],
)
def test_an_input_that_cannot_be_resolved_names_the_lru_and_the_site_or_sru(item, srus, demand_rates, message):
    other = {"item_name": "other", "mtbr_hours": 60.0}
    if message.startswith("cost_cap"):
        other |= {"max_item_cost": 1.7e308}
    raw = raw_input([{"item_name": "x"} | item, other], [sru("a", "x", **(srus[0] if srus else {})), sru("c", "other")], demand_rates)

    with pytest.raises(ValueError, match=f"^{message}"):
        resolve(raw)
