import itertools
import math
import random

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.models.single_base_multi_lru_aircraft_availability import (
    EXAMPLE,
    AircraftAvailabilityInput,
    AircraftAvailabilityRawInput,
    Application,
    ApplicationRawInput,
    Item,
    ItemRawInput,
    Subtype,
    SubtypeRawInput,
    analytic_shopping_list,
    availability_rate,
    basket_for_availability_targets,
    component_availability,
    component_tables,
    convexified_segments,
    installed_units,
    item_availability,
    item_tables,
    postcheck,
    precompute,
    resolve,
    shopping_list,
    table_rows,
    use_factors,
    work,
)
from logistics_optim.models.single_base_multi_lru_aircraft_availability.plots import (
    plot_availability_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.models.single_base_single_lru import SingleBaseSingleLRUInput
from logistics_optim.models.single_base_single_lru.compute import backorder_table


def one_subtype(items: list[Item], aircraft: int, applications: list[Application] | None = None, **update) -> AircraftAvailabilityInput:
    return AircraftAvailabilityInput(
        items=items,
        subtypes=[Subtype(subtype_name="only", number_of_systems=aircraft)],
        applications=applications
        or [Application(item_name=i.item_name, subtype_name="only", qpa=1, application_share=1.0) for i in items],
        cost_cap=update.pop("cost_cap", 1e9),
    )


def ebo(item: Item, level: int) -> float:
    model_1 = SingleBaseSingleLRUInput(
        arrival_rate=item.arrival_rate,
        mean_repair_time=item.mean_repair_time,
        unit_cost=item.unit_cost,
        max_stock_level=level,
    )
    return backorder_table(model_1).loc[level, "expected_backorders"]


def product_formula(params: AircraftAvailabilityInput, stock: dict[str, int]) -> float:
    """Equations (2.2), (2.4) and (2.5) written out, aircraft by subtype."""
    factors = use_factors(params)
    installed = installed_units(params)
    sizes = {s.subtype_name: s.number_of_systems for s in params.subtypes}
    availability = 1.0
    for item in params.items:
        backorders = ebo(item, stock[item.item_name])
        on = {a.subtype_name: a for a in params.applications if a.item_name == item.item_name}
        q = 0.0
        for subtype, size in sizes.items():
            if subtype not in on:
                q += size
                continue
            a = on[subtype]
            hole = factors[item.item_name, subtype] * backorders / installed[item.item_name]
            carrying = a.application_share * size
            q += (size - carrying) + carrying * (1 - hole) ** a.qpa
        availability *= q / params.number_of_systems
    return availability


def stock_of(row: pd.Series) -> dict[str, int]:
    return {c.removeprefix("stock_level_"): int(v) for c, v in row.items() if c.startswith("stock_level_")}


@pytest.fixture
def params() -> AircraftAvailabilityInput:
    """Two subtypes flying different hours; a pump twice per aircraft, a pod on
    half of one subtype's aircraft, a sensor on one subtype four times."""
    return AircraftAvailabilityInput(
        items=[
            Item(item_name="pump", arrival_rate=1.0, mean_repair_time=6.0, unit_cost=100.0, max_stock_level=20),
            Item(item_name="pod", arrival_rate=0.4, mean_repair_time=10.0, unit_cost=300.0, max_stock_level=15),
            Item(item_name="sensor", arrival_rate=2.0, mean_repair_time=4.0, unit_cost=40.0, max_stock_level=25),
        ],
        subtypes=[
            Subtype(subtype_name="a", number_of_systems=12, utilization_per_system=2.0),
            Subtype(subtype_name="b", number_of_systems=8, utilization_per_system=1.0),
        ],
        applications=[
            Application(item_name="pump", subtype_name="a", qpa=2, application_share=1.0),
            Application(item_name="pump", subtype_name="b", qpa=2, application_share=1.0),
            Application(item_name="pod", subtype_name="a", qpa=1, application_share=0.5),
            Application(item_name="sensor", subtype_name="b", qpa=4, application_share=1.0),
        ],
        cost_cap=5000.0,
    )


def test_component_availability_is_sherbrookes_formula_with_one_subtype():
    # qpa Z, every aircraft, no use factor: (1 - EBO / (N Z))^Z
    for backorders, aircraft, qpa in [(3.0, 20, 1), (5.5, 10, 2), (0.25, 40, 4)]:
        expected = (1 - backorders / (aircraft * qpa)) ** qpa
        assert component_availability(backorders, aircraft * qpa, qpa) == pytest.approx(expected, rel=1e-15)


def test_component_availability_counts_aircraft_without_the_item_as_up():
    # p. 2-3: with a = 2 and b = .8, 80% of the aircraft carry 2 units and 20% none
    hole = 0.1
    aircraft = [2] * 8 + [0] * 2
    up = sum((1 - hole) ** units for units in aircraft) / len(aircraft)
    assert component_availability(hole * 16, 16, qpa=2, application_share=0.8) == pytest.approx(up, rel=1e-15)


def test_item_availability_with_one_subtype_and_qpa_1_is_one_minus_ebo_over_n():
    items = [Item(item_name=f"i{k}", arrival_rate=0.5 + k, mean_repair_time=2.0, unit_cost=1.0, max_stock_level=5) for k in range(3)]
    params = one_subtype(items, 25)
    backorders = {"i0": 0.7, "i1": 2.0, "i2": 4.5}

    q = item_availability(params, backorders)

    assert q == pytest.approx({name: 1 - value / 25 for name, value in backorders.items()}, rel=1e-15)
    assert availability_rate(q.values()) == pytest.approx(math.prod(1 - v / 25 for v in backorders.values()))


def test_use_factors_spread_the_backorders_over_the_installed_units(params):
    factors = use_factors(params)
    installed = installed_units(params)
    sizes = {s.subtype_name: s.number_of_systems for s in params.subtypes}

    # the pump: 24 units on a (2 h a day), 16 on b (1 h a day); average 1.6 h
    assert installed["pump"] == 40
    assert factors["pump", "a"] == pytest.approx(2.0 / 1.6)
    assert factors["pump", "b"] == pytest.approx(1.0 / 1.6)
    # on one subtype only, whatever its qpa and share, the factor is 1
    assert factors["pod", "a"] == pytest.approx(1.0)
    assert factors["sensor", "b"] == pytest.approx(1.0)
    # the expected holes over the subtypes add up to the item's backorders
    for item in params.items:
        on = [a for a in params.applications if a.item_name == item.item_name]
        slots = sum(a.qpa * a.application_share * sizes[a.subtype_name] * factors[item.item_name, a.subtype_name] for a in on)
        assert slots == pytest.approx(installed[item.item_name])


def test_use_factors_are_1_without_utilization(params):
    flat = params.model_copy(
        update={"subtypes": [s.model_copy(update={"utilization_per_system": None}) for s in params.subtypes]}
    )
    assert set(use_factors(flat).values()) == {1.0}


def test_every_row_is_the_product_formula_at_its_stock_levels(params):
    table = analytic_shopping_list(params)

    for _, row in table.iterrows():
        assert row["availability"] == pytest.approx(product_formula(params, stock_of(row)), rel=1e-12)
        assert row["expected_backorders"] == pytest.approx(
            sum(ebo(item, row[f"stock_level_{item.item_name}"]) for item in params.items), abs=1e-12
        )


def test_sort_values_fall_and_availability_rises(params):
    table = analytic_shopping_list(params)

    assert (table["sort_value"].diff().iloc[2:] <= 0).all()
    assert (table["availability"].diff().iloc[1:] > 0).all()
    assert (table["cumulative_cost"].diff().iloc[1:] > 0).all()


def test_sort_value_is_the_log_of_the_improvement_factor_per_dollar(params):
    table = analytic_shopping_list(params)
    costs = {item.item_name: item.unit_cost for item in params.items}

    for step in range(1, len(table)):
        row, before = table.loc[step], table.loc[step - 1]
        spent = costs[row["item_purchased"]] * row["units_purchased"]
        # equation (3.3): A_new = A_old exp(S C), over a group's units
        assert row["availability"] == pytest.approx(before["availability"] * math.exp(row["sort_value"] * spent), rel=1e-12)


def grouping_params() -> AircraftAvailabilityInput:
    """A sensor four times on half the aircraft, its pipeline near its slots:
    its first units barely help, the later ones more (Appendix C's case)."""
    return one_subtype(
        [
            Item(item_name="sensor", arrival_rate=1.9, mean_repair_time=5.0, unit_cost=50.0, max_stock_level=14),
            Item(item_name="pump", arrival_rate=0.8, mean_repair_time=4.0, unit_cost=120.0, max_stock_level=9),
            Item(item_name="valve", arrival_rate=1.5, mean_repair_time=2.0, unit_cost=30.0, max_stock_level=10),
        ],
        5,
        [
            Application(item_name="sensor", subtype_name="only", qpa=4, application_share=0.5),
            Application(item_name="pump", subtype_name="only", qpa=1, application_share=1.0),
            Application(item_name="valve", subtype_name="only", qpa=2, application_share=1.0),
        ],
    )


@pytest.mark.parametrize("build", [grouping_params, "params"])
def test_every_row_is_the_best_availability_for_its_cost(build, request):
    """Appendix C: no stock levels costing at most a row's cost reach a
    higher availability, by enumerating every combination."""
    params = request.getfixturevalue(build) if isinstance(build, str) else build()
    params = params.model_copy(update={"items": [i.model_copy(update={"max_stock_level": min(i.max_stock_level, 12)}) for i in params.items]})
    table = analytic_shopping_list(params)
    names = [item.item_name for item in params.items]
    costs = [item.unit_cost for item in params.items]
    every = []
    for levels in itertools.product(*(range(item.max_stock_level + 1) for item in params.items)):
        stock = dict(zip(names, levels))
        every.append((sum(c * s for c, s in zip(costs, levels)), product_formula(params, stock)))

    for _, row in table.iterrows():
        best = max(a for cost, a in every if cost <= row["cumulative_cost"] + 1e-9)
        assert row["availability"] == pytest.approx(best, rel=1e-12)


def test_units_whose_improvement_grows_are_bought_as_one_group():
    params = grouping_params()
    table = analytic_shopping_list(params)
    groups = table[table["units_purchased"] > 1]

    assert set(groups["item_purchased"]) == {"sensor"}
    # a single unit inside a group would have bought less availability than the group's mean
    tables = component_tables(params, item_tables(params))
    q = tables["sensor"]["component_availability"]
    first = groups.index[0]
    low = table.loc[first - 1, "stock_level_sensor"]
    high = table.loc[first, "stock_level_sensor"]
    mean = math.log(q[high] / q[low]) / (high - low)
    assert math.log(q[low + 1] / q[low]) < mean
    assert table.loc[first, "sort_value"] == pytest.approx(mean / 50.0)
    info = [c for c in postcheck(params, table) if "several units" in c.finding]
    assert len(info) == 1 and info[0].level == "info"


def test_convexified_segments_take_the_upper_concave_hull():
    # gains 0.1, 1.9, 0.5, 0.1: the first two units are one group of mean 1.0
    segments = convexified_segments([-3.0, -2.9, -1.0, -0.5, -0.4], start=5)

    assert [(low, high) for low, high, _ in segments] == [(5, 7), (7, 8), (8, 9)]
    assert [gain for _, _, gain in segments] == pytest.approx([2.0, 0.5, 0.1])


def test_convexified_segments_keep_equal_gains_apart():
    assert [(low, high) for low, high, _ in convexified_segments([0.0, 1.0, 2.0, 2.5], start=0)] == [(0, 1), (1, 2), (2, 3)]


def test_table_3_2_order_and_costs():
    """O'Malley Table 3-2 (p. 3-5): from 5 units of A and 1 of C on hand at
    availability .6666, the list buys A, B, C, B, D, A, at a cumulative
    cost of $30,398 after five entries (p. 3-5's text) and $31,996 after
    six. The source does not give the components' data; the tables here
    give each unit the table's printed availability gained per dollar as
    its sort value, up to a scale the table does not print (fitted so the
    availability column is met within its last digit)."""
    scale = 0.0025810514
    gained = {("A", 6): 388e-7, ("B", 1): 352e-7, ("C", 2): 312e-7, ("B", 2): 283e-7, ("D", 1): 154e-7, ("A", 7): 144e-7}
    costs = {"A": 1598.0, "B": 2300.0, "C": 10400.0, "D": 13800.0}
    on_hand = {"A": 5, "B": 0, "C": 1, "D": 0}
    start = {"A": 0.9, "B": 0.9, "C": 0.9, "D": 0.6666 / 0.9**3}
    tables = {}
    for name, cost in costs.items():
        q = [start[name]]
        level = on_hand[name]
        while (name, level + 1) in gained:
            level += 1
            q.append(q[-1] * math.exp(scale * gained[name, level] * cost))
        tables[name] = pd.DataFrame(
            {"item": name, "expected_backorders": 0.0, "component_availability": q, "unit_cost": cost},
            index=pd.RangeIndex(on_hand[name], on_hand[name] + len(q), name="stock_level"),
        )

    table = shopping_list(tables, cost_cap=1e6)

    assert table.loc[0, "availability"] == pytest.approx(0.6666)
    assert list(table["item_purchased"].iloc[1:]) == ["A", "B", "C", "B", "D", "A"]
    assert list(table["cumulative_cost"].iloc[1:]) == [1598, 3898, 14298, 16598, 30398, 31996]
    assert stock_of(table.loc[5]) == {"A": 6, "B": 2, "C": 2, "D": 1}
    printed = [0.6667, 0.6669, 0.6674, 0.6676, 0.6678, 0.6679]
    assert list(table["availability"].iloc[1:]) == pytest.approx(printed, abs=1e-4)


def test_zero_availability_at_the_start_is_bought_out_first():
    # 10 units in the pipeline and 10 installed: every aircraft waits for one
    items = [
        Item(item_name="full", arrival_rate=1.0, mean_repair_time=10.0, unit_cost=1000.0, max_stock_level=20),
        Item(item_name="cheap", arrival_rate=1.0, mean_repair_time=2.0, unit_cost=1.0, max_stock_level=10),
    ]
    params = one_subtype(items, 10)
    table = analytic_shopping_list(params)

    assert table.loc[0, "availability"] == 0.0
    assert table.loc[1, "item_purchased"] == "full" and table.loc[1, "sort_value"] == math.inf
    for _, row in table.iterrows():
        assert row["availability"] == pytest.approx(product_formula(params, stock_of(row)), rel=1e-12)


def test_more_backorders_than_slots_is_refused_before_computing():
    items = [Item(item_name="worn", arrival_rate=1.1, mean_repair_time=10.0, unit_cost=10.0, max_stock_level=30)]
    params = one_subtype(items, 10)

    with pytest.raises(ValueError, match="worn on only: at stock level 0, U \\* EBO / T = 1.1"):
        precompute(None, params)
    with pytest.raises(ValueError, match="worn on only"):
        analytic_shopping_list(params)

    # with two spares on hand, about 9.0 of the 10 installed units wait at most
    owned = params.model_copy(update={"items": [items[0].model_copy(update={"stock_on_hand": 2})]})
    table = analytic_shopping_list(owned)
    assert table.loc[0, "stock_level_worn"] == 2 and table.loc[0, "cumulative_cost"] == 0


def test_a_hole_on_a_busier_subtype_is_refused_there():
    # 9 units waiting of 10 installed, but the busier subtype's units fly 1.5 times the average
    params = AircraftAvailabilityInput(
        items=[Item(item_name="pump", arrival_rate=0.9, mean_repair_time=10.0, unit_cost=10.0, max_stock_level=30)],
        subtypes=[
            Subtype(subtype_name="busy", number_of_systems=5, utilization_per_system=3.0),
            Subtype(subtype_name="calm", number_of_systems=5, utilization_per_system=1.0),
        ],
        applications=[
            Application(item_name="pump", subtype_name="busy", qpa=1, application_share=1.0),
            Application(item_name="pump", subtype_name="calm", qpa=1, application_share=1.0),
        ],
        cost_cap=100.0,
    )
    with pytest.raises(ValueError, match="pump on busy") as error:
        precompute(None, params)
    assert "calm" not in str(error.value)


def test_stock_on_hand_starts_the_list_and_is_not_paid_for(params):
    owned = params.model_copy(
        update={"items": [item.model_copy(update={"stock_on_hand": 3}) for item in params.items]}
    )
    table = analytic_shopping_list(owned)

    assert stock_of(table.loc[0]) == {"pump": 3, "pod": 3, "sensor": 3}
    assert table.loc[0, "cumulative_cost"] == 0
    assert table.loc[0, "availability"] == pytest.approx(product_formula(params, stock_of(table.loc[0])), rel=1e-12)
    first = table.loc[1]
    assert first["cumulative_cost"] == first["units_purchased"] * {"pump": 100, "pod": 300, "sensor": 40}[first["item_purchased"]]


def test_the_list_stops_at_the_cost_cap(params):
    table = analytic_shopping_list(params.model_copy(update={"cost_cap": 1000.0}))

    assert table["cumulative_cost"].iloc[-1] >= 1000.0 > table["cumulative_cost"].iloc[-2]
    whole = analytic_shopping_list(params.model_copy(update={"cost_cap": 1e9}))
    assert stock_of(whole.iloc[-1]) == {"pump": 20, "pod": 15, "sensor": 25}


def test_raised_precision_agrees_with_doubles(params):
    doubles = analytic_shopping_list(params)
    raised = analytic_shopping_list(params, raised_precision=True)

    pd.testing.assert_frame_equal(raised, doubles, rtol=1e-10)
    assert {c.level for c in postcheck(params, raised, raised_precision=True)} == {"info"}


def test_rounding_residue_is_reported_with_raised_precision_as_the_remedy():
    # at the default horizons, the doubles' backorders end below zero
    items = [
        Item(item_name="a", arrival_rate=6.0, mean_repair_time=10.0, unit_cost=1.0, max_stock_level=148),
        Item(item_name="b", arrival_rate=5.0, mean_repair_time=1.0, unit_cost=1.0, max_stock_level=38),
    ]
    params = one_subtype(items, 400, cost_cap=1e6)
    table = analytic_shopping_list(params)
    warnings = [c for c in postcheck(params, table) if c.level == "warning"]
    assert warnings and all(c.suggests_raised_precision for c in warnings)

    raised = analytic_shopping_list(params, raised_precision=True)
    assert [c.level for c in postcheck(params, raised, raised_precision=True)] == ["info"]


def test_postcheck_reports_availability_out_of_range_and_falling(params):
    table = analytic_shopping_list(params)
    table.loc[3, "availability"] = 1.2
    findings = [c.finding for c in postcheck(params, table)]
    assert any("availability is outside its valid range" in f for f in findings)
    assert any("availability falls at 1 of" in f for f in findings)


def test_precompute_records_paths_precision_use_factors_and_arithmetic():
    params = resolve(EXAMPLE)
    checks = precompute(EXAMPLE, params)

    assert [c.item for c in checks[:4]] == ["radar", "hydraulic_pump", "seat_sequencer", "ecm_pod"]
    assert "derived path: 0.366667 per day" in checks[0].decision
    assert "use factors" in checks[-2].decision and "double precision" in checks[-1].decision
    assert {c.level for c in checks} == {"info"}


def test_basket_is_the_cheapest_step_reaching_each_target(params):
    table = analytic_shopping_list(params)
    baskets = basket_for_availability_targets(table, 20, [0.5, 0.9])

    for target, basket in baskets.iterrows():
        reaching = table[table["availability"] >= target]
        assert basket["step"] == reaching.index[0]
        assert basket["achieved_availability"] >= target
        assert table.loc[basket["step"] - 1, "availability"] < target
    with pytest.raises(ValueError, match="reaches an availability of 0.999999"):
        basket_for_availability_targets(table, 20, [0.999999])


def test_table_rows_bounds_random_lists_at_both_precisions():
    rng = random.Random(8)
    for _ in range(60):
        subtypes = [Subtype(subtype_name=f"s{k}", number_of_systems=rng.randint(2, 30)) for k in range(rng.randint(1, 3))]
        items = [
            Item(
                item_name=f"i{j}",
                arrival_rate=10 ** rng.uniform(-2, 0),
                mean_repair_time=10 ** rng.uniform(-1, 1),
                unit_cost=rng.choice([0.1, 1.0, 7.0, 1000.0]),
                max_stock_level=rng.randint(0, 30),
            )
            for j in range(rng.randint(1, 5))
        ]
        applications = [
            Application(item_name=i.item_name, subtype_name=s.subtype_name, qpa=rng.randint(1, 3), application_share=rng.choice([0.3, 1.0]))
            for i in items
            for s in subtypes
        ]
        params = AircraftAvailabilityInput(items=items, subtypes=subtypes, applications=applications, cost_cap=10 ** rng.uniform(-1, 3))
        try:
            precompute(None, params)
        except ValueError:
            continue
        for raised in (False, True):
            assert len(analytic_shopping_list(params, raised_precision=raised)) <= table_rows(params, raised_precision=raised)
        assert work(params) > 0


def test_final_input_rejects_inconsistent_sheets(params):
    values = params.model_dump()
    with pytest.raises(ValidationError, match="applied to at least one subtype"):
        AircraftAvailabilityInput(**values | {"applications": values["applications"][:3]})
    with pytest.raises(ValidationError, match="name an item and a subtype"):
        AircraftAvailabilityInput(**values | {"applications": [*values["applications"], {**values["applications"][0], "subtype_name": "c"}]})
    with pytest.raises(ValidationError, match="every subtype or for none"):
        AircraftAvailabilityInput(**values | {"subtypes": [values["subtypes"][0], {**values["subtypes"][1], "utilization_per_system": None}]})
    with pytest.raises(ValidationError, match="at most max_stock_level"):
        Item(item_name="x", arrival_rate=1.0, mean_repair_time=1.0, unit_cost=1.0, max_stock_level=2, stock_on_hand=3)


def raw(**update) -> AircraftAvailabilityRawInput:
    return EXAMPLE.model_copy(update=update)


def test_resolve_derives_each_items_rate_from_its_installed_units_and_their_hours():
    params = resolve(EXAMPLE)
    rates = {item.item_name: item.arrival_rate for item in params.items}

    # radar: once on all 40 aircraft, 30 flying 1.5 h a day and 10 flying 1 h: 55 h a day, one removal per 150 h
    assert rates["radar"] == pytest.approx(55 / 150)
    # pump: twice per aircraft, 110 h a day, 10 removals per 1,000 h
    assert rates["hydraulic_pump"] == pytest.approx(110 * 10 / 1000)
    assert rates["seat_sequencer"] == pytest.approx(0.1)
    # pod: on 15 aircraft, one removal per 2 months each
    assert rates["ecm_pod"] == pytest.approx(15 / (2 * 30.4375))
    assert params.items[3].mean_repair_time == pytest.approx(15.0)
    assert params.number_of_systems == EXAMPLE.number_of_systems == 40


def test_an_item_without_applications_is_installed_once_on_every_aircraft():
    params = resolve(raw(applications=[]))

    assert [(a.item_name, a.subtype_name, a.qpa, a.application_share) for a in params.applications][:2] == [
        ("radar", "single_seat", 1, 1.0),
        ("radar", "two_seat", 1, 1.0),
    ]
    assert len(params.applications) == 8


def test_defaults_fill_the_horizon_from_the_stock_on_hand_and_the_cost_cap_from_it():
    items = [item.model_copy(update={"stock_on_hand": 50}) if item.item_name == "radar" else item for item in EXAMPLE.items]
    params = resolve(raw(items=items, cost_cap=None))

    radar = params.items[0]
    assert radar.max_stock_level == 50 and radar.stock_on_hand == 50
    assert params.cost_cap == pytest.approx(sum((i.max_stock_level - i.stock_on_hand) * i.unit_cost for i in params.items))


@pytest.mark.parametrize(
    ("change", "kind"),
    [
        ({"subtypes": [SubtypeRawInput(subtype_name="a", number_of_systems=4)] * 2}, "repeated_subtype_name"),
        (
            {"subtypes": [SubtypeRawInput(subtype_name="a", number_of_systems=4, utilization_per_system=1.0), SubtypeRawInput(subtype_name="b", number_of_systems=4)]},
            "partial_utilization",
        ),
        ({"subtypes": [SubtypeRawInput(subtype_name="single_seat", number_of_systems=30)]}, "missing_subtype_utilization"),
        ({"applications": [ApplicationRawInput(item_name="radar", subtype_name="three_seat")]}, "unknown_application_name"),
        ({"applications": [ApplicationRawInput(item_name="radar", subtype_name="two_seat")] * 2}, "repeated_application"),
    ],
)
def test_raw_input_names_the_sheet_of_an_inconsistency(change, kind):
    data = EXAMPLE.model_dump() | {k: [v.model_dump() for v in value] for k, value in change.items()}
    with pytest.raises(ValidationError) as error:
        AircraftAvailabilityRawInput.model_validate(data)
    (problem,) = error.value.errors()
    assert problem["type"] == kind and problem["loc"] == (next(iter(change)),)


def test_raw_item_needs_one_arrival_rate_path():
    with pytest.raises(ValidationError, match="give arrival_rate, or mtbr_hours"):
        ItemRawInput(item_name="x", mean_repair_time=1.0, unit_cost=1.0)


def test_path_checks_warn_when_two_paths_disagree():
    items = [EXAMPLE.items[0].model_copy(update={"removals_per_1000_hours": 1000 / 150 * 1.05}), *EXAMPLE.items[1:]]
    checks = raw(items=items).path_checks()

    warnings = [c for c in checks if c.level == "warning"]
    assert [c.item for c in warnings] == ["radar"] and "removal_rate path" in warnings[0].finding


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> item tables, component
    availabilities and the shopping list -> outputs, written to real files
    for hand inspection."""
    params = resolve(EXAMPLE)
    checks = precompute(EXAMPLE, params)
    table = analytic_shopping_list(params)
    checks += postcheck(params, table)
    baskets = basket_for_availability_targets(table, params.number_of_systems, [0.80, 0.90, 0.95])
    lowest = baskets.loc[0.80]
    assert all(lowest[f"stock_level_{item.item_name}"] > 0 for item in params.items)

    output_dir = write_end_to_end_outputs(
        "single_base_multi_lru_aircraft_availability",
        raw_input=pd.DataFrame([item.model_dump() for item in EXAMPLE.items]),
        sheets={
            "shopping_list": table,
            "availability_targets": baskets,
            "checks": pd.DataFrame([vars(c) for c in checks]),
        },
        figures={
            "availability_curve": plot_availability_curve(table),
            "stock_levels_by_item": plot_stock_levels_by_item(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "availability_curve.png", "stock_levels_by_item.png"):
        assert (output_dir / name).exists()
