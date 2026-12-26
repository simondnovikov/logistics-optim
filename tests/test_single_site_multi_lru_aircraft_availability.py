import itertools
import math
import random
from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs
from pydantic import ValidationError

from logistics_optim.availability import decimal_expm1, decimal_log1p
from logistics_optim.eligibility import check_eligibility
from logistics_optim.models.single_site_multi_lru_aircraft_availability import (
    EXAMPLE,
    SPEC,
    AircraftAvailabilityInput,
    AircraftAvailabilityRawInput,
    Application,
    ApplicationRawInput,
    Item,
    ItemRawInput,
    ProductVariant,
    ProductVariantRawInput,
    analytic_shopping_list,
    basket_for_availability_targets,
    component_availability,
    component_tables,
    convexified_segments,
    installed_units,
    item_tables,
    log_availability_rate,
    log_component_availability,
    log_item_availability,
    postcheck,
    precompute,
    resolve,
    runs_in_decimal,
    shopping_list,
    table_rows,
    use_factors,
    work,
)
from logistics_optim.models.single_site_multi_lru_aircraft_availability.compute import (
    _log_mean,
)
from logistics_optim.models.single_site_multi_lru_aircraft_availability.plots import (
    plot_availability_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.models.single_site_single_lru import SingleSiteSingleLRUInput
from logistics_optim.models.single_site_single_lru import compute as model_1_compute
from logistics_optim.models.single_site_single_lru.compute import (
    backorder_table,
    decimal_context,
)


def one_product_variant(items: list[Item], aircraft: int, applications: list[Application] | None = None, **update) -> AircraftAvailabilityInput:
    return AircraftAvailabilityInput(
        items=items,
        product_variants=[ProductVariant(product_variant_name="only", number_of_systems=aircraft)],
        applications=applications
        or [Application(item_name=i.item_name, product_variant_name="only", quantity_per_system=1, application_share=1.0) for i in items],
        cost_cap=update.pop("cost_cap", 1e9),
    )


def ebo(item: Item, level: int) -> float:
    model_1 = SingleSiteSingleLRUInput(
        demand_rate=item.demand_rate,
        repair_turnaround_time=item.repair_turnaround_time,
        unit_price=item.unit_price,
        max_stock_level=level,
    )
    return backorder_table(model_1).loc[level, "expected_backorders"]


def product_formula(params: AircraftAvailabilityInput, stock: dict[str, int]) -> float:
    """Equations (2.2), (2.4) and (2.5) written out, aircraft by product variant."""
    factors = use_factors(params)
    installed = installed_units(params)
    sizes = {s.product_variant_name: s.number_of_systems for s in params.product_variants}
    availability = 1.0
    for item in params.items:
        backorders = ebo(item, stock[item.item_name])
        on = {a.product_variant_name: a for a in params.applications if a.item_name == item.item_name}
        q = 0.0
        for product_variant, size in sizes.items():
            if product_variant not in on:
                q += size
                continue
            a = on[product_variant]
            hole = factors[item.item_name, product_variant] * backorders / installed[item.item_name]
            carrying = a.application_share * size
            q += (size - carrying) + carrying * (1 - hole) ** a.quantity_per_system
        availability *= q / params.number_of_systems
    return availability


def stock_of(row: pd.Series) -> dict[str, int]:
    return {c.removeprefix("stock_level_"): int(v) for c, v in row.items() if c.startswith("stock_level_")}


@pytest.fixture
def params() -> AircraftAvailabilityInput:
    """Two product variants with different operating hours; a pump twice per
    aircraft, a pod on half of one product variant's aircraft (both removed per
    operating hour), a sensor on one product variant four times."""
    return AircraftAvailabilityInput(
        items=[
            Item(
                item_name="pump",
                demand_rate=1.0,
                repair_turnaround_time=6.0,
                unit_price=100.0,
                max_stock_level=20,
                demand_per_operating_hour=True,
            ),
            Item(
                item_name="pod",
                demand_rate=0.4,
                repair_turnaround_time=10.0,
                unit_price=300.0,
                max_stock_level=15,
                demand_per_operating_hour=True,
            ),
            Item(item_name="sensor", demand_rate=2.0, repair_turnaround_time=4.0, unit_price=40.0, max_stock_level=25),
        ],
        product_variants=[
            ProductVariant(product_variant_name="a", number_of_systems=12, operating_hours_per_system=2.0),
            ProductVariant(product_variant_name="b", number_of_systems=8, operating_hours_per_system=1.0),
        ],
        applications=[
            Application(item_name="pump", product_variant_name="a", quantity_per_system=2, application_share=1.0),
            Application(item_name="pump", product_variant_name="b", quantity_per_system=2, application_share=1.0),
            Application(item_name="pod", product_variant_name="a", quantity_per_system=1, application_share=0.5),
            Application(item_name="sensor", product_variant_name="b", quantity_per_system=4, application_share=1.0),
        ],
        cost_cap=5000.0,
    )


def test_component_availability_is_sherbrookes_formula_with_one_product_variant():
    # quantity_per_system Z, every aircraft, no use factor: (1 - EBO / (N Z))^Z
    for backorders, aircraft, quantity_per_system in [(3.0, 20, 1), (5.5, 10, 2), (0.25, 40, 4)]:
        expected = (1 - backorders / (aircraft * quantity_per_system)) ** quantity_per_system
        assert component_availability(backorders, aircraft * quantity_per_system, quantity_per_system) == pytest.approx(expected, rel=1e-15)


def test_component_availability_counts_aircraft_without_the_item_as_up():
    # 60% of the aircraft carry 3 units and 40% none: 18 units on 10 aircraft
    hole = 0.15
    aircraft = [3] * 6 + [0] * 4
    up = sum((1 - hole) ** units for units in aircraft) / len(aircraft)
    assert component_availability(hole * 18, 18, quantity_per_system=3, application_share=0.6) == pytest.approx(up, rel=1e-15)


@pytest.mark.parametrize("quantity_per_system", [1, 7, 10**15, 10**17, 10**60])
def test_a_large_quantity_per_system_keeps_the_share_of_empty_slots(quantity_per_system):
    # one aircraft carrying quantity_per_system units: (1 - EBO / quantity_per_system) **
    # quantity_per_system, computed directly in 200 digits
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=4)]
    params = one_product_variant(items, 1, [Application(item_name="a", product_variant_name="only", quantity_per_system=quantity_per_system, application_share=1.0)])
    for raised in (False, True):
        table = analytic_shopping_list(params, raised_precision=raised)
        with localcontext() as context:
            context.prec = 200
            expected = [float((1 - Decimal(ebo(items[0], level)) / quantity_per_system) ** quantity_per_system) for level in table["stock_level_a"]]
        assert list(table["availability"]) == pytest.approx(expected, rel=1e-9)


def test_a_nan_share_of_empty_slots_is_nan_at_raised_precision_whatever_the_quantity_per_system():
    with localcontext(decimal_context()):
        assert decimal_log1p(Decimal("NaN")).is_nan() and decimal_expm1(Decimal("NaN")).is_nan()
        for quantity_per_system in (1, 2, 10**60):
            for share in (Decimal(1), Decimal("0.5")):
                assert log_component_availability(Decimal("NaN"), Decimal(1), quantity_per_system, share, Decimal(1)).is_nan()


@pytest.mark.parametrize("value", ["1e-60", "-3e-30", "1e-17", "0.0099", "-0.0099", "0.01", "-0.01", "0.3", "0"])
def test_the_decimal_series_keep_their_digits_near_0(value):
    z = Decimal(value)
    with localcontext() as context:
        context.prec = 200
        log1p, expm1 = (1 + z).ln(), z.exp() - 1
    with localcontext(decimal_context()):
        for got, exact in ((decimal_log1p(z), log1p), (decimal_expm1(z), expm1)):
            assert got == exact == 0 if z == 0 else abs((got - exact) / exact) < Decimal("1e-48")


def test_the_log_of_an_average_over_product_variants_keeps_its_digits_near_1_and_near_0():
    # the item once on every aircraft of two product variants: the mean of their equal
    # availabilities, 1 - x
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=4)]
    params = AircraftAvailabilityInput(
        items=items,
        product_variants=[ProductVariant(product_variant_name="s", number_of_systems=3), ProductVariant(product_variant_name="t", number_of_systems=1)],
        applications=[Application(item_name="a", product_variant_name=name, quantity_per_system=1, application_share=1.0) for name in "st"],
        cost_cap=10.0,
    )
    for backorders in (1e-20, 1.0, 4.0 - 1e-12):
        x = Fraction(backorders) / 4
        exact = math.log1p(-float(x)) if backorders < 1 else math.log(float(1 - x))
        (log,) = log_item_availability(params, {"a": backorders}).values()
        assert log == pytest.approx(exact, rel=1e-12)


@pytest.mark.parametrize(("quantity_per_system", "aircraft", "named"), [(10**309, 1, "a on only: quantity_per_system 1e+309"), (10**300, 10**9, "a: 1e+309 installed units")])
def test_a_quantity_per_system_or_installed_units_beyond_the_largest_double_run_at_raised_precision(quantity_per_system, aircraft, named):
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=4)]
    params = one_product_variant(items, aircraft, [Application(item_name="a", product_variant_name="only", quantity_per_system=quantity_per_system, application_share=1.0)])
    assert runs_in_decimal(params)
    with pytest.raises(ValueError, match="beyond the largest double"):
        installed_units(params)

    checks = precompute(None, params)
    (warning,) = [c for c in checks if c.level == "warning"]
    assert named in warning.finding and "computed at raised precision" in warning.decision
    table = analytic_shopping_list(params)
    pd.testing.assert_frame_equal(table, analytic_shopping_list(params, raised_precision=True))
    # (1 - EBO / (quantity_per_system N)) ** quantity_per_system on each of N aircraft: exp(-EBO /
    # N) to far below a double's precision
    expected = [math.exp(-ebo(items[0], level) / aircraft) for level in table["stock_level_a"]]
    assert list(table["availability"].astype(float)) == pytest.approx(expected, rel=1e-12)
    assert work(params) == work(params, raised_precision=True)


def test_a_fleet_beyond_the_largest_double_names_the_installed_units_not_the_quantity_per_system():
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=4)]
    params = one_product_variant(items, 10**400)
    assert runs_in_decimal(params)
    (warning,) = [c for c in precompute(None, params) if c.level == "warning"]
    assert "a: 1e+400 installed units" in warning.finding and "quantity_per_system" not in warning.finding.split(":", 1)[1]


@pytest.mark.parametrize(
    ("aircraft", "applications"),
    [
        # 1e100 installed units on a fleet past the largest double
        ({"only": 10**400}, [("only", 1e-300)]),
        # a product variant past the largest double that the item is not on
        ({"small": 5, "big": 10**400}, [("small", 1.0)]),
    ],
    ids=["small share of a huge fleet", "huge product variant without the item"],
)
def test_a_product_variant_beyond_the_largest_double_runs_at_raised_precision(aircraft, applications):
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=4)]
    params = AircraftAvailabilityInput(
        items=items,
        product_variants=[ProductVariant(product_variant_name=name, number_of_systems=n) for name, n in aircraft.items()],
        applications=[Application(item_name="a", product_variant_name=name, quantity_per_system=1, application_share=b) for name, b in applications],
        cost_cap=1e9,
    )
    assert runs_in_decimal(params)
    (warning,) = [c for c in precompute(None, params) if c.level == "warning"]
    assert "1e+400 aircraft" in warning.finding and "quantity_per_system" not in warning.finding.split(":", 1)[1]
    pd.testing.assert_frame_equal(analytic_shopping_list(params), analytic_shopping_list(params, raised_precision=True))


def test_a_share_of_slots_empty_below_the_smallest_normal_double_is_reported():
    # at stock level 17 the gain is about 10% off in doubles, though not yet 0
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=17)]
    params = one_product_variant(items, 1, [Application(item_name="a", product_variant_name="only", quantity_per_system=10**308, application_share=1.0)])
    table = analytic_shopping_list(params)
    assert not (table["sort_value"].iloc[1:] == 0).any()
    (warning,) = [c for c in postcheck(params, table) if "smallest normal double" in c.finding]
    assert warning.level == "warning" and warning.suggests_raised_precision and warning.item == "a"
    ordinary = one_product_variant(items, 1)
    assert not [c for c in postcheck(ordinary, analytic_shopping_list(ordinary)) if "smallest normal" in c.finding]


def test_an_item_whose_availability_rounds_to_0_at_every_stock_level_is_reported():
    # 1e17 expected backorders on 1e17 slots round to full in doubles at every level; slots fuller than that are refused
    items = [Item(item_name="a", demand_rate=1e17, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=3)]
    params = one_product_variant(items, 10**17)
    table = analytic_shopping_list(params)
    assert len(table) == 1 and table["availability"].iloc[0] == 0
    (warning,) = [c for c in postcheck(params, table) if "any stock level" in c.finding]
    assert warning.level == "warning" and warning.suggests_raised_precision
    raised = analytic_shopping_list(params, raised_precision=True)
    assert len(raised) == 4 and raised["availability"].iloc[-1] > 0
    assert not [c for c in postcheck(params, raised, raised_precision=True) if "any stock level" in c.finding]


def test_an_average_over_product_variants_below_the_smallest_double_keeps_its_logarithm():
    # 90% of a's slots empty on both product variants, quantity_per_system 330 and 2000: ln q is
    # about -761, past what exp holds in doubles
    items = [
        Item(item_name="a", demand_rate=0.9 * 11650, repair_turnaround_time=1.0, unit_price=1000.0, max_stock_level=120),
        Item(item_name="b", demand_rate=5.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=20),
    ]
    params = AircraftAvailabilityInput(
        items=items,
        product_variants=[ProductVariant(product_variant_name="A", number_of_systems=5), ProductVariant(product_variant_name="B", number_of_systems=5)],
        applications=[
            Application(item_name="a", product_variant_name="A", quantity_per_system=330, application_share=1.0),
            Application(item_name="a", product_variant_name="B", quantity_per_system=2000, application_share=1.0),
            Application(item_name="b", product_variant_name="A", quantity_per_system=1, application_share=1.0),
            Application(item_name="b", product_variant_name="B", quantity_per_system=1, application_share=1.0),
        ],
        cost_cap=30_000,
    )
    table = analytic_shopping_list(params)
    raised = analytic_shopping_list(params, raised_precision=True)
    assert table["log_availability"].iloc[0] == pytest.approx(float(raised["log_availability"].iloc[0]), rel=1e-12)
    assert table["log_availability"].iloc[0] < -745
    columns = ["item_purchased", "units_purchased", "stock_level_a", "stock_level_b"]
    pd.testing.assert_frame_equal(table[columns], raised[columns])
    assert not [c for c in precompute(None, params) if "no availability" in c.finding]


def test_the_decimal_average_over_product_variants_keeps_a_logarithm_beyond_decimal_exp():
    # logs near -5e19, where Decimal exp underflows: the mean of two equal-weight terms is the larger log - ln 2 + ...
    with localcontext(decimal_context()):
        half = Decimal("0.5")
        log_mean = _log_mean(Decimal(0), [half, half], [Decimal("-4.6e19"), Decimal("-5e19")], True)
        assert log_mean == Decimal("-4.6e19") + half.ln()
        assert _log_mean(Decimal(0), [half, half], [Decimal("-Infinity"), Decimal("-Infinity")], True) == Decimal("-Infinity")


def test_a_gain_that_rounds_to_0_is_reported():
    # with 1e308 installed units the share of slots empty underflows in doubles; the gain is exactly 0 from step 18
    items = [Item(item_name="a", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=30)]
    params = one_product_variant(items, 1, [Application(item_name="a", product_variant_name="only", quantity_per_system=10**308, application_share=1.0)])
    table = analytic_shopping_list(params)
    assert (table["sort_value"].iloc[1:] == 0).any()
    (warning,) = [c for c in postcheck(params, table) if "exactly 0" in c.finding]
    assert warning.level == "warning" and warning.suggests_raised_precision
    raised = analytic_shopping_list(params, raised_precision=True)
    assert not (raised["sort_value"].iloc[1:] == 0).any()
    assert not [c for c in postcheck(params, raised, raised_precision=True) if "exactly 0" in c.finding]


def test_item_availability_with_one_product_variant_and_quantity_per_system_1_is_one_minus_ebo_over_n():
    items = [Item(item_name=f"i{k}", demand_rate=0.5 + k, repair_turnaround_time=2.0, unit_price=1.0, max_stock_level=5) for k in range(3)]
    params = one_product_variant(items, 25)
    backorders = {"i0": 0.7, "i1": 2.0, "i2": 4.5}

    log_q = log_item_availability(params, backorders)

    assert log_q == pytest.approx({name: math.log1p(-value / 25) for name, value in backorders.items()}, rel=1e-15)
    assert log_availability_rate(log_q.values()) == pytest.approx(sum(math.log1p(-v / 25) for v in backorders.values()))


def test_use_factors_spread_the_backorders_over_the_installed_units(params):
    factors = use_factors(params)
    installed = installed_units(params)
    sizes = {s.product_variant_name: s.number_of_systems for s in params.product_variants}

    # the pump: 24 units on a (2 h a day), 16 on b (1 h a day); average 1.6 h
    assert installed["pump"] == 40
    assert factors["pump", "a"] == pytest.approx(2.0 / 1.6)
    assert factors["pump", "b"] == pytest.approx(1.0 / 1.6)
    # on one product variant only, whatever its quantity_per_system and share, the factor is 1
    assert factors["pod", "a"] == pytest.approx(1.0)
    assert factors["sensor", "b"] == pytest.approx(1.0)
    # the expected holes over the product variants add up to the item's backorders
    for item in params.items:
        on = [a for a in params.applications if a.item_name == item.item_name]
        slots = sum(a.quantity_per_system * a.application_share * sizes[a.product_variant_name] * factors[item.item_name, a.product_variant_name] for a in on)
        assert slots == pytest.approx(installed[item.item_name])


def test_use_factors_are_1_without_operating_hours(params):
    flat = AircraftAvailabilityInput.model_validate(
        params.model_dump()
        | {
            "items": [item.model_dump() | {"demand_per_operating_hour": False} for item in params.items],
            "product_variants": [s.model_dump() | {"operating_hours_per_system": None} for s in params.product_variants],
        }
    )
    assert set(use_factors(flat).values()) == {1.0}


def test_use_factors_follow_operating_hours_only_for_items_removed_per_operating_hour():
    items = [
        Item(item_name=name, demand_rate=1.0, repair_turnaround_time=5.0, unit_price=10.0, max_stock_level=10, demand_per_operating_hour=hourly)
        for name, hourly in [("radar", True), ("battery", False)]
    ]
    busy_and_calm = [
        ProductVariant(product_variant_name="busy", number_of_systems=10, operating_hours_per_system=3.0),
        ProductVariant(product_variant_name="calm", number_of_systems=10, operating_hours_per_system=1.0),
    ]
    applications = [
        Application(item_name=item.item_name, product_variant_name=product_variant.product_variant_name, quantity_per_system=2, application_share=1.0)
        for item in items
        for product_variant in busy_and_calm
    ]
    params = AircraftAvailabilityInput(items=items, product_variants=busy_and_calm, applications=applications, cost_cap=100.0)

    factors = use_factors(params)

    # the radar's backorders fall on the busy aircraft three times as often; the battery's on both alike
    assert (factors["radar", "busy"], factors["radar", "calm"]) == pytest.approx((1.5, 0.5))
    assert factors["battery", "busy"] == factors["battery", "calm"] == 1.0
    log_q = log_item_availability(params, {"radar": 4.0, "battery": 4.0})
    assert math.exp(log_q["radar"]) == pytest.approx(0.5 * (1 - 1.5 * 4 / 40) ** 2 + 0.5 * (1 - 0.5 * 4 / 40) ** 2)
    assert math.exp(log_q["battery"]) == pytest.approx((1 - 4 / 40) ** 2)


def test_resolve_marks_only_the_operating_hour_paths_as_demand_per_operating_hour():
    params = resolve(EXAMPLE)
    hourly = {item.item_name: item.demand_per_operating_hour for item in params.items}
    # radar: mtbr_hours; hydraulic_pump: removals_per_1000_hours; cargo_door_actuator: demand_rate; satcom_terminal: calendar
    assert hourly == {"radar": True, "hydraulic_pump": True, "cargo_door_actuator": False, "satcom_terminal": False}
    factors = use_factors(params)
    assert factors["cargo_door_actuator", "passenger"] == factors["cargo_door_actuator", "freighter"] == 1.0
    assert factors["radar", "passenger"] != 1.0



def two_product_variants(*sizes_and_hours: tuple[int, float], demand_rate: float = 1.0) -> AircraftAvailabilityInput:
    items = [
        Item(item_name="a", demand_rate=demand_rate, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=20, demand_per_operating_hour=True),
        Item(item_name="b", demand_rate=demand_rate, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=20),
    ]
    product_variants = [
        ProductVariant(product_variant_name=name, number_of_systems=size, operating_hours_per_system=hours)
        for name, (size, hours) in zip("st", sizes_and_hours, strict=True)
    ]
    applications = [
        Application(item_name=item.item_name, product_variant_name=product_variant.product_variant_name, quantity_per_system=1, application_share=1.0)
        for item in items
        for product_variant in product_variants
    ]
    return AircraftAvailabilityInput(items=items, product_variants=product_variants, applications=applications, cost_cap=10.0)


@pytest.mark.parametrize(
    ("sizes_and_hours", "demand_rate"),
    [
        # the hours operated add up past the largest double
        (((1000, 1e306), (10, 1.0)), 1.0),
        # the hours stay finite, but one aircraft's times the installed units does not
        (((1, 1e306), (1000, 1.0)), 0.01),
    ],
)
def test_use_factors_of_hours_beyond_the_range_of_doubles_are_computed(sizes_and_hours, demand_rate):
    params = two_product_variants(*sizes_and_hours, demand_rate=demand_rate)
    weights = [Fraction(size) for size, _ in sizes_and_hours]
    hours = [Fraction(h) for _, h in sizes_and_hours]
    total = sum(w * h for w, h in zip(weights, hours))

    factors = use_factors(params)

    for name, h in zip("st", hours):
        assert factors["a", name] == pytest.approx(float(h * sum(weights) / total), rel=1e-15)
        assert factors["b", name] == 1.0
    table = analytic_shopping_list(params)
    assert table["availability"].iloc[0] > 0
    for _, row in table.iterrows():
        assert row["availability"] == pytest.approx(product_formula(params, stock_of(row)), rel=1e-12)


def beyond_double_range() -> list[AircraftAvailabilityInput]:
    # a factor of 2e-400 on the product variant that barely operates, and one of 1e309 on an
    # aircraft that carries the item on a 5e-324 share of it
    below = two_product_variants((1, 1e-200), (1, 1e200), demand_rate=0.01)
    above = AircraftAvailabilityInput(
        items=[
            Item(item_name="a", demand_rate=1e-150, repair_turnaround_time=1e-150, unit_price=1.0, max_stock_level=3, demand_per_operating_hour=True),
            Item(item_name="b", demand_rate=1.0, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=20),
        ],
        product_variants=[
            ProductVariant(product_variant_name="s", number_of_systems=1, operating_hours_per_system=1e308),
            ProductVariant(product_variant_name="t", number_of_systems=10**12, operating_hours_per_system=0.1),
        ],
        applications=[
            Application(item_name="a", product_variant_name="s", quantity_per_system=1, application_share=5e-324),
            Application(item_name="a", product_variant_name="t", quantity_per_system=1, application_share=1.0),
            Application(item_name="b", product_variant_name="t", quantity_per_system=1, application_share=1.0),
        ],
        cost_cap=10.0,
    )
    return [below, above]


@pytest.mark.parametrize("params", beyond_double_range(), ids=["2e-400", "1e309"])
def test_use_factors_beyond_the_range_of_doubles_run_at_raised_precision(params):
    exact = use_factors(params, in_decimal=True)
    with pytest.raises(ValueError, match="beyond the range of doubles"):
        use_factors(params)
    assert runs_in_decimal(params)

    checks = precompute(None, params)
    (warning,) = [c for c in checks if c.level == "warning"]
    assert "a on s" in warning.finding and "computed at raised precision" in warning.decision
    assert "Raised precision was requested." not in [c.finding for c in checks]
    table = analytic_shopping_list(params)
    pd.testing.assert_frame_equal(table, analytic_shopping_list(params, raised_precision=True))
    assert not [c for c in postcheck(params, table) if c.level == "warning"]
    assert work(params) == work(params, raised_precision=True)
    # the record states the factors as computed, not rounded to doubles
    (use,) = [c for c in checks if "use factors, equation 2.3" in c.decision]
    assert f"to {max(exact.values()).normalize():.6g}" in use.decision


@pytest.mark.parametrize("params", beyond_double_range(), ids=["2e-400", "1e309"])
def test_the_component_pipeline_needs_raised_precision_tables_where_the_use_factors_do(params):
    with pytest.raises(ValueError, match=r"item_tables\(params, raised_precision=True\)"):
        component_tables(params, item_tables(params))
    tables = component_tables(params, item_tables(params, raised_precision=True))
    pd.testing.assert_frame_equal(shopping_list(tables, params.cost_cap), analytic_shopping_list(params))


def test_an_item_with_any_operating_hour_path_has_use_factors_whichever_path_gives_its_rate():
    by_hour = resolve(EXAMPLE)
    rate = next(i for i in by_hour.items if i.item_name == "hydraulic_pump").demand_rate
    items = [
        item.model_copy(update={"demand_rate": rate, "demand_rate_time_unit": "day"})
        if item.item_name == "hydraulic_pump"
        else item
        for item in EXAMPLE.items
    ]
    both = AircraftAvailabilityRawInput.model_validate(EXAMPLE.model_dump() | {"items": [i.model_dump() for i in items]})
    params = resolve(both)

    # the direct path comes first and gives the rate, but removals_per_1000_hours is complete too
    pump = next(i for i in params.items if i.item_name == "hydraulic_pump")
    assert pump.demand_rate == pytest.approx(rate) and pump.demand_per_operating_hour
    assert use_factors(params) == pytest.approx(use_factors(by_hour))
    records = [c for c in precompute(both, params) if c.item == "hydraulic_pump" and "per operating hour" in c.finding]
    assert len(records) == 1 and records[0].level == "info" and "use factors" in records[0].decision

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
    costs = {item.item_name: item.unit_price for item in params.items}

    for step in range(1, len(table)):
        row, before = table.loc[step], table.loc[step - 1]
        spent = costs[row["item_purchased"]] * row["units_purchased"]
        # equation (3.3): A_new = A_old exp(S C), over a group's units
        assert row["availability"] == pytest.approx(before["availability"] * math.exp(row["sort_value"] * spent), rel=1e-12)


def grouping_params() -> AircraftAvailabilityInput:
    """A sensor four times on half the aircraft, its pipeline near its slots:
    its first units barely help, the later ones more (Appendix C's case)."""
    return one_product_variant(
        [
            Item(item_name="sensor", demand_rate=1.9, repair_turnaround_time=5.0, unit_price=50.0, max_stock_level=14),
            Item(item_name="pump", demand_rate=0.8, repair_turnaround_time=4.0, unit_price=120.0, max_stock_level=9),
            Item(item_name="valve", demand_rate=1.5, repair_turnaround_time=2.0, unit_price=30.0, max_stock_level=10),
        ],
        5,
        [
            Application(item_name="sensor", product_variant_name="only", quantity_per_system=4, application_share=0.5),
            Application(item_name="pump", product_variant_name="only", quantity_per_system=1, application_share=1.0),
            Application(item_name="valve", product_variant_name="only", quantity_per_system=2, application_share=1.0),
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
    costs = [item.unit_price for item in params.items]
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
    log_q = tables["sensor"]["log_component_availability"]
    first = groups.index[0]
    low = table.loc[first - 1, "stock_level_sensor"]
    high = table.loc[first, "stock_level_sensor"]
    mean = (log_q[high] - log_q[low]) / (high - low)
    assert log_q[low + 1] - log_q[low] < mean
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


def test_zero_availability_at_the_start_is_bought_out_first():
    # 10 units in the pipeline and 10 installed: every aircraft waits for one
    items = [
        Item(item_name="full", demand_rate=1.0, repair_turnaround_time=10.0, unit_price=1000.0, max_stock_level=20),
        Item(item_name="cheap", demand_rate=1.0, repair_turnaround_time=2.0, unit_price=1.0, max_stock_level=10),
    ]
    params = one_product_variant(items, 10)
    table = analytic_shopping_list(params)

    assert table.loc[0, "availability"] == 0.0
    assert table.loc[1, "item_purchased"] == "full" and table.loc[1, "sort_value"] == math.inf
    warnings = [c for c in precompute(None, params) if c.level == "warning"]
    assert [c.item for c in warnings] == ["full"] and "no availability at its existing quantity" in warnings[0].finding
    for _, row in table.iterrows():
        assert row["availability"] == pytest.approx(product_formula(params, stock_of(row)), rel=1e-12)


def test_more_backorders_than_slots_is_refused_before_computing():
    items = [Item(item_name="worn", demand_rate=1.1, repair_turnaround_time=10.0, unit_price=10.0, max_stock_level=30)]
    params = one_product_variant(items, 10)

    with pytest.raises(ValueError, match="worn on only: at stock level 0, U \\* EBO / T = 1.1"):
        precompute(None, params)
    with pytest.raises(ValueError, match="worn on only"):
        analytic_shopping_list(params)

    # with two spares already owned, about 9.0 of the 10 installed units wait at most
    owned = params.model_copy(update={"items": [items[0].model_copy(update={"existing_quantity": 2})]})
    table = analytic_shopping_list(owned)
    assert table.loc[0, "stock_level_worn"] == 2 and table.loc[0, "cumulative_cost"] == 0


def test_a_hole_on_a_busier_product_variant_is_refused_there():
    # 9 units waiting of 10 installed, but the busier product variant's units operate 1.5 times the
    # average
    params = AircraftAvailabilityInput(
        items=[
            Item(
                item_name="pump",
                demand_rate=0.9,
                repair_turnaround_time=10.0,
                unit_price=10.0,
                max_stock_level=30,
                demand_per_operating_hour=True,
            )
        ],
        product_variants=[
            ProductVariant(product_variant_name="busy", number_of_systems=5, operating_hours_per_system=3.0),
            ProductVariant(product_variant_name="calm", number_of_systems=5, operating_hours_per_system=1.0),
        ],
        applications=[
            Application(item_name="pump", product_variant_name="busy", quantity_per_system=1, application_share=1.0),
            Application(item_name="pump", product_variant_name="calm", quantity_per_system=1, application_share=1.0),
        ],
        cost_cap=100.0,
    )
    with pytest.raises(ValueError, match="pump on busy") as error:
        precompute(None, params)
    assert "calm" not in str(error.value)


def test_existing_quantity_starts_the_list_and_is_not_paid_for(params):
    owned = params.model_copy(
        update={"items": [item.model_copy(update={"existing_quantity": 3}) for item in params.items]}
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


def test_the_list_leaves_no_residue_at_either_precision_and_one_found_suggests_the_other():
    # at the default horizons the running totals of doubles ended below zero
    items = [
        Item(item_name="a", demand_rate=6.0, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=148),
        Item(item_name="b", demand_rate=5.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=38),
    ]
    params = one_product_variant(items, 400, cost_cap=1e6)
    table = analytic_shopping_list(params)
    raised = analytic_shopping_list(params, raised_precision=True)
    assert [c.level for c in postcheck(params, table)] == ["info"]
    assert [c.level for c in postcheck(params, raised, raised_precision=True)] == ["info"]
    for column in ("expected_backorders", "log_availability"):
        assert table[column].tolist() == pytest.approx(raised[column].tolist(), rel=1e-13, abs=0), column

    table.loc[table.index[-1], "expected_backorders"] = -1e-15
    warnings = [c for c in postcheck(params, table) if c.level == "warning"]
    assert warnings and all(c.suggests_raised_precision for c in warnings)


def test_postcheck_finds_one_items_negative_backorders_when_the_total_stays_positive(monkeypatch):
    # a's table, recomputed by the postcheck, goes below zero at the end of its horizon (as the recursion in
    # doubles left it); b, never bought, keeps the total positive
    items = [
        Item(item_name="a", demand_rate=6.0, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=148),
        Item(item_name="b", demand_rate=30.0, repair_turnaround_time=10.0, unit_price=1e6, max_stock_level=0),
    ]
    params = one_product_variant(items, 400, cost_cap=1e6)
    table = analytic_shopping_list(params)
    assert table["expected_backorders"].min() > 0 and table["stock_level_a"].iloc[-1] == 148
    computed = model_1_compute.backorder_columns

    def with_residue(item, **keywords):
        result = computed(item, **keywords)
        if item.item_name == "a" and not keywords.get("raised_precision"):
            result["expected_backorders"][-1] = -1e-17
        return result

    monkeypatch.setattr(model_1_compute, "backorder_columns", with_residue)
    warnings = [c for c in postcheck(params, table) if c.level == "warning"]

    assert [c.item for c in warnings] == ["a"]
    assert "expected_backorders" in warnings[0].finding and warnings[0].suggests_raised_precision
    raised = analytic_shopping_list(params, raised_precision=True)
    assert not [c for c in postcheck(params, raised, raised_precision=True) if c.level == "warning"]


def test_precompute_warns_about_an_item_with_no_stock_to_buy(params):
    held = params.model_copy(
        update={"items": [params.items[0].model_copy(update={"existing_quantity": 20}), *params.items[1:]]}
    )
    warnings = [c for c in precompute(None, held) if c.level == "warning"]

    assert [c.item for c in warnings] == ["pump"] and "no stock to buy" in warnings[0].finding
    assert not [c for c in precompute(None, params) if c.level == "warning"]


def test_no_availability_and_no_stock_to_buy_says_nothing_is_bought():
    items = [Item(item_name="a", demand_rate=2.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=0)]
    params = one_product_variant(items, 2)
    (zero,) = [c for c in precompute(None, params) if "no availability" in c.finding]
    assert "on every row" in zero.finding and "bought first" not in zero.decision
    assert (analytic_shopping_list(params)["availability"] == 0).all()


def test_postcheck_reports_availability_out_of_range_and_falling(params):
    table = analytic_shopping_list(params)
    table.loc[3, "availability"] = 1.2
    findings = [c.finding for c in postcheck(params, table)]
    assert any("availability is outside its valid range" in f for f in findings)
    assert any("availability falls at 1 of" in f for f in findings)


def test_precompute_records_paths_precision_use_factors_and_arithmetic():
    params = resolve(EXAMPLE)
    checks = precompute(EXAMPLE, params)

    assert [c.item for c in checks[:4]] == ["radar", "hydraulic_pump", "cargo_door_actuator", "satcom_terminal"]
    assert "derived path: 0.366667 per day" in checks[0].decision
    assert "use factors" in checks[-2].decision and "double precision" in checks[-1].decision
    assert {c.level for c in checks} == {"info"}


def test_basket_is_the_cheapest_step_reaching_each_target(params):
    table = analytic_shopping_list(params)
    baskets = basket_for_availability_targets(table, [0.5, 0.9])

    for target, basket in baskets.iterrows():
        reaching = table[table["availability"] >= target]
        assert basket["step"] == reaching.index[0]
        assert basket["achieved_availability"] >= target
        assert table.loc[basket["step"] - 1, "availability"] < target
    with pytest.raises(ValueError, match="reaches an availability of 0.999999"):
        basket_for_availability_targets(table, [0.999999])


def test_table_rows_bounds_random_lists_at_both_precisions():
    rng = random.Random(8)
    for _ in range(60):
        product_variants = [ProductVariant(product_variant_name=f"s{k}", number_of_systems=rng.randint(2, 30)) for k in range(rng.randint(1, 3))]
        items = [
            Item(
                item_name=f"i{j}",
                demand_rate=10 ** rng.uniform(-2, 0),
                repair_turnaround_time=10 ** rng.uniform(-1, 1),
                unit_price=rng.choice([0.1, 1.0, 7.0, 1000.0]),
                max_stock_level=rng.randint(0, 30),
            )
            for j in range(rng.randint(1, 5))
        ]
        applications = [
            Application(item_name=i.item_name, product_variant_name=s.product_variant_name, quantity_per_system=rng.randint(1, 3), application_share=rng.choice([0.3, 1.0]))
            for i in items
            for s in product_variants
        ]
        params = AircraftAvailabilityInput(items=items, product_variants=product_variants, applications=applications, cost_cap=10 ** rng.uniform(-1, 3))
        try:
            precompute(None, params)
        except ValueError:
            continue
        for raised in (False, True):
            assert len(analytic_shopping_list(params, raised_precision=raised)) <= table_rows(params, raised_precision=raised)
        assert work(params) > 0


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


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_the_list_is_that_of_the_same_existing_quantity_and_paid_for(params, raised_precision):
    # pipelines of 6, 4 and 8.4; more of the pod is already owned than its mean
    stocks = {"pump": 6, "pod": 7, "sensor": 8}
    pump, pod, sensor = params.items
    items = [pump, pod.model_copy(update={"existing_quantity": 7}), sensor.model_copy(update={"repair_turnaround_time": 4.2})]
    off = params.model_copy(update={"items": items})
    on = off.model_copy(update={"items": [item.model_copy(update={"start_at_pipeline_mean": True}) for item in items]})
    cost = 6 * 100.0 + 8 * 40.0
    held = off.model_copy(
        update={
            "items": [item.model_copy(update={"existing_quantity": stocks[item.item_name]}) for item in items],
            "cost_cap": off.cost_cap - cost,
        }
    )

    table = analytic_shopping_list(on, raised_precision=raised_precision)

    expected = analytic_shopping_list(held, raised_precision=raised_precision)
    pd.testing.assert_frame_equal(
        table, expected.assign(cumulative_cost=expected["cumulative_cost"] + cost), check_exact=True
    )
    assert stock_of(table.iloc[0]) == stocks
    assert work(on, raised_precision=raised_precision) == work(held, raised_precision=raised_precision)


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> item tables, component
    availabilities and the shopping list -> outputs, written to real files
    for hand inspection."""
    params = resolve(EXAMPLE)
    checks = precompute(EXAMPLE, params)
    table = analytic_shopping_list(params)
    checks += postcheck(params, table)
    baskets = basket_for_availability_targets(table, [0.80, 0.90, 0.95])
    lowest = baskets.loc[0.80]
    assert all(lowest[f"stock_level_{item.item_name}"] > 0 for item in params.items)

    output_dir = write_end_to_end_outputs(
        "single_site_multi_lru_aircraft_availability",
        raw_input=pd.concat(
            [frame.assign(sheet=sheet) for sheet, frame in SPEC.tabular.to_frames(EXAMPLE).items()], ignore_index=True
        ),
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
