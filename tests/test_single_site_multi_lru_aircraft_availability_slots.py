"""Model 8: an item's availability from its installed units, and the use factors."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd
import pytest
import single_site_multi_lru_aircraft_availability_cases as cases
from single_site_multi_lru_aircraft_availability_cases import (
    ebo,
    one_product_variant,
    product_formula,
    stock_of,
)

from logistics_optim.availability import decimal_expm1, decimal_log1p
from logistics_optim.models.single_site_multi_lru_aircraft_availability import (
    EXAMPLE,
    AircraftAvailabilityInput,
    AircraftAvailabilityRawInput,
    Application,
    Item,
    ProductVariant,
    analytic_shopping_list,
    component_availability,
    component_tables,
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
    use_factors,
    work,
)
from logistics_optim.models.single_site_multi_lru_aircraft_availability.compute import (
    _log_mean,
)
from logistics_optim.models.single_site_single_lru.compute import decimal_context

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params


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
