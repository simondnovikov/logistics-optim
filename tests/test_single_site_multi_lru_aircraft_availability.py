import itertools
import math
import random

import pandas as pd
import pytest
import single_site_multi_lru_aircraft_availability_cases as cases
from e2e_helpers import write_end_to_end_outputs
from single_site_multi_lru_aircraft_availability_cases import (
    ebo,
    one_product_variant,
    product_formula,
    stock_of,
)

from logistics_optim.models.single_site_multi_lru_aircraft_availability import (
    EXAMPLE,
    SPEC,
    AircraftAvailabilityInput,
    Application,
    Item,
    ProductVariant,
    analytic_shopping_list,
    basket_for_availability_targets,
    component_tables,
    convexified_segments,
    item_tables,
    postcheck,
    precompute,
    resolve,
    table_rows,
    work,
)
from logistics_optim.models.single_site_multi_lru_aircraft_availability.plots import (
    plot_availability_curve,
    plot_stock_levels_by_item,
)
from logistics_optim.models.single_site_single_lru import compute as model_1_compute

# not by an import: ruff takes the name for unused, and each test's parameter for a redefinition of it
params = cases.params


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
