import math
import random
import time
from collections.abc import Callable
from decimal import Decimal, localcontext
from functools import partial

import numpy as np
import pytest
from pydantic import BaseModel
from work_inputs_depot import (
    MODEL_10,
    MODEL_11,
    held,
    model_3,
    model_5,
    model_6,
    model_9,
    model_10,
    model_11,
)
from work_inputs_one_site import (
    MODEL_8,
    Variant,
    model_1,
    model_2,
    model_4,
    model_7,
    model_8,
)

from logistics_optim.availability import (
    decimal_fleet_systems_down_at,
    fleet_systems_at,
    fleet_systems_down_work,
)
from logistics_optim.models.depot_multi_site_multi_lru.schema import (
    LRUItem as Model10Item,
)
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru.schema import (
    LRUItem as Model11Item,
)
from logistics_optim.models.depot_multi_site_single_lru.compute import (
    negative_binomial_columns,
)
from logistics_optim.models.depot_multi_site_single_lru.schema import Site
from logistics_optim.models.depot_multi_site_single_lru_multi_sru.schema import (
    Site as Model5Site,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program.schema import (
    OperatingPeriod,
)
from logistics_optim.models.single_site_multi_lru.schema import LRUItem
from logistics_optim.models.single_site_multi_lru_aircraft_availability.schema import (
    Application,
    Item,
    ProductVariant,
)
from logistics_optim.models.single_site_single_lru_multi_sru.schema import SRU
from logistics_optim.pipeline_start import FIELD
from logistics_optim.precision import decimal_context
from logistics_optim.registry import get_model, list_models

# `work` is an upper bound: a run takes at most C_MAX seconds per unit of it on
# the development machine (where a unit, a row of Model 1's recursion, takes
# about UNIT, and runs stay under 4e-6 per unit), with a margin for timer noise and
# a loaded machine; faster machines stay further below
UNIT = 2.5e-6
C_MAX = 7e-6


VARIANTS: dict[str, Callable[[BaseModel], list[Variant]]] = {
    "single_site_single_lru": model_1,
    "single_site_multi_lru": model_2,
    "depot_multi_site_single_lru": model_3,
    "single_site_single_lru_multi_sru": model_4,
    "depot_multi_site_single_lru_multi_sru": model_5,
    "depot_multi_site_single_lru_lateral": model_6,
    "finite_fleet_repair_channels": model_7,
    MODEL_8: model_8,
    "depot_single_site_multi_lru_operating_program": model_9,
    MODEL_10: model_10,
    MODEL_11: model_11,
}


def random_input(name: str, p: BaseModel, rng: random.Random) -> BaseModel:
    """An input of `name` with prices, rates and times spread over orders of magnitude."""

    def spread(low: float, high: float) -> float:
        return 10 ** rng.uniform(low, high)

    def some_stock(most: int = 30) -> int:
        return rng.choice([0, 0, rng.randint(0, most)])

    if name == "single_site_single_lru":
        return p.model_copy(
            update={"demand_rate": spread(-2, 2), "repair_turnaround_time": spread(-1, 2), "max_stock_level": rng.randint(1, 10_000)}
        )
    if name == "single_site_multi_lru":
        items = [
            LRUItem(
                item_name=f"i{j}",
                demand_rate=spread(-2, 1),
                repair_turnaround_time=spread(-1, 2.5),
                unit_price=spread(0, 4),
                max_stock_level=(level := rng.randint(1, 2000)),
                existing_quantity=some_stock(min(level, 30)),
            )
            for j in range(rng.randint(2, 40))
        ]
        return p.model_copy(update={"items": items, "cost_cap": spread(1, 6)})
    if name == MODEL_8:
        product_variants = [
            ProductVariant(product_variant_name=f"s{k}", number_of_systems=rng.randint(1, 40), operating_hours_per_system=spread(-1, 1))
            for k in range(rng.randint(1, 4))
        ]
        items = [
            Item(
                item_name=f"i{j}",
                demand_rate=spread(-2, 1),
                repair_turnaround_time=spread(-1, 2),
                unit_price=spread(0, 4),
                max_stock_level=(level := rng.randint(1, 2000)),
                existing_quantity=some_stock(min(level, 30)),
            )
            for j in range(rng.randint(1, 30))
        ]
        applications = [
            Application(item_name=item.item_name, product_variant_name=kind.product_variant_name, quantity_per_system=rng.randint(1, 4), application_share=rng.choice([1.0, spread(-1, 0)]))
            for item in items
            for kind in product_variants
            if kind is product_variants[0] or rng.random() < 0.5
        ]
        return p.model_copy(update={"items": items, "product_variants": product_variants, "applications": applications, "cost_cap": spread(1, 6)})
    if name == "depot_multi_site_single_lru":
        sites = [Site(site_name=f"b{j}", demand_rate=spread(-2, 0.7)) for j in range(rng.randint(1, 12))]
        return p.model_copy(
            update={
                "sites": sites,
                "unit_price": spread(0, 3),
                "cost_cap": spread(1, 4),
                "repair_turnaround_time": spread(-1, 1.5),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    if name == MODEL_10:
        sites = [f"b{j}" for j in range(rng.randint(1, 6))]
        items = [
            held(
                Model10Item(
                    item_name=f"i{i}",
                    unit_price=spread(0, 3),
                    repair_turnaround_time=spread(-1, 1.5),
                    sites=[Site(site_name=site, demand_rate=spread(-2, 0.7)) for site in sites],
                    max_stock_level=rng.randint(0, 40),
                ),
                some_stock(),
                {site: some_stock() for site in sites},
            )
            for i in range(rng.randint(2, 8))
        ]
        return p.model_copy(
            update={
                "items": items,
                "cost_cap": spread(1, 4),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    if name == MODEL_11:
        sites = [f"b{j}" for j in range(rng.randint(1, 5))]
        items = [
            Model11Item(
                item_name=f"i{i}",
                unit_price=spread(0, 3),
                repair_turnaround_time_sru_in_stock=rng.choice([0.0, spread(-1, 1.5)]),
                sites=[Site(site_name=site, demand_rate=spread(-2, 0.7)) for site in sites],
                srus=[
                    SRU(sru_name=f"i{i}s{k}", demand_rate=spread(-2, 0.5), repair_turnaround_time=spread(-1, 2), unit_price=spread(-1, 3))
                    for k in range(rng.randint(1, 4))
                ],
                max_item_cost=spread(1, 4.5),
            )
            for i in range(rng.randint(2, 6))
        ]
        items = [
            held(item, some_stock(), {site: some_stock() for site in sites}, {sru.sru_name: some_stock() for sru in item.srus})
            for item in items
        ]
        return p.model_copy(
            update={
                "items": items,
                "cost_cap": spread(1, 4.5),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
            }
        )
    if name == "depot_single_site_multi_lru_operating_program":
        items = [
            p.items[0].model_copy(
                update={
                    "item_name": f"i{j}",
                    "unit_price": spread(0, 4),
                    "removals_per_operating_hour": spread(-4, -1),
                    "quantity_per_system": rng.choice([1, 1, 2, 4]),
                    "depot_repair_share": rng.random(),
                    "site_repair_turnaround_time": rng.randint(0, 10),
                    "order_and_shipping_time": rng.randint(0, 15),
                    "depot_repair_and_transit_time": rng.randint(0, 60),
                    "max_stock_level": rng.randint(0, 60),
                }
            )
            for j in range(rng.randint(1, 8))
        ]
        days = sorted(rng.sample(range(1, 40), rng.randint(0, 4)))
        program = [OperatingPeriod(from_day=day, operating_hours_per_day=spread(0, 3)) for day in [0, *days]]
        return p.model_copy(
            update={
                "items": items,
                "operating_program": program,
                "evaluation_day": rng.randint(0, 50),
                "number_of_systems": rng.randint(1, 100),
                "cost_cap": spread(1, 6),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    if name == "depot_multi_site_single_lru_lateral":
        sites = [Site(site_name=f"b{j}", demand_rate=spread(-2, 0.7)) for j in range(rng.randint(2, 12))]
        return p.model_copy(
            update={
                "sites": sites,
                "unit_price": spread(0, 3),
                "cost_cap": spread(1, 4),
                "repair_turnaround_time": spread(-1, 1.5),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": spread(-1, 1.5),
                "lateral_transit_time": rng.choice([0.0, spread(-1, 1)]),
            }
        )
    if name == "finite_fleet_repair_channels":
        return p.model_copy(
            update={
                "number_of_systems": rng.randint(1, 300),
                "demand_rate_per_system": spread(-3, 0),
                "share_to_site_repair": rng.choice([1.0, rng.uniform(0.01, 1)]),
                "share_site_repair_to_depot": rng.choice([0.0, 1.0, rng.uniform(0, 1)]),
                "site_mean_repair_time": spread(-1, 1.5),
                "depot_mean_repair_time": spread(-1, 2),
                "unit_price": spread(0, 4),
                "site_channel_cost": spread(0, 4),
                "depot_channel_cost": spread(0, 4),
                "max_stock_level": rng.randint(0, 100),
                "max_site_channels": rng.randint(1, 40),
                "max_depot_channels": rng.randint(1, 40),
            }
        )
    srus = [
        SRU(sru_name=f"s{j}", demand_rate=spread(-2, 0.5), repair_turnaround_time=spread(-1, 2.5), unit_price=spread(-1, 4))
        for j in range(rng.randint(1, 6))
    ]
    if name == "single_site_single_lru_multi_sru":
        return p.model_copy(
            update={
                "srus": srus,
                "unit_price": spread(0, 4),
                "repair_turnaround_time_sru_in_stock": spread(-1, 1.5),
                "cost_cap": spread(1, 5),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    sites = [
        Model5Site(site_name=f"b{j}", demand_rate=spread(-2, 0.7), unit_price=spread(0, 4))
        for j in range(rng.randint(1, 6))
    ]
    return p.model_copy(
        update={
            "srus": srus,
            "sites": sites,
            "depot_unit_price": spread(0, 4),
            "repair_turnaround_time_sru_in_stock": rng.choice([0.0, spread(-1, 1.5)]),
            "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
            "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
            "cost_cap": spread(1, 5),
        }
    )


# random inputs per model, each with at most this much work, so that they run fast
RANDOM_INPUTS = 15
RANDOM_WORK = 3e4
# several curves each, so that all but the smallest inputs are above that
RANDOM_WORK_OF = {MODEL_10: 2e5, MODEL_11: 1e6}


def random_variants(name: str, p: BaseModel) -> list[Variant]:
    spec = get_model(name)
    rng = random.Random(name)
    variants = []
    while len(variants) < RANDOM_INPUTS:
        params, raised = random_input(name, p, rng), rng.random() < 0.2
        try:
            spec.precompute(None, params, raised_precision=raised)
        except ValueError:
            continue
        if spec.work(params, raised_precision=raised) > RANDOM_WORK_OF.get(name, RANDOM_WORK):
            continue
        variants.append((f"random {len(variants)}", params, raised))
    return variants


def from_the_pipelines_means(params: BaseModel) -> BaseModel:
    """`params` with `start_at_pipeline_mean` on for every item."""
    on = {FIELD: True}
    if FIELD in type(params).model_fields:
        return params.model_copy(update=on)
    return params.model_copy(update={"items": [item.model_copy(update=on) for item in params.items]})


WITH_A_START = [spec.name for spec in list_models() if FIELD in set(spec.tabular.column_docs()["column"])]


def started_variants(name: str, p: BaseModel) -> list[Variant]:
    if name not in WITH_A_START:
        return []
    params = from_the_pipelines_means(p)
    return [("from the pipelines' means", params, False), ("from the pipelines' means, raised precision", params, True)]


# models whose `work` bounds their precompute and postcheck too, not only the core table
CHECKS_IN_WORK = {MODEL_8, MODEL_10, MODEL_11}


def run_time(name: str, params: BaseModel, raised: bool) -> float:
    spec = get_model(name)
    start = time.perf_counter()
    if name in CHECKS_IN_WORK:
        spec.precompute(None, params, raised_precision=raised)
    table = spec.core_table(params, raised_precision=raised)
    if name in CHECKS_IN_WORK:
        spec.postcheck(params, table, raised_precision=raised)
    return time.perf_counter() - start


def fastest_of_three(name: str, params: BaseModel, raised: bool) -> float:
    return min(run_time(name, params, raised) for _ in range(3))


# seconds: other work on the machine often outlasts several short runs that follow each other at once
PAUSE = 5


def fastest_until_within(cases: list[tuple[float, Callable[[], float]]], *, most_runs: int = 6) -> list[float]:
    """The fastest of up to `most_runs` runs of each case, a limit and a timed run, in case another process held
    the machine for some. The fastest is within the limit exactly when one of them is, so the first that is ends
    a case. Those over it are run again together, so that however many are, the pauses are `most_runs - 1`."""
    fastest = [timed_run() for _, timed_run in cases]
    for _ in range(most_runs - 1):
        over = [i for i, (limit, _) in enumerate(cases) if fastest[i] > limit]
        if not over:
            break
        time.sleep(PAUSE)
        for i in over:
            fastest[i] = min(fastest[i], cases[i][1]())
    return fastest


def test_every_model_has_timing_cases():
    assert set(VARIANTS) == {spec.name for spec in list_models()}


@pytest.mark.parametrize(
    ("run_times", "runs", "fastest"),
    [
        # the first run within the limit of 1 is the last
        ([0.9, 0.5], 1, 0.9),
        ([1.0], 1, 1.0),
        ([3.0, 2.0, 0.9, 0.5], 3, 0.9),
        ([7.0, 6.0, 5.0, 4.0, 3.0, 0.9], 6, 0.9),
        # six over it: no more are tried, and the fastest is over it
        ([7.0, 6.0, 2.0, 4.0, 3.0, 5.0, 0.9], 6, 2.0),
    ],
)
def test_a_case_is_run_again_only_while_every_run_is_over_the_limit(monkeypatch, run_times, runs, fastest):
    left, pauses = iter(run_times), []
    monkeypatch.setattr(time, "sleep", pauses.append)

    assert fastest_until_within([(1.0, lambda: next(left))]) == [fastest]
    assert len(list(left)) == len(run_times) - runs
    assert pauses == [PAUSE] * (runs - 1)


def test_the_cases_over_their_limits_share_the_pauses(monkeypatch):
    ran, pauses = [], []
    monkeypatch.setattr(time, "sleep", pauses.append)

    def case(name: str, *run_times: float) -> tuple[float, Callable[[], float]]:
        left = iter(run_times)
        return 1.0, lambda: ran.append(name) or next(left)

    cases = [case("within", 0.5), case("held up", 3.0, 0.9), *(case(f"over {i}", *[2.0] * 6) for i in range(50))]

    assert fastest_until_within(cases) == [0.5, 0.9, *[2.0] * 50]
    assert [ran.count(name) for name in ("within", "held up", "over 0", "over 49")] == [1, 2, 6, 6]
    assert pauses == [PAUSE] * 5


@pytest.mark.timed
@pytest.mark.parametrize("name", list(VARIANTS))
def test_work_bounds_the_run_time(name):
    spec = get_model(name)
    example = spec.resolve(spec.example)
    above = []
    variants = [*VARIANTS[name](example), *started_variants(name, example), *random_variants(name, example)]
    works = [spec.work(params, raised_precision=raised) for _, params, raised in variants]
    run_times = fastest_until_within(
        [(C_MAX * work, partial(run_time, name, params, raised)) for work, (_, params, raised) in zip(works, variants, strict=True)]
    )
    for (label, _, _), work, seconds in zip(variants, works, run_times, strict=True):
        if not label.startswith("random"):
            # how loose the bound is, as a run time over the actual one, which is most often a single run's
            print(f"{name}: {label}: {seconds:.3f} s, work x UNIT is {work * UNIT / seconds:.2g} times that")
        if seconds > C_MAX * work:
            above.append((label, seconds / work))
    assert not above


@pytest.mark.parametrize("name", WITH_A_START)
def test_a_start_at_the_pipelines_means_adds_no_work_and_no_rows(name):
    spec = get_model(name)
    example = spec.resolve(spec.example)
    fewer = 0
    for label, off, raised in VARIANTS[name](example):
        on = from_the_pipelines_means(off)
        rows, most = (spec.table_rows(params, raised_precision=raised) for params in (on, off))
        assert rows <= most, label
        assert spec.work(on, raised_precision=raised) <= spec.work(off, raised_precision=raised), label
        fewer += rows < most
    assert fewer


@pytest.mark.timed
@pytest.mark.parametrize("name", list(VARIANTS))
def test_work_of_a_huge_input_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    bounded = name in ("single_site_single_lru", "finite_fleet_repair_channels")
    update = {"max_stock_level": 10**200} if bounded else {"cost_cap": 1e200}
    if name in ("single_site_multi_lru", MODEL_8, "depot_single_site_multi_lru_operating_program", MODEL_10):
        update["items"] = [item.model_copy(update={"max_stock_level": 10**200}) for item in params.items]
    if name == MODEL_11:
        update["items"] = [item.model_copy(update={"max_item_cost": 1e200}) for item in params.items]

    start = time.perf_counter()
    work = spec.work(params.model_copy(update=update))

    assert time.perf_counter() - start < 0.1
    # a stock level of a table in doubles is half a unit
    assert work >= 1e199 and not math.isnan(work)


# Model 11's work computes Model 5's first two steps for each family, and reads no fleet (below)
@pytest.mark.timed
@pytest.mark.parametrize("name", [name for name in VARIANTS if name != MODEL_11])
@pytest.mark.parametrize("fleet", [int(1e155), 10**400])
def test_work_of_a_huge_fleet_is_infinite_or_finite_never_an_error(name, fleet):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    if name == MODEL_8:
        # Model 8's fleet is its product variants' aircraft
        product_variants = [params.product_variants[0].model_copy(update={"number_of_systems": fleet}), *params.product_variants[1:]]
        params = params.model_copy(update={"product_variants": product_variants})
    else:
        params = params.model_copy(update={"number_of_systems": fleet})

    start = time.perf_counter()
    work = spec.work(params)

    assert time.perf_counter() - start < 0.1
    assert not math.isnan(work)
    # Models 2, 6, 8 and 10 do not run their tables further for a fleet, and Models 1 and 4 in doubles read
    # the levels N above their rows, not the N levels between
    one_pipeline = ("single_site_single_lru", "single_site_single_lru_multi_sru")
    if name not in (*one_pipeline, "single_site_multi_lru", "depot_multi_site_single_lru_lateral", MODEL_8, MODEL_10):
        assert work >= 1e154
    if name in one_pipeline:
        assert spec.work(params, raised_precision=True) >= 1e154


@pytest.mark.parametrize("fleet", [int(1e155), 10**400])
def test_work_of_model_11_does_not_read_the_fleet(fleet):
    spec = get_model(MODEL_11)
    params = spec.resolve(spec.example)

    assert spec.work(params.model_copy(update={"number_of_systems": fleet})) == spec.work(params)


SHEETS = {
    "single_site_multi_lru": ("items", "item_name"),
    "depot_multi_site_single_lru": ("sites", "site_name"),
    "depot_multi_site_single_lru_lateral": ("sites", "site_name"),
    "single_site_single_lru_multi_sru": ("srus", "sru_name"),
    "depot_multi_site_single_lru_multi_sru": ("srus", "sru_name"),
    MODEL_8: ("items", "item_name"),
    "depot_single_site_multi_lru_operating_program": ("items", "item_name"),
    MODEL_10: ("items", "item_name"),
}


@pytest.mark.timed
@pytest.mark.parametrize(
    ("name", "sheet"),
    [*((name, sheet) for name, (sheet, _) in SHEETS.items()), ("depot_multi_site_single_lru_multi_sru", "sites")],
)
def test_work_of_10000_rows_is_estimated_at_once(name, sheet):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    rows = getattr(params, sheet)
    label = {"items": "item_name", "sites": "site_name", "srus": "sru_name"}[sheet]
    many = [rows[i % len(rows)].model_copy(update={label: f"x{i}"}) for i in range(10_000)]

    def seconds() -> float:
        start = time.perf_counter()
        spec.work(params.model_copy(update={sheet: many}))
        return time.perf_counter() - start

    [fastest] = fastest_until_within([(0.5, seconds)], most_runs=3)
    assert fastest < 0.5


@pytest.mark.timed
def test_model_9_with_10000_items_and_10000_periods_is_resolved_and_estimated_at_once():
    spec = get_model("depot_single_site_multi_lru_operating_program")
    raw = spec.example
    items = [raw.items[i % 4].model_copy(update={"item_name": f"x{i}", "max_stock_level": None}) for i in range(10_000)]
    program = [raw.operating_program[0].model_copy(update={"from_day": d}) for d in range(10_000)]
    many = raw.model_copy(update={"items": items, "operating_program": program, "evaluation_day": 9_999})

    start = time.perf_counter()
    params = spec.resolve(many)
    spec.precompute(many, params)
    spec.work(params)

    assert time.perf_counter() - start < 5


MODEL_5 = "depot_multi_site_single_lru_multi_sru"


# Models 5 and 11 compute Model 5's first two steps for their bound, as their `table_rows` do
@pytest.mark.timed
@pytest.mark.parametrize("name", [name for name in VARIANTS if name not in (MODEL_5, MODEL_11)])
def test_work_of_the_example_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)

    start = time.perf_counter()
    spec.work(params)

    assert time.perf_counter() - start < 0.02


def fastest_work_of_three(name: str, params: BaseModel) -> float:
    spec = get_model(name)
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        spec.work(params)
        timings.append(time.perf_counter() - start)
    return min(timings)


@pytest.mark.timed
def test_work_of_model_5s_example_takes_a_fraction_of_the_run():
    spec = get_model(MODEL_5)
    params = spec.resolve(spec.example)

    # it computes Steps 1 and 2, as `table_rows` does
    assert fastest_work_of_three(MODEL_5, params) < fastest_of_three(MODEL_5, params, False) / 2


@pytest.mark.timed
def test_work_of_model_5_with_many_sites_is_estimated_at_once():
    spec = get_model(MODEL_5)
    # Steps 1 and 2 are computed, and Step 3 is bounded for each of many sites
    params = spec.resolve(spec.example).model_copy(
        update={
            "depot_unit_price": 1.0,
            "repair_turnaround_time_sru_in_stock": 4.0,
            "transit_time_site_to_depot": 1.0,
            "transit_time_depot_to_site": 1.0,
            "sites": [Model5Site(site_name=f"b{j}", demand_rate=0.08, unit_price=1e3 * (1 + j % 7)) for j in range(10_000)],
            "srus": [SRU(sru_name="s", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1e12)],
            "cost_cap": 380.0,
        }
    )

    def seconds() -> float:
        start = time.perf_counter()
        spec.work(params)
        return time.perf_counter() - start

    [fastest] = fastest_until_within([(0.5, seconds)], most_runs=3)
    assert fastest < 0.5


@pytest.mark.timed
def test_table_rows_of_model_5_with_many_srus_is_estimated_at_once():
    spec = get_model(MODEL_5)
    params = spec.resolve(spec.example)
    srus = [params.srus[i % 3].model_copy(update={"sru_name": f"x{i}"}) for i in range(10_000)]

    def seconds() -> float:
        start = time.perf_counter()
        spec.table_rows(params.model_copy(update={"srus": srus}))
        return time.perf_counter() - start

    [fastest] = fastest_until_within([(0.5, seconds)], most_runs=3)
    assert fastest < 0.5


# as before `work` computed Steps 1 and 2: below both thresholds `table_rows` is unchanged
MODEL_5_TABLE_ROWS = {"example": 1931, "12 sites": 402, "cheap LRU": 2853, "raised precision": 235, "unequal site prices": 7326}


def test_table_rows_of_model_5_where_steps_1_2_are_computed():
    spec = get_model(MODEL_5)
    variants = {label: (params, raised) for label, params, raised in model_5(spec.resolve(spec.example))}

    for label, rows in MODEL_5_TABLE_ROWS.items():
        params, raised = variants[label]
        assert spec.table_rows(params, raised_precision=raised) == rows


def test_work_beyond_a_double_is_infinite_where_table_rows_is_not():
    spec = get_model("single_site_single_lru")
    params = spec.resolve(spec.example).model_copy(update={"max_stock_level": 10**400})

    assert spec.table_rows(params) == 10**400 + 1
    assert spec.work(params) == math.inf


def with_stock(params: BaseModel, place: str, stock: int) -> BaseModel:
    """The first item with this existing quantity: at the depot, its first site or of its first SRU, or of the item itself."""
    first, *others = params.items
    if place == "item":
        first = first.model_copy(update={"existing_quantity": stock, "max_stock_level": stock + 1})
    elif place == "depot":
        first = held(first, stock)
    elif place == "site":
        first = held(first, 0, {first.sites[0].site_name: stock})
    else:
        first = held(first, 0, {}, {first.srus[0].sru_name: stock})
    return params.model_copy(update={"items": [first, *others]})


STOCK_PLACES = [
    ("single_site_multi_lru", "item"),
    *((name, place) for name in (MODEL_10, MODEL_11) for place in ("depot", "site")),
    (MODEL_11, "sru"),
]


@pytest.mark.timed
@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("cost_cap", [None, 1e200, 1.7e308])
@pytest.mark.parametrize(("name", "place"), STOCK_PLACES)
def test_work_of_a_huge_existing_quantity_is_infinite_at_once(name, place, cost_cap, raised):
    spec = get_model(name)
    params = with_stock(spec.resolve(spec.example), place, 10**400)
    if cost_cap:
        params = params.model_copy(update={"cost_cap": cost_cap})

    start = time.perf_counter()
    work = spec.work(params, raised_precision=raised)

    # Model 11 stops at the first family, which holds the stock, before it computes any first steps
    assert time.perf_counter() - start < 0.1
    assert work == math.inf
    # what is held is no row: only what is bought above it is
    assert 0 < spec.table_rows(params, raised_precision=raised) < 1e300


TINY = 1e-300
ABSURD = {
    "single_site_single_lru": [{"demand_rate": 1e200, "repair_turnaround_time": 1e200}, {"max_stock_level": 10**400}],
    "single_site_multi_lru": [{"cost_cap": 1.7e308}, {"items": TINY}, {"items": 10**400}],
    "depot_single_site_multi_lru_operating_program": [
        {"cost_cap": 1.7e308},
        {"items": TINY},
        {"items": 10**400},
        {"number_of_systems": 10**400},
    ],
    "depot_multi_site_single_lru": [{"cost_cap": 1.7e308}, {"unit_price": TINY}],
    "depot_multi_site_single_lru_lateral": [{"cost_cap": 1.7e308}, {"unit_price": TINY}],
    "single_site_single_lru_multi_sru": [{"cost_cap": 1.7e308}, {"unit_price": TINY}, {"srus": TINY}],
    MODEL_8: [{"cost_cap": 1.7e308}, {"items": TINY}, {"items": 10**400}],
    MODEL_10: [{"cost_cap": 1.7e308}, {"items": TINY}, {"items": 10**400}],
    MODEL_11: [{"cost_cap": 1.7e308}, {"items": TINY}],
    "depot_multi_site_single_lru_multi_sru": [
        {"cost_cap": 1.7e308},
        {"depot_unit_price": TINY},
        {"srus": TINY},
        {"repair_turnaround_time_sru_in_stock": 1e300},
        {"srus": 1e200},
    ],
    "finite_fleet_repair_channels": [
        {"max_stock_level": 10**400},
        {"max_site_channels": 10**400, "max_depot_channels": 10**400},
        {"number_of_systems": 10**400},
    ],
}


def absurd(params: BaseModel, update: dict) -> BaseModel:
    """`update` applied, where a value of `items` or `srus` is a price (or, for
    an item, a stock level beyond a double), or for SRUs a rate and a time."""
    rows = {}
    for sheet in ("items", "srus"):
        if sheet in update:
            value = update.pop(sheet)
            if value == 10**400:
                change = {"max_stock_level": value}
            elif value == 1e200:
                change = {"demand_rate": value, "repair_turnaround_time": value}
            else:
                change = {"unit_price": value}
            rows[sheet] = [row.model_copy(update=change) for row in getattr(params, sheet)]
    return params.model_copy(update=update | rows)


@pytest.mark.parametrize(("name", "update"), [(name, update) for name, updates in ABSURD.items() for update in updates])
def test_work_is_never_nan_and_raises_only_where_table_rows_does(name, update):
    spec = get_model(name)
    params = absurd(spec.resolve(spec.example), dict(update))
    try:
        spec.table_rows(params)
    except (ValueError, OverflowError):
        return

    work = spec.work(params)

    assert work >= 0 and not math.isnan(work)


def test_work_of_a_depot_with_no_time_does_not_raise():
    spec = get_model("depot_multi_site_single_lru_multi_sru")
    params = spec.resolve(spec.example).model_copy(update={"repair_turnaround_time_sru_in_stock": 0.0, "transit_time_site_to_depot": 0.0})

    assert 0 < spec.work(params) < math.inf


@pytest.mark.parametrize("name", list(VARIANTS))
def test_raised_precision_adds_work(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)

    assert spec.work(params, raised_precision=True) > spec.work(params)


FLEET_ROWS = [
    # few sites and few systems, where a row is all fixed cost; many sites; and many systems, where it is convolutions
    *[(sites, fleet, 200, False) for sites, fleet in [(2, 5), (3, 36), (30, 36), (150, 36), (30, 300)]],
    (2, 5, 60, True),
    (3, 36, 30, True),
    (30, 36, 6, True),
]


@pytest.mark.timed
@pytest.mark.parametrize(("sites", "fleet", "rows", "raised"), FLEET_ROWS)
def test_fleet_work_bounds_rows_that_share_nothing(sites, fleet, rows, raised):
    number, top = Decimal if raised else float, 12
    distributions = {f"s{j}": (number(0.5 + 7 * j / sites), number(0.1 * (1 + j % 3))) for j in range(sites)}
    levels = np.random.default_rng(sites).integers(0, top + 1, (rows, sites))

    def seconds() -> float:
        start = time.perf_counter()
        if raised:
            decimal_fleet_systems_down_at(tables, levels, fleet, distributions)
        else:
            fleet_systems_at([*distributions.values()], levels, fleet)
        return time.perf_counter() - start

    work = rows * fleet_systems_down_work(sites, fleet, in_decimal=raised)
    with localcontext(decimal_context() if raised else None):
        tables = {name: negative_binomial_columns(*values, top) for name, values in distributions.items()} if raised else {}
        [took] = fastest_until_within([(C_MAX * work, seconds)])
    print(f"{sites} sites, {fleet} systems, {'raised precision' if raised else 'doubles'}: {took / work:.2g} s a unit")
    assert took <= C_MAX * work
