import math
import time
from collections.abc import Callable

import pytest
from pydantic import BaseModel

from logistics_optim.models.depot_multi_base_single_lru.schema import Base
from logistics_optim.models.depot_multi_base_single_lru_multi_sru.schema import (
    Base as Model5Base,
)
from logistics_optim.models.single_base_multi_lru.schema import LRUItem
from logistics_optim.models.single_base_single_lru_multi_sru.schema import SRU
from logistics_optim.registry import get_model

# a run's seconds per unit of `work` may vary by this factor across all inputs
# and models (about 2 on the development machine, 1.6 to 3.2 microseconds);
# most inputs below run for 0.1 s or more there, the fastest of three runs is
# taken, so that fixed costs and timer noise matter little on a machine a few
# times faster
SPREAD = 4.0

Variant = tuple[str, BaseModel, bool]


def model_1(p: BaseModel) -> list[Variant]:
    return [
        ("100k rows", p.model_copy(update={"max_stock_level": 100_000}), False),
        ("200k rows", p.model_copy(update={"max_stock_level": 200_000}), False),
        ("decimal, pipeline mean 600", p.model_copy(update={"max_stock_level": 30_000, "arrival_rate": 60.0}), False),
        ("raised precision", p.model_copy(update={"max_stock_level": 30_000}), True),
    ]


def model_2(p: BaseModel) -> list[Variant]:
    def items(count: int, scale: int) -> list[BaseModel]:
        return [
            p.items[i % 3].model_copy(
                update={"item_name": f"i{i}", "max_stock_level": p.items[i % 3].max_stock_level * scale}
            )
            for i in range(count)
        ]

    # the shortage probabilities of many cheap items run out long before the cap, and
    # the allocation goes on buying them at quotients of rounding residue
    cheap = [
        LRUItem(item_name=f"c{i}", arrival_rate=0.01, mean_repair_time=1.0, unit_cost=0.001, max_stock_level=60)
        for i in range(30)
    ]
    dear = LRUItem(item_name="dear", arrival_rate=40.0, mean_repair_time=10.0, unit_cost=1000.0, max_stock_level=10)
    return [
        ("3 items", p.model_copy(update={"items": items(3, 50), "cost_cap": 3e7}), False),
        ("12 items", p.model_copy(update={"items": items(12, 10), "cost_cap": 2e7}), False),
        ("24 items", p.model_copy(update={"items": items(24, 10), "cost_cap": 5e6}), False),
        ("raised precision", p.model_copy(update={"items": items(3, 30), "cost_cap": 2e7}), True),
        ("residue", p.model_copy(update={"items": [*cheap, dear], "cost_cap": 1e4 + 30 * 60 * 0.001}), False),
    ]


def model_3(p: BaseModel) -> list[Variant]:
    def bases(count: int) -> list[Base]:
        return [Base(base_name=f"b{i}", arrival_rate=p.bases[i % 3].arrival_rate) for i in range(count)]

    return [
        ("3 bases", p.model_copy(update={"bases": bases(3), "cost_cap": p.cost_cap / 2}), False),
        ("12 bases, metric", p.model_copy(update={"bases": bases(12), "cost_cap": p.cost_cap / 2, "approximation": "metric"}), False),
        ("30 bases", p.model_copy(update={"bases": bases(30), "cost_cap": p.cost_cap / 4}), False),
        ("raised precision", p.model_copy(update={"bases": bases(3), "cost_cap": p.cost_cap / 2}), True),
    ]


# SRUs whose shortage probabilities run out (cheap) or are left (dear) before the cap
RESIDUE_SRUS = [
    SRU(sru_name="cheap", arrival_rate=0.1, mean_repair_time=1.0, unit_cost=0.025),
    SRU(sru_name="dear", arrival_rate=1.0, mean_repair_time=10.0, unit_cost=1.0),
]


def model_4(p: BaseModel) -> list[Variant]:
    def srus(count: int) -> list[BaseModel]:
        return [p.srus[i % 3].model_copy(update={"sru_name": f"s{i}"}) for i in range(count)]

    return [
        ("3 SRUs", p.model_copy(update={"srus": srus(3), "cost_cap": 1e6}), False),
        ("20 SRUs", p.model_copy(update={"srus": srus(20), "cost_cap": 1e6}), False),
        ("dear LRU", p.model_copy(update={"srus": srus(2), "cost_cap": 5e6, "unit_cost": 3 * p.unit_cost}), False),
        ("raised precision", p.model_copy(update={"srus": srus(3), "cost_cap": 5e5}), True),
        # most of the cap left after the dear SRU's shortage probabilities run out
        ("residue", p.model_copy(update={"srus": RESIDUE_SRUS, "cost_cap": 52.0, "unit_cost": 1e3}), False),
        # the cap runs out before
        ("no residue", p.model_copy(update={"srus": RESIDUE_SRUS, "cost_cap": 30.0, "unit_cost": 1.0}), False),
    ]


def model_5(p: BaseModel) -> list[Variant]:
    def variant(cost_cap: float, bases: int, srus: int, lru_cost: float) -> BaseModel:
        return p.model_copy(
            update={
                # the fleet's arrival rate kept as it is
                "bases": [
                    Model5Base(
                        base_name=f"b{i}",
                        arrival_rate=p.bases[i % 3].arrival_rate * 3 / bases,
                        unit_cost=p.bases[i % 3].unit_cost * lru_cost,
                    )
                    for i in range(bases)
                ],
                "srus": [p.srus[i % 3].model_copy(update={"sru_name": f"s{i}"}) for i in range(srus)],
                "cost_cap": cost_cap,
                "depot_unit_cost": p.depot_unit_cost * lru_cost,
            }
        )

    residue = p.model_copy(
        update={
            "srus": RESIDUE_SRUS,
            "cost_cap": 48.0,
            "depot_unit_cost": 1e3,
            "bases": [Model5Base(base_name="b0", arrival_rate=1.1, unit_cost=1e3)],
        }
    )
    return [
        ("3 bases, 3 SRUs", variant(1e6, 3, 3, 1.0), False),
        ("12 bases", variant(7e5, 12, 3, 1.0), False),
        ("9 SRUs", variant(7e5, 3, 9, 1.0), False),
        # far past where the depot's backorders vanish, where most of Step 2 is efficient
        ("cheap LRU", variant(1.5e6, 3, 3, 0.5), False),
        ("raised precision", variant(5e5, 3, 3, 1.0), True),
        ("residue", residue, False),
    ]


VARIANTS: dict[str, Callable[[BaseModel], list[Variant]]] = {
    "single_base_single_lru": model_1,
    "single_base_multi_lru": model_2,
    "depot_multi_base_single_lru": model_3,
    "single_base_single_lru_multi_sru": model_4,
    "depot_multi_base_single_lru_multi_sru": model_5,
}


@pytest.fixture(scope="module")
def seconds_per_unit() -> dict[str, float]:
    per_unit = {}
    for name, variants in VARIANTS.items():
        spec = get_model(name)
        for label, params, raised in variants(spec.resolve(spec.example)):
            timings = []
            for _ in range(3):
                start = time.perf_counter()
                spec.core_table(params, raised_precision=raised)
                timings.append(time.perf_counter() - start)
            per_unit[f"{name}: {label}"] = min(timings) / spec.work(params, raised_precision=raised)
            print(f"{name}: {label}: {min(timings):.2f} s, {per_unit[f'{name}: {label}']:.2g} s per unit of work")
    return per_unit


def test_run_time_follows_work_within_a_fixed_factor_across_models(seconds_per_unit):
    assert max(seconds_per_unit.values()) / min(seconds_per_unit.values()) <= SPREAD


@pytest.mark.parametrize("name", list(VARIANTS))
def test_work_of_a_huge_input_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    update = {"max_stock_level": 10**200} if name == "single_base_single_lru" else {"cost_cap": 1e200}
    if name == "single_base_multi_lru":
        update["items"] = [item.model_copy(update={"max_stock_level": 10**200}) for item in params.items]

    start = time.perf_counter()
    work = spec.work(params.model_copy(update=update))

    assert time.perf_counter() - start < 0.5
    assert work >= 1e200 and not math.isnan(work)


def test_work_beyond_a_double_is_infinite_where_table_rows_is_not():
    spec = get_model("single_base_single_lru")
    params = spec.resolve(spec.example).model_copy(update={"max_stock_level": 10**400})

    assert spec.table_rows(params) == 10**400 + 1
    assert spec.work(params) == math.inf


def test_work_is_never_nan():
    spec = get_model("depot_multi_base_single_lru_multi_sru")
    params = spec.resolve(spec.example)
    srus = [sru.model_copy(update={"arrival_rate": 1e200, "mean_repair_time": 1e200}) for sru in params.srus]

    assert spec.work(params.model_copy(update={"srus": srus})) == math.inf


def test_raised_precision_adds_work():
    spec = get_model("single_base_single_lru")
    params = spec.resolve(spec.example)

    assert spec.work(params, raised_precision=True) > spec.work(params)


@pytest.mark.parametrize("name", ["single_base_single_lru_multi_sru", "depot_multi_base_single_lru_multi_sru"])
def test_work_of_many_srus_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    srus = [params.srus[i % len(params.srus)].model_copy(update={"sru_name": f"s{i}"}) for i in range(10_000)]

    start = time.perf_counter()
    spec.work(params.model_copy(update={"srus": srus}))

    assert time.perf_counter() - start < 0.5
