import math
import time
from collections.abc import Callable

import pytest
from pydantic import BaseModel

from logistics_optim.models.depot_multi_base_single_lru.schema import Base
from logistics_optim.registry import get_model

# a run's seconds per unit of `work` may vary by this factor across inputs; each
# input below runs for 0.2 s or more on the development machine, long enough
# for fixed costs and timer noise not to matter on a machine a few times faster
SPREAD = 10.0


def model_1(p: BaseModel) -> list[BaseModel]:
    return [
        p.model_copy(update={"max_stock_level": 100_000}),
        p.model_copy(update={"max_stock_level": 400_000}),
        # in decimal arithmetic
        p.model_copy(update={"max_stock_level": 50_000, "arrival_rate": 60.0}),
    ]


def model_2(p: BaseModel) -> list[BaseModel]:
    def items(count: int, scale: int) -> list[BaseModel]:
        return [
            p.items[i % 3].model_copy(
                update={"item_name": f"i{i}", "max_stock_level": p.items[i % 3].max_stock_level * scale}
            )
            for i in range(count)
        ]

    return [
        p.model_copy(update={"items": items(3, 100), "cost_cap": 6e7}),
        p.model_copy(update={"items": items(12, 10), "cost_cap": 2e7}),
        p.model_copy(update={"items": items(10, 10), "cost_cap": 3e8}),
        p.model_copy(update={"items": items(24, 10), "cost_cap": 1e7}),
    ]


def model_3(p: BaseModel) -> list[BaseModel]:
    def bases(count: int) -> list[Base]:
        return [Base(base_name=f"b{i}", arrival_rate=p.bases[i % 3].arrival_rate) for i in range(count)]

    return [
        p.model_copy(update={"bases": bases(3), "cost_cap": p.cost_cap}),
        p.model_copy(update={"bases": bases(3), "cost_cap": 2 * p.cost_cap}),
        p.model_copy(update={"bases": bases(12), "cost_cap": p.cost_cap, "approximation": "metric"}),
        p.model_copy(update={"bases": bases(30), "cost_cap": p.cost_cap / 2}),
    ]


def model_4(p: BaseModel) -> list[BaseModel]:
    def srus(count: int) -> list[BaseModel]:
        return [p.srus[i % 3].model_copy(update={"sru_name": f"s{i}"}) for i in range(count)]

    return [
        p.model_copy(update={"srus": srus(3), "cost_cap": 2e6}),
        p.model_copy(update={"srus": srus(3), "cost_cap": 3e6, "approximation": "metric"}),
        p.model_copy(update={"srus": srus(20), "cost_cap": 1.5e6}),
        p.model_copy(update={"srus": srus(2), "cost_cap": 1e7, "unit_cost": 3 * p.unit_cost}),
    ]


def model_5(p: BaseModel) -> list[BaseModel]:
    def variant(cost_cap: float, bases: int, srus: int, lru_cost: float) -> BaseModel:
        return p.model_copy(
            update={
                # the fleet's arrival rate kept as it is
                "bases": [
                    Base(base_name=f"b{i}", arrival_rate=p.bases[i % 3].arrival_rate * 3 / bases)
                    for i in range(bases)
                ],
                "srus": [p.srus[i % 3].model_copy(update={"sru_name": f"s{i}"}) for i in range(srus)],
                "cost_cap": cost_cap,
                "unit_cost": p.unit_cost * lru_cost,
            }
        )

    return [
        variant(1e6, 3, 3, 1.0),
        variant(2e6, 3, 3, 3.0),
        variant(1e6, 12, 3, 1.0),
        variant(1e6, 3, 9, 1.0),
        # far past where the depot's backorders vanish, where most of Step 2 is efficient
        variant(2.5e6, 3, 3, 0.5),
    ]


VARIANTS: dict[str, Callable[[BaseModel], list[BaseModel]]] = {
    "single_base_single_lru": model_1,
    "single_base_multi_lru": model_2,
    "depot_multi_base_single_lru": model_3,
    "single_base_single_lru_multi_sru": model_4,
    "depot_multi_base_single_lru_multi_sru": model_5,
}


@pytest.mark.parametrize("name", list(VARIANTS))
def test_run_time_follows_work_within_a_fixed_factor(name):
    spec = get_model(name)
    per_unit = []
    for params in VARIANTS[name](spec.resolve(spec.example)):
        start = time.perf_counter()
        spec.core_table(params)
        seconds = time.perf_counter() - start
        per_unit.append(seconds / spec.work(params))
        print(f"{name}: {seconds:.2f} s, {per_unit[-1]:.2g} s per unit of work")
    assert max(per_unit) / min(per_unit) <= SPREAD


@pytest.mark.parametrize("name", list(VARIANTS))
def test_work_of_a_huge_input_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    update = {"max_stock_level": 10**200} if name == "single_base_single_lru" else {"cost_cap": 1e200}
    if name == "single_base_multi_lru":
        update["items"] = [item.model_copy(update={"max_stock_level": 10**200}) for item in params.items]

    start = time.perf_counter()
    work = spec.work(params.model_copy(update=update))

    assert time.perf_counter() - start < 0.1
    assert work >= 1e200 and not math.isnan(work)
