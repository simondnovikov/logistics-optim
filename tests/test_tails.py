import math
import random
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest

from logistics_optim import tails
from logistics_optim.models.single_base_single_lru import (
    SingleBaseSingleLRUInput,
    default_max_stock_level,
)
from logistics_optim.models.single_base_single_lru import compute as model_1_compute
from logistics_optim.models.single_base_single_lru.compute import (
    backorder_table,
    backorder_tables,
    tables_work,
    work,
)
from logistics_optim.tails import (
    poisson_backorder_moments,
    poisson_levels_read,
    share_up,
)


def reference(mean: float, top: int) -> tuple[list[Decimal], list[Decimal], list[Decimal]]:
    """R, EBO and VBO for s = 0..top by their definitions, summed in 70 digits from far past the
    rows, where the rest of the tail no longer changes them."""
    with localcontext() as context:
        context.prec = 70
        m = Decimal(mean)
        end = top + 100 + int(16 * math.sqrt(mean))
        p = [(-m).exp()]
        for k in range(1, end + 1):
            p.append(p[-1] * m / k)
        r = [Decimal(0)] * (end + 1)
        total = Decimal(0)
        for k in range(end, -1, -1):
            r[k] = total
            total += p[k]
        ebo = [Decimal(0)] * (end + 2)
        second = [Decimal(0)] * (end + 2)
        for k in range(end, -1, -1):
            ebo[k] = ebo[k + 1] + r[k]
            second[k] = second[k + 1] + 2 * ebo[k + 1] + r[k]
        vbo = [second[k] - ebo[k] ** 2 for k in range(top + 1)]
        return r[: top + 1], ebo[: top + 1], vbo


def worst_relative(got: np.ndarray, expected: list[Decimal]) -> float:
    return max(float(abs(Decimal(float(g)) - e) / e) for g, e in zip(got, expected, strict=True) if e > 0)


@pytest.mark.parametrize("mean", [0.001, 0.5, 20.0, 500.0, 2400.0])
def test_every_row_keeps_its_relative_precision_up_to_the_default_horizon(mean):
    top = default_max_stock_level(mean)
    expected = reference(mean, top)

    moments = poisson_backorder_moments(mean, 0, top + 1)

    for got, column in zip(moments[:3], expected, strict=True):
        assert worst_relative(got, column) < 1e-13


def test_rows_twelve_standard_deviations_out_keep_all_but_a_few_digits():
    # SciPy's incomplete gamma function gives about 7e-13 there; the recursions in doubles have no digit left
    mean, top = 300.0, 600
    expected = reference(mean, top)

    moments = poisson_backorder_moments(mean, 0, top + 1)

    for got, column in zip(moments[:3], expected, strict=True):
        assert worst_relative(got, column) < 1e-12


@pytest.mark.parametrize("mean", [0.0, 0.3, 7.5, 64.0, 1e4])
@pytest.mark.parametrize(("start", "stop"), [(0, 1), (3, 9), (40, 41), (60, 90), (9000, 10_500)])
def test_a_run_of_levels_has_the_values_of_the_whole_table(mean, start, stop):
    whole = poisson_backorder_moments(mean, 0, stop)

    part = poisson_backorder_moments(mean, start, stop)

    for got, column in zip(part, whole, strict=True):
        np.testing.assert_array_equal(got, column[start:])


def test_a_mean_of_zero_has_nothing_in_its_pipeline():
    moments = poisson_backorder_moments(0.0, 0, 4)

    assert [column.tolist() for column in moments[:3]] == [[0.0] * 4] * 3


@pytest.mark.parametrize("mean", [2.0**53, 1e16, 1e100, 1e300])
def test_rows_far_below_a_huge_mean_have_every_unit_in_the_pipeline(mean):
    r, ebo, vbo, _ = poisson_backorder_moments(mean, 0, 3)

    assert r.tolist() == [1.0] * 3
    assert ebo.tolist() == [mean, mean - 1, mean - 2]
    assert vbo.tolist() == [mean] * 3


def test_rows_far_above_the_mean_are_zero_without_counting_up_to_them():
    moments = poisson_backorder_moments(3.0, 10**155, 10**155 + 5)

    assert [column.tolist() for column in moments[:3]] == [[0.0] * 5] * 3


def systems_up(mean: float, stock: int, fleet: int) -> float:
    """1 - E[min((X - s)+, N)] / N, summed term by term in 60 digits."""
    with localcontext() as context:
        context.prec = 60
        m = Decimal(mean)
        p, down = (-m).exp(), Decimal(0)
        for k in range(1, stock + fleet + 200 + int(20 * math.sqrt(mean))):
            p = p * m / k
            down += min(max(k - stock, 0), fleet) * p
        return float(1 - down / fleet)


@pytest.mark.parametrize(("mean", "fleet"), [(0.5, 1), (20.0, 3), (20.0, 40), (300.0, 7), (300.0, 2000)])
def test_share_up_is_the_expected_share_of_systems_up(mean, fleet):
    top = default_max_stock_level(mean)
    table = poisson_backorder_moments(mean, 0, top + 1)
    beyond = poisson_backorder_moments(mean, max(top + 1, fleet), top + 1 + fleet)

    up = share_up(table, beyond, fleet)

    for stock in range(0, top + 1, max(1, top // 25)):
        assert up[stock] == pytest.approx(systems_up(mean, stock, fleet), abs=1e-14)


def test_share_up_stays_a_share_where_the_backorders_are_hundreds_of_systems():
    # 1 - (EBO(s) - EBO(s + 1)) left about -6e-14 at 7 standard deviations below a mean of 4,618
    rng = random.Random(3)
    for _ in range(60):
        mean = 10 ** rng.uniform(2, 4.5)
        top = default_max_stock_level(mean)
        fleet = rng.choice([1, 2, 3, 40])
        table = poisson_backorder_moments(mean, 0, top + 1)
        up = share_up(table, poisson_backorder_moments(mean, max(top + 1, fleet), top + 1 + fleet), fleet)
        assert ((up >= 0) & (up <= 1)).all()


@pytest.mark.parametrize("mean", [0.0, 0.5, 20.0, 1e4, 1e16])
@pytest.mark.parametrize(("start", "stop"), [(0, 30), (0, 12_000), (25, 40), (9_000, 9_100), (20_000, 20_010)])
def test_levels_read_counts_every_level_the_tail_functions_are_evaluated_at(monkeypatch, mean, start, stop):
    read = {"pdtr": 0, "pdtrc": 0}

    def counted(name, function):
        def call(k, m):
            read[name] += len(k)
            return function(k, m)

        return call

    monkeypatch.setattr(tails, "pdtr", counted("pdtr", tails.pdtr))
    monkeypatch.setattr(tails, "pdtrc", counted("pdtrc", tails.pdtrc))
    poisson_backorder_moments(mean, start, stop)

    # the left sums evaluate both tail functions at their levels, the right ones P(X > s) alone
    assert read["pdtr"] <= read["pdtrc"] <= poisson_levels_read(mean, start, stop)


def model_1(name: str, rate: float, time: float, cost: float, top: int, fleet: int | None = None) -> SingleBaseSingleLRUInput:
    return SingleBaseSingleLRUInput(
        item_name=name, arrival_rate=rate, mean_repair_time=time, unit_cost=cost, max_stock_level=top,
        number_of_systems=fleet,
    )


@pytest.mark.parametrize(("raised", "kept"), [(False, False), (True, False), (True, True)])
def test_items_of_one_pipeline_share_a_table_computed_once(monkeypatch, raised, kept):
    inputs = [
        model_1("pump", 2.0, 3.0, 10.0, 30),
        model_1("valve", 6.0, 1.0, 4.5, 30),  # the pump's pipeline mean, 6
        model_1("rotor", 2.0, 3.0, 10.0, 31),  # a longer table
        model_1("pod", 2.0, 3.0, 7.0, 30, fleet=4),  # with a fleet
        model_1("seal", 2.0, 3.0, 1.25, 30),
    ]
    expected = [backorder_table(params, raised_precision=raised, decimal_values=kept) for params in inputs]
    computed = []
    original = model_1_compute.backorder_table
    monkeypatch.setattr(
        model_1_compute, "backorder_table", lambda params, **keywords: (computed.append(params.item_name), original(params, **keywords))[1]
    )

    tables = backorder_tables(inputs, raised_precision=raised, decimal_values=kept)

    assert computed == ["pump", "rotor", "pod"]
    for table, alone in zip(tables, expected, strict=True):
        pd.testing.assert_frame_equal(table, alone, check_exact=True)


def test_shared_tables_are_copies():
    pump, valve = backorder_tables([model_1("pump", 2.0, 3.0, 10.0, 30), model_1("valve", 6.0, 1.0, 4.5, 30)])

    valve.loc[3, "expected_backorders"] = -1.0

    assert pump.loc[3, "expected_backorders"] > 0


def test_tables_work_counts_each_pipeline_once_and_the_copies():
    inputs = [model_1(f"i{k}", 2.0, 3.0, 1.0 + k, 30) for k in range(50)] + [model_1("other", 1.0, 1.0, 1.0, 30)]
    copy = model_1_compute.TABLE_COPY_WORK + 31 * model_1_compute.COPY_ROW_WORK

    assert tables_work(inputs) == pytest.approx(work(inputs[0]) + work(inputs[-1]) + 49 * copy)
