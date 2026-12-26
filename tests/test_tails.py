import math
import random
import tracemalloc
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
from logistics_optim.negative_binomial import log_negative_binomial
from logistics_optim.poisson import log_poisson
from logistics_optim.tails import (
    grouped_backorders,
    levels_beyond,
    log_at_most,
    negative_binomial_backorder_moments,
    pipeline_backorders,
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

    for got, column in zip(moments[1:4], expected, strict=True):
        assert worst_relative(got, column) < 1e-13


def test_rows_far_past_the_default_horizon_keep_their_relative_precision():
    # twelve standard deviations out: the recursions in doubles have no digit left there
    mean, top = 300.0, 600
    expected = reference(mean, top)

    moments = poisson_backorder_moments(mean, 0, top + 1)

    for got, column in zip(moments[1:4], expected, strict=True):
        assert worst_relative(got, column) < 1e-13


def log_factorial(k: int) -> Decimal:
    """log(k!) for a large k in the active context, by Stirling's series."""
    n = Decimal(k)
    pi = Decimal("3.14159265358979323846264338327950288419716939937510")
    return (n + Decimal("0.5")) * n.ln() - n + (2 * pi).ln() / 2 + 1 / (12 * n) - 1 / (360 * n**3) + 1 / (1260 * n**5)


def backorder_by_terms(mean: float, s: int) -> float:
    """P(X > s) summed term by term in 40 digits, from P(X = s + 1) by the ratio mean / k."""
    with localcontext() as context:
        context.prec = 40
        m, k = Decimal(mean), s + 1
        term = (k * m.ln() - m - log_factorial(k)).exp()
        total = Decimal(0)
        while term > total * Decimal("1e-40"):
            total += term
            k += 1
            term = term * m / k
        return float(total)


@pytest.mark.parametrize("mean", [1e6, 1e7, 1e8])
@pytest.mark.parametrize("z", [0.5, 4.75, 9.0])
def test_a_large_mean_keeps_its_tail_where_an_incomplete_gamma_function_loses_it(mean, z):
    # SciPy's pdtrc, a regularized incomplete gamma function, was off by 7.5e-6 at a mean of 1e6 and
    # by 36% at 1e8, from about 4.5 standard deviations above the mean
    s = math.floor(mean + z * math.sqrt(mean))

    (r,) = poisson_backorder_moments(mean, s, s + 1).r

    assert r == pytest.approx(backorder_by_terms(mean, s), rel=1e-14)


@pytest.mark.parametrize("mean", [0.5, 20.0, 3000.0])
def test_the_values_do_not_depend_on_how_many_levels_are_held_at_once(monkeypatch, mean):
    top = default_max_stock_level(mean) + 40
    whole = poisson_backorder_moments(mean, 0, top + 1)
    monkeypatch.setattr(tails, "CHUNK", 7)

    chunked = poisson_backorder_moments(mean, 0, top + 1)

    for got, expected in zip(chunked, whole, strict=True):
        np.testing.assert_allclose(got, expected, rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("mean", [0.0, 0.3, 7.5, 64.0, 1e4])
@pytest.mark.parametrize(("start", "stop"), [(0, 1), (3, 9), (40, 41), (60, 90), (9000, 10_500)])
def test_a_run_of_levels_has_the_values_of_the_whole_table(mean, start, stop):
    whole = poisson_backorder_moments(mean, 0, stop)

    part = poisson_backorder_moments(mean, start, stop)

    for got, column in zip(part, whole, strict=True):
        np.testing.assert_array_equal(got, column[start:])


def test_a_mean_of_zero_has_nothing_in_its_pipeline():
    moments = poisson_backorder_moments(0.0, 0, 4)

    assert [column.tolist() for column in moments[1:4]] == [[0.0] * 4] * 3


@pytest.mark.parametrize("mean", [2.0**53, 1e16, 1e100, 1e300])
def test_rows_far_below_a_huge_mean_have_every_unit_in_the_pipeline(mean):
    _, r, ebo, vbo, *_ = poisson_backorder_moments(mean, 0, 3)

    assert r.tolist() == [1.0] * 3
    assert ebo.tolist() == [mean, mean - 1, mean - 2]
    assert vbo.tolist() == [mean] * 3


def test_rows_far_above_the_mean_are_zero_without_counting_up_to_them():
    moments = poisson_backorder_moments(3.0, 10**155, 10**155 + 5)

    assert [column.tolist() for column in moments[1:4]] == [[0.0] * 5] * 3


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
def test_levels_read_counts_every_level_whose_probability_is_evaluated(monkeypatch, mean, start, stop):
    read = []

    def counted(mean, first, end):
        read.append(end - first)
        return log_poisson(mean, first, end)

    monkeypatch.setattr(tails, "log_poisson", counted)
    poisson_backorder_moments(mean, start, stop)

    assert sum(read) <= poisson_levels_read(mean, start, stop)


def model_1(name: str, rate: float, time: float, cost: float, top: int, fleet: int | None = None) -> SingleBaseSingleLRUInput:
    return SingleBaseSingleLRUInput(
        item_name=name, demand_rate=rate, repair_turnaround_time=time, unit_price=cost, max_stock_level=top,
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
    original = model_1_compute.backorder_columns
    monkeypatch.setattr(
        model_1_compute, "backorder_columns", lambda params, **keywords: (computed.append(params.item_name), original(params, **keywords))[1]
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


@pytest.mark.parametrize("mean", [1e-12, 1e-9, 1e-6, 1e-3, 0.7])
def test_a_mean_below_one_keeps_the_backorder_probability_of_no_stock(mean):
    # 1 - P(X <= 0) would cancel: every row of such a mean is summed from the right
    with localcontext() as context:
        context.prec = 50
        expected = float(1 - Decimal(-mean).exp())

    moments = poisson_backorder_moments(mean, 0, 3)

    assert moments.r[0] == pytest.approx(expected, rel=1e-14)
    assert moments.ebo[0] == pytest.approx(mean, rel=1e-14)
    assert moments.vbo[0] == pytest.approx(mean, rel=1e-14)


def test_the_search_for_where_the_right_sums_start_holds_at_most_a_chunk(monkeypatch):
    longest = []

    def counted(mean, first, end):
        longest.append(end - first)
        return log_poisson(mean, first, end)

    monkeypatch.setattr(tails, "CHUNK", 256)
    monkeypatch.setattr(tails, "log_poisson", counted)
    poisson_backorder_moments(1e8, 10**8 + 1, 10**8 + 11)

    assert max(longest) <= 256


@pytest.mark.parametrize(("mean", "below", "fleet"), [(1e5, 3.0, 6.0), (1e5, 0.5, 1.0), (3000.0, 2.0, 2.5)])
def test_share_up_where_the_fleet_reaches_past_the_mean(mean, below, fleet):
    sd = math.sqrt(mean)
    stock, systems = math.floor(mean - below * sd), math.ceil(fleet * sd)
    table = poisson_backorder_moments(mean, 0, stock + 1)
    beyond = poisson_backorder_moments(mean, max(stock + 1, systems), stock + 1 + systems)

    up = share_up(table, beyond, systems)[stock]

    assert up == pytest.approx(systems_up(mean, stock, systems), rel=1e-13)


def negative_binomial_reference(mean: float, excess: float, top: int) -> tuple[list[Decimal], ...]:
    """P(X <= s), R, EBO and VBO for s = 0..top by their definitions, from (3.14) and (3.15) in 70
    digits, summed from far past the rows, where the rest of the tail no longer changes them."""
    with localcontext() as context:
        context.prec = 70
        m, e = Decimal(mean), Decimal(excess)
        v = 1 + e
        p, k = [v ** (-m / e)], 0
        while k < top + 5 or k < mean or p[-1] * k * k * v**3 > p[top + 1] * Decimal("1e-25"):
            p.append(p[-1] * (m + e * k) / (v * (k + 1)))
            k += 1
        r, ebo, second = ([Decimal(0)] * (len(p) + 1) for _ in range(3))
        tail = Decimal(0)
        for k in range(len(p) - 1, -1, -1):
            r[k] = tail
            tail += p[k]
            ebo[k] = ebo[k + 1] + r[k]
            second[k] = second[k + 1] + 2 * ebo[k + 1] + r[k]
        at_most, total = [], Decimal(0)
        for k in range(top + 1):
            total += p[k]
            at_most.append(total)
        vbo = [second[k] - ebo[k] ** 2 for k in range(top + 1)]
        return at_most, r[: top + 1], ebo[: top + 1], vbo


# means and excesses V - 1: next to 0 and well above it, and means far out in the right tail, where
# 1 - P(X <= s) cancels
NEGATIVE_BINOMIALS = [(1e-6, 0.5), (0.3, 1e-4), (3.0, 0.2), (3.0, 6.0), (20.0, 1e-13), (0.02, 3e-18), (20.0, 1.0), (1.5, 299.0), (900.0, 2.0)]


@pytest.mark.parametrize(("mean", "excess"), NEGATIVE_BINOMIALS)
def test_every_row_of_a_negative_binomial_keeps_its_relative_precision(mean, excess):
    top = math.floor(mean + 10 * math.sqrt(mean * (1 + excess)) + 10)
    _, *expected = negative_binomial_reference(mean, excess, top)

    moments = negative_binomial_backorder_moments(mean, excess, 0, top + 1)

    for got, column in zip(moments[1:4], expected, strict=True):
        assert worst_relative(got, column) < 5e-14


@pytest.mark.parametrize(("mean", "excess"), NEGATIVE_BINOMIALS)
@pytest.mark.parametrize("chunk", [7, 1 << 16])
def test_runs_of_a_negative_binomial_have_the_values_of_the_whole_table(monkeypatch, mean, excess, chunk):
    whole = negative_binomial_backorder_moments(mean, excess, 0, 400)
    monkeypatch.setattr(tails, "CHUNK", chunk)

    for start, stop in [(0, 5), (3, 60), (250, 400)]:
        part = negative_binomial_backorder_moments(mean, excess, start, stop)
        for got, column in zip(part, whole, strict=True):
            np.testing.assert_allclose(got, column[start:stop], rtol=1e-13, atol=0.0)


@pytest.mark.parametrize("excess", [0.0, -1e-16, -0.7])
def test_an_excess_of_at_most_zero_is_the_poisson(excess):
    for got, expected in zip(
        negative_binomial_backorder_moments(20.0, excess, 0, 60), poisson_backorder_moments(20.0, 0, 60), strict=True
    ):
        np.testing.assert_array_equal(got, expected)


def test_no_row_of_a_negative_binomial_is_negative_and_no_total_goes_up():
    rng = random.Random(1)
    for _ in range(300):
        mean, excess = 10 ** rng.uniform(-6, 5), 10 ** rng.uniform(-20, 2.5)
        start = int(max(0.0, mean + rng.uniform(-40, 12) * math.sqrt(mean * (1 + excess))))
        moments = negative_binomial_backorder_moments(mean, excess, start, start + rng.choice([1, 5, 60, 2000]))
        assert ((moments.r >= 0) & (moments.r <= 1)).all(), (mean, excess, start)
        assert (moments.ebo >= 0).all() and (moments.vbo >= 0).all(), (mean, excess, start)
        assert (np.diff(moments.ebo) <= 0).all() and (np.diff(moments.r) <= 0).all(), (mean, excess, start)


def test_levels_beyond_counts_every_level_read_past_the_rows(monkeypatch):
    read = []

    def counted(original):
        def log_pmf(*parameters):
            read.append(parameters[-1] - parameters[-2])
            return original(*parameters)

        return log_pmf

    monkeypatch.setattr(tails, "log_negative_binomial", counted(log_negative_binomial))
    monkeypatch.setattr(tails, "log_poisson", counted(log_poisson))
    rng = random.Random(2)
    for case in range(600):
        largest, ratio = 10 ** rng.uniform(-6, 5), 1 + 10 ** rng.uniform(-14, 2.5)
        mean = largest * rng.choice([1.0, rng.random()])
        least = mean * rng.choice([0.0, 1.0, rng.random()])
        excess = (ratio - 1) * rng.choice([0.0, 1.0, rng.random()])
        rows = rng.choice([1, 5, 60, 2000])
        start = 0 if case % 2 else int(max(0.0, mean + rng.uniform(-40, 12) * math.sqrt(mean * (1 + excess))))
        read.clear()
        negative_binomial_backorder_moments(mean, excess, start, start + rows)
        beyond = levels_beyond(largest, ratio, start + rows, least_mean=least, from_zero=start == 0)
        assert sum(read) <= rows + beyond + 1, (mean, excess, start, rows)


def test_a_table_far_below_every_mean_reads_nothing_beyond_its_rows():
    assert levels_beyond(1e8, 3.0, 11, least_mean=1e7) == 0
    assert levels_beyond(1e8, 3.0, 11, least_mean=1e7, from_zero=False) == 0
    assert levels_beyond(1e8, 3.0, 11) > 1e5


@pytest.mark.parametrize("least_mean", [math.inf, math.nan])
def test_levels_beyond_is_infinite_where_the_least_mean_is_no_number(least_mean):
    assert levels_beyond(5.0, 2.0, 11, least_mean=least_mean) == math.inf


@pytest.mark.parametrize(("mean", "excess"), [*NEGATIVE_BINOMIALS, (3000.0, 1e-4), (3000.0, 0.5)])
def test_the_logarithm_of_at_most_keeps_its_precision_at_both_ends(mean, excess):
    top = math.floor(mean + 8 * math.sqrt(mean * (1 + excess)) + 5)
    at_most, r, *_ = negative_binomial_reference(mean, excess, top)

    logs = log_at_most(mean, excess, negative_binomial_backorder_moments(mean, excess, 0, top + 1))

    for got, below, above in zip(logs, at_most, r, strict=True):
        with localcontext() as context:
            context.prec = 70
            # ln(1 - x) of an x below 1e-40 is -x: 70 digits of the sum do not hold it
            expected = -above if above < Decimal("1e-40") else (1 - above).ln() if above < Decimal("0.5") else below.ln()
            assert abs(Decimal(float(got)) - expected) <= Decimal("1e-13") * abs(expected)


# mean, excess and how many rows from stock 0: every distribution above, Poisson ones (an excess of at most 0),
# no mean, means below 1 and far out, tables that end below the mean, at it and far past it, and of one row
PIPELINES = [
    *((mean, excess, math.floor(mean + 10 * math.sqrt(mean * (1 + excess)) + 11)) for mean, excess in NEGATIVE_BINOMIALS),
    *((mean, excess, 30) for mean, excess in NEGATIVE_BINOMIALS),
    *((0.0, 0.0, 5), (0.0, 2.0, 12), (20.0, 0.0, 60), (20.0, -0.7, 61), (0.4, 0.0, 9), (0.4, -1e-16, 300)),
    *((1e4, 0.0, 10_400), (1e4, 0.5, 9_000), (1e4, 0.0, 9_950), (1e4, 3.0, 40), (1e4, 0.0, 40), (3.0, 0.0, 1), (900.0, 2.0, 1)),
]


def alone(mean: float, excess: float, stop: int) -> tuple[list[float], list[float]]:
    moments = negative_binomial_backorder_moments(mean, excess, 0, stop)
    return moments.r.tolist(), moments.ebo.tolist()


def values(tables: list[tails.Backorders]) -> list[tuple[list[float], list[float]]]:
    return [(table.r.tolist(), table.ebo.tolist()) for table in tables]


def test_pipelines_computed_together_have_the_values_each_has_alone():
    tables = pipeline_backorders(*zip(*PIPELINES, strict=True))

    # not only within rounding: the same sums of the same probabilities in the same order
    assert values(tables) == [alone(*pipeline) for pipeline in PIPELINES]
    assert [table.ebo[0] for table in tables] == [mean for mean, *_ in PIPELINES]


def test_one_pipeline_is_a_table_like_any_other():
    for mean, excess, stop in PIPELINES:
        assert values(pipeline_backorders([mean], [excess], [stop])) == [alone(mean, excess, stop)]


@pytest.mark.parametrize("block", [64, 700, 1 << 14])
def test_a_pipelines_values_do_not_depend_on_the_others_their_order_or_the_blocks(monkeypatch, block):
    expected = {pipeline: table for pipeline, table in zip(PIPELINES, values(pipeline_backorders(*zip(*PIPELINES))))}
    rng = random.Random(4)
    monkeypatch.setattr(tails, "BLOCK", block)

    for count in (2, 7, len(PIPELINES)):
        some = rng.sample(PIPELINES, count)
        assert values(pipeline_backorders(*zip(*some))) == [expected[pipeline] for pipeline in some]


def test_no_block_holds_more_levels_than_it_may(monkeypatch):
    held = []

    def counted(original):
        return lambda *arguments: (log := original(*arguments), held.append(log.size))[0]

    for name in ("log_poissons", "log_negative_binomials"):
        monkeypatch.setattr(tails, name, counted(getattr(tails, name)))
    monkeypatch.setattr(tails, "BLOCK", 700)

    pipeline_backorders(*zip(*PIPELINES))

    assert len(held) > 5 and max(held) <= 700


def random_pipelines(rng: random.Random, count: int) -> list[tuple[float, float, int]]:
    pipelines = []
    for _ in range(count):
        mean, excess = 10 ** rng.uniform(-7, 4), rng.choice([0.0, 10 ** rng.uniform(-18, 2.5)])
        last = mean + rng.uniform(-6, 12) * math.sqrt(mean * (1 + excess)) + rng.choice([0, 10, 200])
        pipelines.append((mean, excess, max(1, math.ceil(last))))
    return pipelines


def test_random_pipelines_together_have_the_values_each_has_alone(monkeypatch):
    by_itself = []
    original = tails._alone
    monkeypatch.setattr(tails, "_alone", lambda row: (by_itself.append(row), original(row))[1])
    rng = random.Random(6)
    wide = 0

    for count in (3, 40, 300):
        pipelines = random_pipelines(rng, count)
        rows = [tails._row(0, *pipeline) for pipeline in pipelines]
        wide += sum(row.high - row.low > tails.BLOCK for row in rows)
        assert values(pipeline_backorders(*zip(*pipelines))) == [alone(*pipeline) for pipeline in pipelines]

    # only one that reads more than a block is computed by itself: the levels past the rows were enough for the others
    assert len(by_itself) == wide > 0


def test_a_pipeline_whose_tail_was_not_read_far_enough_is_computed_by_itself(monkeypatch):
    pipelines = [(20.0, 0.0, 40), (3.0, 6.0, 25), (1e4, 0.0, 40)]
    by_itself = []
    original = tails._alone
    monkeypatch.setattr(tails, "_alone", lambda row: (by_itself.append(row.index), original(row))[1])
    monkeypatch.setattr(tails, "_levels_to_settle", lambda *_: 3)

    tables = pipeline_backorders(*zip(*pipelines))

    # the third has no row above its mean, so no tail
    assert sorted(by_itself) == [0, 1]
    assert values(tables) == [alone(*pipeline) for pipeline in pipelines]


def test_a_rows_sums_take_nothing_from_its_right_end_on(monkeypatch):
    # what lies there is too small to show in a value, so the ends are moved: with each at its row `stop`, the
    # last row has nothing above it, also where a longer row makes the array go on
    monkeypatch.setattr(tails, "_right_ends", lambda log, mean, excess, split, stop, k: stop)

    tables = pipeline_backorders([4.0, 5.0, 6.0], [0.0, 0.0, 0.0], [8, 12, 20])

    assert [len(table.r) for table in tables] == [8, 12, 20]
    assert all(table.r[-1] == 0 and table.r[-2] > 0 and table.ebo[-1] == 0 for table in tables)


def peak(compute) -> int:
    tracemalloc.start()
    try:
        compute()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("long", [(5.0, 0.0, 100_000), (100_000.0, 0.5, 101_000), (8_000.0, 3.0, 15_000)])
def test_one_long_row_does_not_make_every_row_long(long):
    short = [(1.0 + 0.01 * i, 0.3 * (i % 2), 30 + i % 40) for i in range(300)]

    # the long table's own columns and the levels held at once; every row as long as it would be 36 to 240 MB a column
    assert peak(lambda: pipeline_backorders(*zip(*short, long))) < 30e6


def row_end(mean: float, excess: float, stop: int) -> int:
    """Where the right sums of rows 0..stop-1 start."""
    zero_from = tails._limits(mean, excess).zero_from
    return tails._right_end(
        lambda first, end: log_negative_binomial(mean, excess, first, end),
        0, stop, zero_from, lambda k: tails._ratio_from(mean, excess, k), zero_from,
    )  # fmt: skip


def test_memory_does_not_grow_with_how_far_the_sums_reach():
    # the first pipeline's tail adds something to its ten rows for more than a million levels
    assert row_end(40.0, 20_000.0, 10) > 1e6
    assert peak(lambda: pipeline_backorders([40.0, 3.0], [20_000.0, 0.0], [10, 10])) < 30e6


def test_groups_of_pipelines_are_computed_as_many_together_as_the_rows_allow(monkeypatch):
    groups = [[(4.0, 0.0, 10), (4.0, 0.5, 12)], [(2.0, 0.0, 10)], [(4.0, 0.0, 10), (4.0, 0.0, 10)], [(1.0, 0.1, 5)]]
    calls = []
    original = tails.pipeline_backorders
    monkeypatch.setattr(tails, "pipeline_backorders", lambda *columns: (calls.append(len(columns[0])), original(*columns))[1])
    expected = [[alone(*pipeline) for pipeline in group] for group in groups]

    assert [values(tables) for tables in grouped_backorders(groups)] == expected
    # the pipeline three have alike is computed once
    assert calls == [4]
    calls.clear()
    monkeypatch.setattr(tails, "GROUPED_ROWS", 30)
    assert [values(tables) for tables in grouped_backorders(groups)] == expected
    assert calls == [3, 2]
    assert list(grouped_backorders([])) == []
