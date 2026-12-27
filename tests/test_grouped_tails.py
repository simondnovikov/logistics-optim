"""Many pipelines computed together have the values that each has alone."""

import math
import random
import tracemalloc

import pytest
from test_tails import NEGATIVE_BINOMIALS

from logistics_optim import tails
from logistics_optim.negative_binomial import log_negative_binomial
from logistics_optim.tails import (
    grouped_backorders,
    negative_binomial_backorder_moments,
    pipeline_backorders,
)

# mean, excess and how many rows from stock 0: every distribution of `NEGATIVE_BINOMIALS`, Poisson ones (an excess of at most 0),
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
