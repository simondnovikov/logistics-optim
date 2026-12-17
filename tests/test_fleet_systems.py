import math
import random
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd
import pytest

from logistics_optim import availability
from logistics_optim.availability import fleet_systems
from logistics_optim.negative_binomial import decimal_log_negative_binomial

Site = tuple[float, float, int]


def stock_table(*rows: list[int]) -> pd.DataFrame:
    return pd.DataFrame([{f"stock_level_s{j}": s for j, s in enumerate(row)} for row in rows])


def by_definition(sites: list[Site], fleet: int) -> tuple[float, float]:
    """E[min(B, N)] and 1 - E[min(B, N)] / N from the whole distribution of each (mean, ratio,
    stock) site's backorders, in 60 digits."""
    with localcontext() as context:
        context.prec = 60
        total = [Decimal(1)]
        for mean, ratio, stock in sites:
            stop = stock + int(mean + 30 * math.sqrt(mean * ratio) + 60 * ratio) + 60
            p = [log.exp() for log in decimal_log_negative_binomial(Decimal(mean), Decimal(ratio), stop)]
            own = [sum(p[: stock + 1]), *p[stock + 1 :]]
            summed = [Decimal(0)] * (len(total) + len(own) - 1)
            for i, a in enumerate(total):
                for j, b in enumerate(own):
                    summed[i + j] += a * b
            total = summed
        down = sum(min(k, fleet) * value for k, value in enumerate(total))
        return float(down), float(1 - down / fleet)


@pytest.mark.parametrize("fleet", [1, 4, 30])
@pytest.mark.parametrize(
    "sites",
    [
        [(3.0, 1.0, 2)],
        [(3.0, 1.8, 14)],
        [(3.0, 1.0, 1), (2.0, 1.5, 4)],
        # many spares: the systems down are far below the rounding of 1
        [(1.0, 1.0, 14), (0.5, 1.2, 15)],
        # a deep shortage: so is the share up
        [(40.0, 1.0, 0), (30.0, 1.3, 1)],
        [(0.0, 1.0, 0), (2.0, 1.0, 3), (1.0, 2.0, 0)],
    ],
)
def test_the_systems_down_and_the_share_up_each_keep_their_relative_precision(sites, fleet):
    distributions = {f"s{j}": (mean, ratio) for j, (mean, ratio, _) in enumerate(sites)}

    (down,), (up,) = fleet_systems(distributions, stock_table([stock for *_, stock in sites]), fleet)

    expected_down, expected_up = by_definition(sites, fleet)
    assert down == pytest.approx(expected_down, rel=1e-12, abs=0)
    assert up == pytest.approx(expected_up, rel=1e-12, abs=0)


def test_the_share_up_stays_a_share_on_random_fleets():
    rng = random.Random(4)
    for _ in range(60):
        distributions = {
            f"s{j}": (10 ** rng.uniform(-3, 2.5), 1 + rng.choice([0.0, rng.random()])) for j in range(rng.randint(1, 4))
        }
        stock = stock_table(*[[rng.randint(0, 400) for _ in distributions] for _ in range(5)])
        down, up = fleet_systems(distributions, stock, fleet := rng.choice([1, 7, 300]))
        assert ((up >= 0) & (up <= 1)).all() and ((down >= 0) & (down <= fleet * (1 + 1e-12))).all()


def test_sites_with_the_same_pipeline_are_tabulated_once(monkeypatch):
    evaluated = []
    original = availability.negative_binomial_backorder_moments
    monkeypatch.setattr(
        availability,
        "negative_binomial_backorder_moments",
        lambda *values: (evaluated.append(values), original(*values))[1],
    )
    distributions = {"s0": (3.0, 1.0), "s1": (3.0, 1.5), "s2": (3.0, 1.0)}

    down, _ = fleet_systems(distributions, stock_table([1, 2, 5], [4, 0, 1]), 6)

    # up to the largest stock of the sites that share it, and the fleet
    assert sorted(evaluated) == [(3.0, 1.0, 0, 11), (3.0, 1.5, 0, 8)]
    assert down == pytest.approx([by_definition([(3.0, 1.0, a), (3.0, 1.5, b), (3.0, 1.0, c)], 6)[0] for a, b, c in [(1, 2, 5), (4, 0, 1)]])


def test_the_systems_down_reach_the_fleet_far_below_a_large_pipeline():
    down, up = fleet_systems({"s0": (5000.0, 1.0), "s1": (4000.0, 2.0)}, stock_table([0, 0]), 3)

    assert down.tolist() == [3.0] and up.tolist() == [0.0]
    assert np.isfinite(down).all()
