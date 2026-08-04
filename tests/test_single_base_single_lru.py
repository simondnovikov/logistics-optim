import math

import pytest

from logistics_optim.models.single_base_single_lru import (
    SingleBaseSingleLRUInput,
    backorder_table,
    basket_for_target,
    optimal_stock_level,
)
from logistics_optim.models.single_base_single_lru.plots import (
    plot_efficient_curve,
    plot_metrics_vs_stock,
)


def direct_pmf(lam_t: float, k: int) -> float:
    return math.exp(k * math.log(lam_t) - lam_t - math.lgamma(k + 1))


def direct_ebo(lam_t: float, s: int, n_terms: int = 60) -> float:
    return sum((k - s) * direct_pmf(lam_t, k) for k in range(s + 1, s + n_terms))


def direct_shortage_prob(lam_t: float, s: int, n_terms: int = 60) -> float:
    return sum(direct_pmf(lam_t, k) for k in range(s + 1, s + n_terms))


@pytest.fixture
def params() -> SingleBaseSingleLRUInput:
    return SingleBaseSingleLRUInput(
        arrival_rate=2.0,
        mean_repair_time=1.5,
        unit_cost=100.0,
        max_stock_level=20,
        item_name="engine",
    )


def test_recursion_matches_direct_computation(params):
    table = backorder_table(params)
    lam_t = params.arrival_rate * params.mean_repair_time
    for s in table.index:
        assert table.loc[s, "expected_backorders"] == pytest.approx(
            direct_ebo(lam_t, s), abs=1e-9
        )
        assert table.loc[s, "shortage_prob"] == pytest.approx(
            direct_shortage_prob(lam_t, s), abs=1e-9
        )


def test_ebo_is_decreasing_and_nonnegative(params):
    table = backorder_table(params)
    ebo = table["expected_backorders"]
    assert (ebo >= 0).all()
    assert (ebo.diff().dropna() <= 0).all()


def test_cumulative_cost_and_columns(params):
    table = backorder_table(params)
    assert list(table["cumulative_cost"]) == [params.unit_cost * s for s in table.index]
    assert (table["item"] == "engine").all()
    assert table.loc[0, "expected_backorders"] == pytest.approx(
        params.arrival_rate * params.mean_repair_time
    )


def test_optimal_stock_level_matches_proposition_1_1(params):
    table = backorder_table(params)
    q = 50.0  # cost per grounded aircraft
    s_hat = optimal_stock_level(table, backorder_cost=q)
    threshold = params.unit_cost / q
    assert table.loc[s_hat, "shortage_prob"] <= threshold
    if s_hat > 0:
        assert table.loc[s_hat - 1, "shortage_prob"] >= threshold


def test_optimal_stock_level_rejects_out_of_range(params):
    table = backorder_table(params)
    with pytest.raises(ValueError):
        optimal_stock_level(table, backorder_cost=1e20)


def test_basket_for_target_ebo(params):
    table = backorder_table(params)
    target = 0.05
    row = basket_for_target(table, target_ebo=target)
    assert row["expected_backorders"] <= target
    s = int(row.name)
    if s > 0:
        assert table.loc[s - 1, "expected_backorders"] > target


def test_basket_for_target_budget(params):
    table = backorder_table(params)
    budget = 350.0
    row = basket_for_target(table, budget=budget)
    assert row["cumulative_cost"] <= budget


def test_basket_for_target_requires_a_target(params):
    table = backorder_table(params)
    with pytest.raises(ValueError):
        basket_for_target(table)


def test_plots_return_figures(params):
    table = backorder_table(params)
    fig1 = plot_efficient_curve(table)
    fig2 = plot_metrics_vs_stock(table)
    assert fig1 is not None
    assert fig2 is not None
