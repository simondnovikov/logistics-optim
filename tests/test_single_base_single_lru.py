import math
from decimal import Decimal, localcontext

import pandas as pd
import pytest
from e2e_helpers import write_end_to_end_outputs

from logistics_optim.models.single_base_single_lru import (
    SingleBaseSingleLRUInput,
    SingleBaseSingleLRURawInput,
    backorder_table,
    basket_for_availability_targets,
    basket_for_target,
    optimal_stock_level,
    resolve,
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


def test_table_matches_direct_computation(params):
    table = backorder_table(params)
    lam_t = params.arrival_rate * params.mean_repair_time
    for s in table.index:
        assert table.loc[s, "expected_backorders"] == pytest.approx(
            direct_ebo(lam_t, s), abs=1e-9
        )
        assert table.loc[s, "shortage_prob"] == pytest.approx(
            direct_shortage_prob(lam_t, s), abs=1e-9
        )


def paper_recursion(lam_t: float, s_max: int) -> pd.DataFrame:
    """Recursions (1.5), (1.7), (1.11) and (1.18) as printed, in 80-digit arithmetic so that
    neither exp(-lambda*T) nor the repeated subtractions lose anything."""
    with localcontext() as context:
        context.prec = 80
        lam = Decimal(lam_t)
        p = [(-lam).exp()]
        r = [1 - p[0]]
        ebo = [lam]
        vbo = [lam]
        for s in range(s_max):
            p.append(lam * p[s] / (s + 1))
            r.append(r[s] - p[s + 1])
            ebo.append(ebo[s] - r[s])
            vbo.append(vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s]))
        columns = {"p": p, "shortage_prob": r, "expected_backorders": ebo, "backorder_variance": vbo}
        return pd.DataFrame({name: [float(v) for v in values] for name, values in columns.items()})


@pytest.mark.parametrize(("lam_t", "s_max"), [(0.001, 15), (3.0, 40), (20.0, 80), (700.0, 1100), (708.0, 1100)])
def test_recursion_in_floats_matches_it_in_high_precision(lam_t, s_max):
    table = backorder_table(
        SingleBaseSingleLRUInput(arrival_rate=lam_t, mean_repair_time=1.0, unit_cost=1.0, max_stock_level=s_max)
    )
    expected = paper_recursion(lam_t, s_max)

    for column in expected.columns:
        assert table[column].to_numpy() == pytest.approx(expected[column].to_numpy(), rel=1e-9, abs=1e-9), column


@pytest.mark.parametrize("lam_t", [709.0, 1000.0, 1e6, 1e201])
def test_table_is_refused_where_the_recursion_cannot_start(lam_t):
    # a horizon this long could not be allocated: the refusal has to come first
    params = SingleBaseSingleLRUInput(
        arrival_rate=lam_t, mean_repair_time=1.0, unit_cost=1.0, max_stock_level=10**15, item_name="pump"
    )

    with pytest.raises(ValueError, match="pump: .* beyond the range of this recursion"):
        backorder_table(params)


def test_resolve_refuses_a_rate_that_is_not_finite_in_the_common_time_unit():
    raw = SingleBaseSingleLRURawInput(
        item_name="pump", arrival_rate=1e308, arrival_rate_time_unit="hour", mean_repair_time=1.0, unit_cost=1.0
    )

    with pytest.raises(ValueError, match="pump: .* not a finite number"):
        resolve(raw)


@pytest.mark.parametrize("field", ["arrival_rate", "mean_repair_time", "unit_cost"])
def test_final_input_rejects_non_finite_numbers(field):
    values = {"arrival_rate": 2.0, "mean_repair_time": 1.5, "unit_cost": 100.0, "max_stock_level": 5}

    with pytest.raises(ValueError, match="finite"):
        SingleBaseSingleLRUInput(**values | {field: float("inf")})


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


def test_basket_for_availability_targets(params):
    table = backorder_table(params.model_copy(update={"number_of_systems": 40}))
    targets = [0.80, 0.90, 0.95]
    baskets = basket_for_availability_targets(table, number_of_systems=40, availability_targets=targets)

    assert list(baskets.index) == targets
    for availability in targets:
        row = baskets.loc[availability]
        assert row["achieved_availability"] >= availability
        assert row["expected_backorders"] <= (1 - availability) * 40
    # higher availability targets should never be cheaper
    assert baskets["cumulative_cost"].is_monotonic_increasing


def test_basket_for_availability_targets_rejects_bad_input(params):
    table = backorder_table(params)
    with pytest.raises(ValueError):
        basket_for_availability_targets(table, number_of_systems=0, availability_targets=[0.9])
    with pytest.raises(ValueError):
        basket_for_availability_targets(table, number_of_systems=40, availability_targets=[])
    with pytest.raises(ValueError):
        basket_for_availability_targets(table, number_of_systems=40, availability_targets=[1.5])


def test_plots_return_figures(params):
    table = backorder_table(params)
    fig1 = plot_efficient_curve(table)
    fig2 = plot_metrics_vs_stock(table)
    assert fig1 is not None
    assert fig2 is not None


def test_raw_input_rejects_ambiguous_or_missing_arrival_rate_path():
    common = {"mean_repair_time": 10.0, "unit_cost": 8500.0}
    with pytest.raises(ValueError):
        SingleBaseSingleLRURawInput(**common)  # neither path given
    with pytest.raises(ValueError):
        SingleBaseSingleLRURawInput(  # both paths given
            **common,
            arrival_rate=1.0,
            utilization_per_system=6.0,
            mtbr_hours=1200.0,
            number_of_systems=40,
        )
    with pytest.raises(ValueError):
        SingleBaseSingleLRURawInput(  # derived path without number_of_systems
            **common,
            utilization_per_system=6.0,
            mtbr_hours=1200.0,
        )


def test_resolve_direct_arrival_rate_converts_units():
    raw = SingleBaseSingleLRURawInput(
        arrival_rate=7.0,
        arrival_rate_time_unit="week",
        mean_repair_time=240.0,
        mean_repair_time_unit="hour",
        unit_cost=8500.0,
        max_stock_level=15,
    )
    resolved = resolve(raw)
    assert resolved.arrival_rate == pytest.approx(1.0)  # 7/week == 1/day
    assert resolved.mean_repair_time == pytest.approx(10.0)  # 240h == 10 days
    assert resolved.max_stock_level == 15


def test_resolve_derived_arrival_rate_matches_formula():
    raw = SingleBaseSingleLRURawInput(
        number_of_systems=40,
        utilization_per_system=6.0,
        utilization_time_unit="day",
        mtbr_hours=1200.0,
        mean_repair_time=10.0,
        mean_repair_time_unit="day",
        unit_cost=8500.0,
    )
    resolved = resolve(raw)
    expected = 40 * 6.0 / 1200.0  # number_of_systems * utilization / MTBR, per day
    assert resolved.arrival_rate == pytest.approx(expected)
    assert resolved.number_of_systems == 40


def test_resolve_auto_computes_max_stock_level_when_omitted():
    raw = SingleBaseSingleLRURawInput(
        arrival_rate=2.0, mean_repair_time=1.5, unit_cost=100.0
    )
    resolved = resolve(raw)
    lam_t = resolved.arrival_rate * resolved.mean_repair_time
    table = backorder_table(resolved)
    # horizon should be generous enough that the tail is negligible
    assert table["shortage_prob"].iloc[-1] < 1e-6
    assert resolved.max_stock_level > lam_t


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: run the full raw -> resolve -> compute -> output
    pipeline and write real files under tests/e2e_output/ for hand
    inspection (input.csv, outputs.xlsx with one sheet per table, and PNG
    charts)."""
    raw = SingleBaseSingleLRURawInput(
        number_of_systems=40,
        utilization_per_system=6.0,
        utilization_time_unit="day",
        mtbr_hours=120.0,  # low enough that lambda*T=20 fails even the 80% target at s=0
        mean_repair_time=10.0,
        mean_repair_time_unit="day",
        unit_cost=8500.0,
        item_name="hydraulic_pump",
    )
    params = resolve(raw)
    table = backorder_table(params)
    baskets = basket_for_availability_targets(
        table, number_of_systems=raw.number_of_systems, availability_targets=[0.80, 0.90, 0.95]
    )

    output_dir = write_end_to_end_outputs(
        "single_base_single_lru",
        raw_input=pd.DataFrame([raw.model_dump()]),
        sheets={"backorder_table": table, "availability_targets": baskets},
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "metrics_vs_stock": plot_metrics_vs_stock(table),
        },
    )

    assert (output_dir / "input.csv").exists()
    assert (output_dir / "outputs.xlsx").exists()
    assert (output_dir / "efficient_curve.png").exists()
    assert (output_dir / "metrics_vs_stock.png").exists()
