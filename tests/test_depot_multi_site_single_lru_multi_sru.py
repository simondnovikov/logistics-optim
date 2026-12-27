import math
import tracemalloc
from decimal import Decimal

import pandas as pd
import pytest
from depot_multi_site_single_lru_multi_sru_cases import (
    Stock,
    all_points,
    cost_of,
    direct_depot_ebo,
    direct_ebo,
    direct_systems_down,
    on_southwest_boundary,
    poisson_ebo,
    small,
    stock_of,
)
from e2e_helpers import write_end_to_end_outputs

from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    EXAMPLE,
    DepotMultiSiteSingleLRUMultiSRUInput,
    Site,
    analytic_efficient_curve,
    basket_for_availability_targets,
    depot_curves,
    depot_solutions,
    resolve,
    site_curve,
    sru_solutions,
    systems_down,
    workshop_input,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru.plots import (
    plot_efficient_curve,
    plot_stock_levels,
)
from logistics_optim.models.single_site_single_lru_multi_sru import SRU
from logistics_optim.models.single_site_single_lru_multi_sru import (
    sru_solutions as model_4_sru_solutions,
)


def test_step_1_is_model_4s_sru_solutions_for_the_depots_workshop():
    params = small()

    pd.testing.assert_frame_equal(sru_solutions(params), model_4_sru_solutions(workshop_input(params)))
    assert workshop_input(params).repair_turnaround_time_sru_in_stock == 1.0


def test_step_2_is_the_depots_backorders_over_every_depot_stock_of_every_sru_solution():
    params = small()
    solutions = sru_solutions(params)
    curves = list(depot_curves(params))

    assert len(curves) == len(solutions)
    for (step, solution), curve in zip(solutions.iterrows(), curves, strict=True):
        srus = (int(solution["stock_level_a"]), int(solution["stock_level_b"]))
        sru_cost = solution["cumulative_cost"]
        # every depot stock the cap leaves after the SRUs, and no more
        assert curve["stock_level_depot"].tolist() == list(range(math.floor(params.cost_cap - sru_cost) + 1))
        assert (curve["sru_step"] == step).all()
        for _, row in curve.iterrows():
            depot_ebo = direct_depot_ebo(params, srus, int(row["stock_level_depot"]))
            assert row["depot_expected_backorders"] == pytest.approx(depot_ebo, rel=1e-12, abs=1e-14)
            # (5.5): the sites hold nothing, so their backorders are their whole pipelines
            assert row["expected_backorders"] == pytest.approx(1.5 * 0.5 + depot_ebo, rel=1e-12)
            assert row["cumulative_cost"] == sru_cost + row["stock_level_depot"]


def test_step_2s_efficient_solutions_are_the_boundary_of_its_curves():
    table = depot_solutions(small())
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))

    assert table["efficient"].tolist() == [on_southwest_boundary(points, x, y) for x, y in points]


def test_step_3_is_the_best_split_of_every_number_of_site_spares():
    params = small()
    step_2 = depot_solutions(params)

    for _, solution in step_2[step_2["efficient"]].iterrows():
        curve = site_curve(params, solution)
        srus, depot, _ = stock_of(curve.iloc[0], params)
        spares = math.floor(params.cost_cap - cost_of(params, (srus, depot, (0, 0))))
        assert len(curve) == spares + 1
        for k, row in curve.iterrows():
            assert sum(stock_of(row, params)[2]) == k
            best = min(direct_ebo(params, (srus, depot, (n, k - n))) for n in range(k + 1))
            assert row["expected_backorders"] == pytest.approx(best, rel=1e-10, abs=1e-14)
            assert row["cumulative_cost"] == pytest.approx(cost_of(params, stock_of(row, params)))


def test_every_row_is_the_least_backorders_over_step_2s_efficient_depot_stocks():
    """Each row, at its SRU solution and total LRU stock, has the least of
    Step 3's backorders over the depot stocks Step 2 found efficient for
    that SRU solution."""
    params = small()
    step_2 = depot_solutions(params)
    efficient = step_2[step_2["efficient"]]
    table = analytic_efficient_curve(params)

    for _, row in table.iterrows():
        srus, depot, sites = stock_of(row, params)
        total = depot + sum(sites)
        depots = efficient.loc[efficient["sru_step"] == row["sru_step"], "stock_level_depot"]
        assert depot in depots.tolist()
        best = min(
            direct_ebo(params, (srus, d, (n, total - d - n))) for d in depots if d <= total for n in range(total - d + 1)
        )
        assert row["expected_backorders"] == pytest.approx(best, rel=1e-10, abs=1e-14)
        assert row["expected_backorders"] == pytest.approx(direct_ebo(params, (srus, depot, sites)), rel=1e-10)
    keys = list(zip(table["sru_step"], table.filter(regex="stock_level_(depot|n|s)$").sum(axis=1), strict=True))
    assert len(keys) == len(set(keys))


def test_efficient_flag_is_the_boundary_of_the_computed_points():
    table = analytic_efficient_curve(small(lru_cost=2.0, cost_cap=6.0))
    points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))

    assert table["efficient"].tolist() == [on_southwest_boundary(points, x, y) for x, y in points]
    assert table["efficient"].iloc[0]
    assert (table["cumulative_cost"].diff().dropna() >= 0).all()


def test_points_repeated_on_two_curves_do_not_keep_later_points_efficient():
    """With no repair or transit time to the depot and an SRU costing what
    the LRU costs, a spare of either at the depot lowers the backorders
    alike, so many points occur on two of Step 2's curves; a point is
    efficient exactly when it lies on the boundary of all the points."""
    params = DepotMultiSiteSingleLRUMultiSRUInput(
        depot_unit_price=1.0,
        repair_turnaround_time_sru_in_stock=0.0,
        transit_time_site_to_depot=0.0,
        transit_time_depot_to_site=0.4,
        sites=[
            Site(site_name="b0", demand_rate=1.0, unit_price=1.0),
            *(Site(site_name=f"b{i}", demand_rate=0.3, unit_price=1.0) for i in (1, 2, 3)),
        ],
        srus=[SRU(sru_name="s0", demand_rate=0.7, repair_turnaround_time=0.5, unit_price=1.0)],
        cost_cap=10.0,
    )
    for table in [depot_solutions(params), analytic_efficient_curve(params)]:
        points = list(zip(table["cumulative_cost"], table["expected_backorders"], strict=True))
        reference = pd.Series([on_southwest_boundary(points, x, y) for x, y in points], index=table.index)
        # Step 2's curves flatten onto the sites' transit backorders, 0.76, within rounding;
        # above that the reference's absolute tolerance of 1e-12 cannot blur two points at one cost
        resolved = table["expected_backorders"] > 0.76 + 1e-9
        assert table.loc[resolved, "efficient"].tolist() == reference[resolved].tolist()
        assert not (table["efficient"] & ~reference).any()
    assert depot_solutions(params).duplicated(["cumulative_cost", "expected_backorders"]).any()


def efficient_stocks(params: DepotMultiSiteSingleLRUMultiSRUInput) -> tuple[set[Stock], set[Stock], dict]:
    """The stocks the heuristic computes, those it marks efficient, and
    every stock within the cap with its (cost, F)."""
    table = analytic_efficient_curve(params)
    computed = {stock_of(row, params) for _, row in table.iterrows()}
    found = {stock_of(row, params) for _, row in table[table["efficient"]].iterrows()}
    return computed, found, all_points(params)


def test_on_this_input_the_efficient_points_are_the_brute_force_boundary():
    """The source promises no more than a very good approximation in most
    cases; on this input, with unequal SRU prices, its heuristic finds every
    efficient solution of the brute-force boundary, and marks no other."""
    params = small()
    _, found, brute = efficient_stocks(params)
    every = list(brute.values())

    assert found == {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)}


def test_step_3_buys_where_the_backorders_drop_most_per_price_until_the_cap():
    """With a price per site, Step 3 is still Model 2's marginal allocation:
    each step buys a spare at the site whose expected backorders drop most
    per unit of its price, and the curve ends before the first step whose
    cost is over the cap."""
    params = small(site_costs=(2.0, 1.0), cost_cap=10.0)
    step_2 = depot_solutions(params)

    for _, solution in step_2[step_2["efficient"]].iterrows():
        curve = site_curve(params, solution)
        srus, depot, _ = stock_of(curve.iloc[0], params)
        depot_ebo = direct_depot_ebo(params, srus, depot)
        means = {site.site_name: site.demand_rate * (0.5 + depot_ebo / 1.5) for site in params.sites}
        prices = {site.site_name: site.unit_price for site in params.sites}
        stock = {"n": 0, "s": 0}
        for _, row in curve.iterrows():
            assert stock_of(row, params) == (srus, depot, (stock["n"], stock["s"]))
            assert row["expected_backorders"] == pytest.approx(direct_ebo(params, stock_of(row, params)), rel=1e-10)
            assert row["cumulative_cost"] == pytest.approx(cost_of(params, stock_of(row, params)))
            drop = {
                name: (poisson_ebo(means[name], level) - poisson_ebo(means[name], level + 1)) / prices[name]
                for name, level in stock.items()
            }
            stock[max(drop, key=drop.get)] += 1
        assert cost_of(params, (srus, depot, (stock["n"], stock["s"]))) > params.cost_cap


def test_step_2_can_rule_out_the_depot_stock_of_an_efficient_solution():
    """With no SRU stock, Step 2 finds only none and three spare LRUs at the
    depot efficient, with none at the sites, so Step 3 never puts a spare
    at a site on top of two at the depot; the stock (no SRU, 2 at the
    depot, 1 at site n), a vertex of the brute-force boundary, is never
    computed, and the curve marks efficient the point of the same cost
    with all three at the depot, which lies above that boundary."""
    params = small(lru_cost=2.0, cost_cap=6.0)
    computed, found, brute = efficient_stocks(params)
    every = list(brute.values())

    missed = {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)} - computed
    assert missed == {((0, 0), 2, (1, 0))}
    step_2 = depot_solutions(params)
    no_srus = step_2[step_2["sru_step"] == 0]
    assert no_srus.loc[no_srus["efficient"], "stock_level_depot"].tolist() == [0, 3]
    assert [stock for stock in found if not on_southwest_boundary(every, *brute[stock])] == [((0, 0), 3, (0, 0))]


def test_step_1_can_rule_out_the_sru_stock_of_an_efficient_solution():
    """As in Model 4: with b at 2 and a at 1, Model 2's marginal allocation
    buys b before a second a, so the SRU stock (2 a, 0 b) is not one of
    Step 1's solutions, and the efficient stock (2 a, 2 at the depot, 1 at
    site n) is never computed."""
    params = small(lru_cost=2.0, cost_cap=8.0)
    computed, _, brute = efficient_stocks(params)
    every = list(brute.values())

    missed = {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)} - computed
    assert missed == {((2, 0), 2, (1, 0))}
    assert (2, 0) not in set(map(tuple, sru_solutions(params)[["stock_level_a", "stock_level_b"]].to_numpy().tolist()))


def test_step_3_can_miss_what_the_rest_of_the_cap_buys_at_a_cheaper_site():
    """With unequal site prices, Step 3 has Step 1's kind of miss: Model 2's
    marginal allocation ends at the first step over the cap. From Step 2's
    efficient solution of one a, one b and no spare at the depot, it buys a
    spare at s (price 1), then one at n (price 2), and would then buy a
    second at n, at a total cost of 7, over the cap of 6; a second at s,
    which the cap still pays for, is never tried. The stock (one a, one b,
    one at n and two at s), a vertex of the brute-force boundary, is never
    computed, and the curve marks efficient the point of the same cost with
    two at n and one at s, which lies above that boundary."""
    params = small(lru_cost=2.0, site_costs=(2.0, 1.0), cost_cap=6.0, b_cost=1.0)
    computed, found, brute = efficient_stocks(params)
    every = list(brute.values())

    reached = {brute[stock] for stock in computed}
    boundary = {stock for stock, (x, y) in brute.items() if on_southwest_boundary(every, x, y)}
    # a and b have the same price and pipeline, so a stock with b for a reaches the same point
    assert {stock for stock in boundary - computed if brute[stock] not in reached} == {((1, 1), 0, (1, 2))}
    step_2 = depot_solutions(params)
    solution = step_2[step_2["efficient"] & (step_2["sru_step"] == 2) & (step_2["stock_level_depot"] == 0)].iloc[0]
    curve = site_curve(params, solution)
    assert curve[["stock_level_n", "stock_level_s"]].to_numpy().tolist() == [[0, 0], [0, 1], [1, 1]]
    assert [stock for stock in found if not on_southwest_boundary(every, *brute[stock])] == [((1, 0), 0, (2, 1))]


def test_example_needs_stock_at_the_depot_every_site_and_of_every_sru_for_the_lowest_target():
    params = resolve(EXAMPLE)
    table = analytic_efficient_curve(params)

    lowest = basket_for_availability_targets(table, [0.80]).iloc[0]

    assert table.loc[0, "expected_backorders"] / EXAMPLE.number_of_systems > 0.2
    for column in ["stock_level_depot", "stock_level_north", "stock_level_south", "stock_level_east"]:
        assert lowest[column] > 0, column
    for sru in params.srus:
        assert lowest[f"stock_level_{sru.sru_name}"] > 0, sru.sru_name


def test_availability_baskets_are_the_cheapest_solution_meeting_each_target():
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 10})
    table = analytic_efficient_curve(params)

    baskets = basket_for_availability_targets(table, [0.8, 0.9, 0.95])

    for target, basket in baskets.iterrows():
        meeting = table[table["availability"] >= target]
        assert basket["cumulative_cost"] == meeting["cumulative_cost"].min()
        assert basket["solution"] == meeting.index[0]
        assert basket["achieved_availability"] == table.loc[basket["solution"], "availability"]


def test_availability_is_the_whole_fleets_expected_share_of_systems_up():
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 2})

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        down = direct_systems_down(params, stock_of(row, params), 2)
        assert row["availability"] == pytest.approx(1 - down / 2, rel=1e-9, abs=1e-12), solution
    assert table["availability"].between(0, 1).all()
    assert (table["availability"] > 1 - table["expected_backorders"] / 2 + 0.05).any()
    assert "availability" not in analytic_efficient_curve(small(cost_cap=12.0)).columns


@pytest.mark.parametrize("fleet", [1, 4, 30])
def test_availability_with_one_site_is_its_expected_share_of_systems_up(fleet):
    model = small(cost_cap=12.0)
    params = model.model_copy(update={"sites": model.sites[:1], "number_of_systems": fleet})

    table = analytic_efficient_curve(params)

    for solution, row in table.iterrows():
        down = direct_systems_down(params, stock_of(row, params), fleet)
        assert row["availability"] == pytest.approx(1 - down / fleet, rel=1e-9, abs=1e-12), solution


def test_systems_down_with_one_site_holds_no_table_as_long_as_the_fleet():
    model = small(cost_cap=3.0)
    params = model.model_copy(update={"sites": model.sites[:1], "number_of_systems": 200_000})
    table = analytic_efficient_curve(params.model_copy(update={"number_of_systems": None}))

    tracemalloc.start()
    try:
        down = systems_down(params, table)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    # a site table 200,000 rows longer takes tens of megabytes
    assert peak < 5_000_000
    # EBO(s) - EBO(s + N) keeps the continued recursion's rounding residue, which adds up over the N levels
    assert [float(value) for value in down] == pytest.approx(table["expected_backorders"].tolist(), abs=200_000 * 1e-15)


def test_availability_at_raised_precision_agrees_with_doubles():
    params = small(cost_cap=12.0).model_copy(update={"number_of_systems": 2})

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert raised["availability"].dtype == float
    assert raised["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)
    assert all(isinstance(value, Decimal) for value in systems_down(params, raised, raised_precision=True))


def test_raised_precision_agrees_with_doubles():
    params = small(cost_cap=12.0)

    doubles = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    pd.testing.assert_frame_equal(doubles.drop(columns="expected_backorders"), raised.drop(columns="expected_backorders"))
    assert raised["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), rel=1e-12)


def test_plots_return_figures():
    table = analytic_efficient_curve(small())

    assert plot_efficient_curve(table).axes[0].get_ylabel() == "Expected backorders at the sites"
    labels = [line.get_label() for line in plot_stock_levels(table).axes[0].get_lines()]
    assert labels == ["depot", "n", "s", "a", "b"]


def test_end_to_end_pipeline_generates_inspectable_outputs():
    """Mandatory final test: raw -> resolve -> the SRU solutions (Step 1),
    the depot's curves and their hull (Step 2), the sites' allocation for
    each efficient one and the efficient curve (Step 3) -> outputs, written
    to real files for hand inspection."""
    raw_input = EXAMPLE
    params = resolve(raw_input)
    table = analytic_efficient_curve(params)
    baskets = basket_for_availability_targets(
        table, availability_targets=[0.80, 0.90, 0.95]
    )
    step_2 = depot_solutions(params)

    output_dir = write_end_to_end_outputs(
        "depot_multi_site_single_lru_multi_sru",
        raw_input=pd.concat(
            [
                pd.DataFrame([site.model_dump() for site in raw_input.sites]).add_prefix("site_"),
                pd.DataFrame([sru.model_dump() for sru in raw_input.srus]).add_prefix("sru_"),
            ],
            axis=1,
        ).assign(
            **{f"lru_{k}": v for k, v in raw_input.items[0].model_dump().items()},
            **raw_input.model_dump(exclude={"items", "sites", "srus"}),
        ),
        sheets={
            "efficient_curve": table,
            "availability_targets": baskets,
            "sru_solutions": sru_solutions(params),
            "depot_solutions": step_2,
        },
        figures={
            "efficient_curve": plot_efficient_curve(table),
            "stock_levels": plot_stock_levels(table),
        },
    )

    for name in ("input.csv", "outputs.xlsx", "efficient_curve.png", "stock_levels.png"):
        assert (output_dir / name).exists()
