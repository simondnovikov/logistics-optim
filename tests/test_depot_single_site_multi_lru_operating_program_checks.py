"""Model 9: precision, limits, and the checks made before and after the computation."""

import math
from decimal import Decimal
from functools import partial

import numpy as np
import pandas as pd
import pytest
from depot_single_site_multi_lru_operating_program_cases import (
    ONE_ITEM,
    ONE_PROGRAM,
    means_of,
    one,
    small,
)

from logistics_optim.checks import checks_frame
from logistics_optim.models.depot_multi_site_single_lru.compute import (
    VARIANCE_TOLERANCE,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    EXAMPLE,
    DepotSingleSiteMultiLRUOperatingProgramInput,
    LRUItem,
    OperatingPeriod,
    ProgramHours,
    analytic_shopping_list,
    check_computable,
    compute,
    depot_table,
    item_table,
    item_tables,
    log_confidence_columns,
    pipeline_means,
    postcheck,
    precompute,
    raised_precision_needed,
    resolve,
    table_rows,
    work,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    checks as model_9_checks,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    tables as model_9_tables,
)
from logistics_optim.models.single_site_single_lru import (
    SingleSiteSingleLRUInput,
    backorder_table,
)

# --- precision, limits and checks ---


def test_raised_precision_gives_the_same_list_up_to_rounding():
    params = small()
    doubles = analytic_shopping_list(params)
    decimals = analytic_shopping_list(params, raised_precision=True)

    assert doubles.filter(like="stock").equals(decimals.filter(like="stock"))
    assert decimals["availability"].tolist() == pytest.approx(doubles["availability"].tolist(), abs=1e-13)
    assert decimals["expected_backorders"].tolist() == pytest.approx(doubles["expected_backorders"].tolist(), abs=1e-12)


def peak(factor: float) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    program = [period.model_copy(update={"operating_hours_per_day": period.operating_hours_per_day * factor}) for period in ONE_PROGRAM]
    item = ONE_ITEM.model_copy(update={"max_stock_level": 3})
    return one().model_copy(update={"operating_program": program, "items": [item], "cost_cap": 3.0})


def test_a_large_pipeline_is_computed_in_doubles_as_at_raised_precision():
    # a site pipeline of 2,592 units with no depot stock: Pr(pipeline <= x) is below the range of a double
    params = peak(100.0)
    checks = precompute(None, params)
    table = analytic_shopping_list(params)
    raised = analytic_shopping_list(params, raised_precision=True)
    (item,) = params.items
    columns = log_confidence_columns(params.number_of_systems)

    assert sum(means_of(ONE_ITEM, params).values()) == pytest.approx(2592.0)
    assert all(check.level == "info" for check in checks)
    assert table.loc[0, "expected_backorders"] == pytest.approx(2592.0)
    assert table["expected_systems_down"].tolist() == pytest.approx([11.0] * 4)
    logs = item_table(params, item)[columns].to_numpy()
    assert (logs < -2000).all() and np.isfinite(logs).all()
    expected = item_table(params, item, raised_precision=True)[columns].to_numpy().astype(float)
    assert logs == pytest.approx(expected, rel=1e-14)
    # the benefits are differences of two such logarithms
    for column in ("scaled_marginal_value", "expected_backorders"):
        assert table[column].iloc[1:].tolist() == pytest.approx(raised[column].iloc[1:].tolist(), rel=1e-10), column


def test_a_pipeline_beyond_the_decimals_is_refused_only_at_raised_precision():
    params = peak(1e50)
    check_computable(params)
    precompute(None, params)
    analytic_shopping_list(params)

    for function in (check_computable, analytic_shopping_list, partial(precompute, None)):
        with pytest.raises(ValueError, match="lru: .* compute it without raised precision"):
            function(params, raised_precision=True)


def test_items_with_the_same_pipelines_share_a_table_computed_once(monkeypatch):
    params = resolve(EXAMPLE)
    first = params.items[0]
    same = first.model_copy(update={"item_name": "same", "unit_price": 3.5})
    deeper = first.model_copy(update={"item_name": "deeper", "max_stock_level": first.max_stock_level + 1})
    params = params.model_copy(update={"items": [first, same, deeper]})
    computed = []
    original = compute._item_table
    monkeypatch.setattr(
        model_9_tables, "_item_table", lambda p, item, *rest: (computed.append(item.item_name), original(p, item, *rest))[1]
    )

    tables = item_tables(params)

    assert computed == [first.item_name, "deeper"]
    pd.testing.assert_frame_equal(tables["same"], item_table(params, same))


def test_items_with_equal_pipelines_but_another_quantity_per_system_share_no_table():
    params = resolve(EXAMPLE)
    single = params.items[0].model_copy(update={"quantity_per_system": 1, "removals_per_operating_hour": 0.002})
    double = single.model_copy(update={"item_name": "double", "quantity_per_system": 2, "removals_per_operating_hour": 0.001})
    params = params.model_copy(update={"items": [single, double]})

    tables = item_tables(params)

    pd.testing.assert_frame_equal(tables["double"], item_table(params, double))
    assert tables["double"]["pipeline_mean"].tolist() == tables[single.item_name]["pipeline_mean"].tolist()
    assert (tables["double"]["log_confidence_1"] > tables[single.item_name]["log_confidence_1"]).any()


@pytest.mark.parametrize("top", [2, 60])
def test_the_bounds_work_counts_with_hold_at_every_depot_stock(top):
    params = resolve(EXAMPLE)
    hours = ProgramHours(params.operating_program)
    excesses = []
    for item in params.items:
        item = item.model_copy(update={"max_stock_level": top, "removals_per_operating_hour": 20 * item.removals_per_operating_hour})
        means = pipeline_means(item, hours, params.evaluation_day)
        least, ratio = compute._site_pipeline_bounds(params, means, top)
        depot = depot_table(params, item)
        local = means["site_repair"] + means["order_and_shipping"]
        mean = local + depot["expected_backorders"]
        excess = (depot["backorder_variance"] - depot["expected_backorders"]) / mean
        assert (mean >= least * (1 - 1e-12)).all() and (1 + excess <= ratio).all(), item.item_name
        excesses.append(excess.max())
    assert max(excesses) > 0.01


def test_confidences_next_to_1_keep_their_distance_from_it():
    # ln(1 - x) of an x of 1e-20 and less is x itself, where ln of the rounded confidence is 0
    params = resolve(EXAMPLE)
    item = params.items[0].model_copy(update={"max_stock_level": 60})
    columns = log_confidence_columns(params.number_of_systems)

    logs = item_table(params, item)[columns].to_numpy()
    expected = item_table(params, item, raised_precision=True)[columns].to_numpy()

    assert -1e-40 < logs[-1, -1] < 0
    resolved = expected.astype(float) < -1e-35
    assert logs[resolved] == pytest.approx(expected[resolved].astype(float), rel=1e-11, abs=0)


def test_a_pipeline_mean_beyond_a_double_is_refused_and_an_empty_one_is_0_however_long():
    item = ONE_ITEM.model_copy(update={"depot_repair_share": 1.0, "site_repair_turnaround_time": 10**12})
    params = one().model_copy(
        update={"items": [item], "operating_program": [OperatingPeriod(from_day=0, operating_hours_per_day=1e300)]}
    )
    assert means_of(item, params)["site_repair"] == 0.0

    beyond = params.model_copy(update={"items": [item.model_copy(update={"order_and_shipping_time": 10**11})]})
    with pytest.raises(ValueError, match="beyond the range of a double"):
        precompute(None, beyond)
    with pytest.raises(ValueError, match="beyond the range of a double"):
        analytic_shopping_list(beyond)


def test_finite_means_whose_sum_is_beyond_a_double_are_refused_naming_the_item():
    item = ONE_ITEM.model_copy(
        update={
            "removals_per_operating_hour": 1.0,
            "depot_repair_share": 0.5,
            "site_repair_turnaround_time": 2,
            "order_and_shipping_time": 2,
            "depot_repair_and_transit_time": 2,
            "max_stock_level": 0,
        }
    )
    params = one().model_copy(
        update={"items": [item], "operating_program": [OperatingPeriod(from_day=0, operating_hours_per_day=1e308)]}
    )

    assert all(math.isfinite(mean) for mean in means_of(item, params).values())
    for refused in (precompute, lambda _, p: analytic_shopping_list(p)):
        with pytest.raises(ValueError, match="lru: .* beyond the range of a double"):
            refused(None, params)
    assert work(params) == math.inf
    assert not raised_precision_needed(params, item)
    assert raised_precision_needed(params, item, raised_precision=True)


@pytest.mark.parametrize(("depot_repair_share", "pipeline", "mean"), [(0.0, "site_repair", 3e8), (1e-310, "order_and_shipping", 2e-302)])
def test_a_finite_mean_is_not_refused_where_its_hours_are_beyond_a_double(depot_repair_share, pipeline, mean):
    item = ONE_ITEM.model_copy(
        update={"removals_per_operating_hour": 1e-300, "depot_repair_share": depot_repair_share, "site_repair_turnaround_time": 3, "max_stock_level": 0}
    )
    params = one().model_copy(
        update={"items": [item], "operating_program": [OperatingPeriod(from_day=0, operating_hours_per_day=1e308)]}
    )

    assert ProgramHours(params.operating_program)(1, 3) == math.inf
    assert means_of(item, params)[pipeline] == pytest.approx(mean, rel=1e-15)
    check_computable(params)


def test_postcheck_reports_availability_below_zero_as_the_sources_count():
    params = peak(20.0)
    table = analytic_shopping_list(params)
    checks = postcheck(params, table)

    (below,) = [check for check in checks if "below 0" in check.finding]
    assert below.level == "warning" and not below.suggests_raised_precision
    assert table["availability"].iloc[0] == pytest.approx(1 - 11 / 10)


def test_a_warning_of_availability_below_zero_alone_leaves_the_record_that_all_is_in_range_in_front():
    params = peak(20.0)

    in_range, *others = postcheck(params, analytic_shopping_list(params))

    assert in_range.level == "info" and "is within its valid range" in in_range.finding
    assert [check.finding.split(" in ")[0] for check in others if check.level == "warning"] == ["availability is below 0"]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_postcheck_finds_no_residue_in_the_example(raised_precision):
    params = resolve(EXAMPLE)
    table = analytic_shopping_list(params, raised_precision=raised_precision)

    assert [check.level for check in postcheck(params, table, raised_precision=raised_precision)] == ["info"]


def depot_only(removals_per_operating_hour: float, max_stock_level: int) -> DepotSingleSiteMultiLRUOperatingProgramInput:
    """One item every removed unit of which goes to the depot, with no order and
    shipping time: the site's pipeline is the depot's backorders alone."""
    item = LRUItem(
        item_name="a",
        unit_price=1.0,
        removals_per_operating_hour=removals_per_operating_hour,
        depot_repair_share=1.0,
        site_repair_turnaround_time=1,
        order_and_shipping_time=0,
        depot_repair_and_transit_time=20,
        max_stock_level=max_stock_level,
    )
    return DepotSingleSiteMultiLRUOperatingProgramInput(
        items=[item],
        operating_program=[OperatingPeriod(from_day=0, operating_hours_per_day=1.0)],
        evaluation_day=40,
        number_of_systems=1,
        cost_cap=1e9,
    )


def test_where_the_depot_variance_equals_its_mean_the_poisson_limit_is_used_and_not_recorded():
    # a depot pipeline of 2e-17 units: its backorders' variance and mean are equal as doubles
    params = depot_only(1e-18, 5)
    item = params.items[0]
    table = analytic_shopping_list(params)
    depot = depot_table(params, item)
    depot_stock = int(table["stock_level_a_depot"].iloc[-1])
    ebo, vbo = depot.loc[depot_stock, ["expected_backorders", "backorder_variance"]]
    assert depot_stock > 0 and ebo > 0 and vbo == ebo

    site = compute.site_table(params, item, depot_stock, ebo, vbo, 3)
    poisson = SingleSiteSingleLRUInput(demand_rate=ebo, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=3)
    pd.testing.assert_series_equal(
        site["expected_backorders"], backorder_table(poisson)["expected_backorders"], check_names=False
    )
    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_postcheck_flags_a_depot_variance_below_its_mean_where_the_site_falls_back_to_the_poisson():
    # at raised precision the depot's recursions leave residue at deep depot stock
    params = depot_only(1e-7, 10)
    item = params.items[0]
    table = analytic_shopping_list(params, raised_precision=True)
    depot = depot_table(params, item, raised_precision=True)
    stock = table.loc[7, "stock_level_a_depot"]
    ebo, vbo = depot.loc[stock, ["expected_backorders", "backorder_variance"]]
    assert stock > 0 and 0 < vbo < ebo - Decimal(VARIANCE_TOLERANCE) * ebo
    assert item_table(params, item, raised_precision=True).loc[7, "pipeline_mean"] > 0
    assert compute._site_excess(params, stock, ebo, ebo, vbo) == 0

    checks = postcheck(params, table, raised_precision=True)

    (under,) = [check for check in checks if "depot's backorder variance" in check.finding]
    assert under.item == "a" and under.level == "warning" and not under.suggests_raised_precision
    assert under.finding.startswith("The depot's backorder variance of a is below its expected backorders")
    assert "in 1 of 11 rows" in under.finding and "the first at step 7" in under.finding
    assert "50-digit" in under.decision and "without raised precision" in under.decision
    assert "full availability" not in under.decision
    metric = params.model_copy(update={"approximation": "metric"})
    assert not [check for check in postcheck(metric, table, raised_precision=True) if "depot's" in check.finding]
    # the decision's remedy: in doubles the same input has no such row
    doubles = analytic_shopping_list(params)
    assert not [check for check in postcheck(params, doubles) if "depot's" in check.finding]


@pytest.mark.parametrize("variance", [0.5, -0.5])
def test_in_doubles_a_depot_variance_below_its_mean_or_zero_is_recorded_without_suggesting_raised_precision(
    monkeypatch, variance
):
    params = small()
    table = analytic_shopping_list(params)
    stock = int(table["stock_level_a_depot"].max())
    assert stock > 0
    original = compute._depot_table

    def depot_with_residue(item, means, in_decimal):
        depot = original(item, means, in_decimal)
        if item.item_name == "a":
            depot.loc[stock, "backorder_variance"] = variance * abs(depot.loc[stock, "expected_backorders"])
        return depot

    for module in (model_9_checks, model_9_tables):
        monkeypatch.setattr(module, "_depot_table", depot_with_residue)

    (under,) = [check for check in postcheck(params, table) if "depot's backorder variance" in check.finding]
    rows = int((table["stock_level_a_depot"] == stock).sum())
    assert under.item == "a" and f"in {rows} of {len(table)} rows" in under.finding
    assert under.level == "warning" and not under.suggests_raised_precision
    assert "Raised precision would not remove it" in under.decision


def test_postcheck_reports_residue_in_doubles_with_raised_precision_as_the_remedy():
    params = resolve(EXAMPLE)
    table = analytic_shopping_list(params)
    table.loc[5, "expected_backorders"] = -1e-15

    checks = postcheck(params, table)

    assert checks and all(check.level == "warning" and check.suggests_raised_precision for check in checks)
    assert not any(check.suggests_raised_precision for check in postcheck(params, table, raised_precision=True))


def test_postcheck_reports_availability_falling_at_a_step():
    params = small()
    table = analytic_shopping_list(params)
    table.loc[5, "availability"] = table.loc[4, "availability"] - 0.01

    (fall,) = [check for check in postcheck(params, table) if "goes down by more than" in check.finding]
    assert fall.level == "warning" and "step 5" in fall.finding


def test_precompute_records_paths_pipelines_precision_and_approximation():
    params = resolve(EXAMPLE)
    checks = checks_frame(precompute(EXAMPLE, params))

    assert set(checks["level"]) == {"info"}
    assert checks["item"].tolist().count("radar") == 3
    assert "day 10" in checks.loc[checks["item"] == "radar", "finding"].iloc[1]
    assert checks["finding"].iloc[-1] == "The approximation is vari-metric."


def test_work_and_table_rows_need_no_computation():
    params = resolve(EXAMPLE)

    assert table_rows(params) == len(analytic_shopping_list(params))
    assert 0 < work(params) < work(params, raised_precision=True)
    assert work(params.model_copy(update={"number_of_systems": 400})) > work(params)
