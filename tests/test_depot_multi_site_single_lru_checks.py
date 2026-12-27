"""Model 3: the raw input, precision, and the checks made before and after the computation."""

import math
import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from depot_multi_site_single_lru_cases import direct_site_ebo, small
from pydantic import ValidationError

from logistics_optim.models.depot_multi_site_single_lru import (
    EXAMPLE,
    DepotMultiSiteSingleLRURawInput,
    ItemRawInput,
    Site,
    SiteRawInput,
    analytic_efficient_curve,
    compute,
    fixed_depot_solutions,
    max_total_stock,
    postcheck,
    precompute,
    resolve,
    site_tables,
    table_rows,
    work,
)
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError


def test_precompute_records_double_precision_and_the_approximation():
    checks = precompute(None, small())

    assert [(check.item, check.level) for check in checks] == [("all", "info"), ("all sites", "info")]
    assert checks[0].decision == "The computation is run in double precision."
    assert "VARI-METRIC" in checks[1].decision
    assert "METRIC" in precompute(None, small("metric"))[1].decision


def test_precompute_records_raised_precision_on_request():
    (check, _) = precompute(None, small(), raised_precision=True)

    assert (check.finding, check.level) == ("Raised precision was requested.", "info")


def test_a_large_pipeline_is_computed_in_doubles_as_at_raised_precision():
    # exp(-mean) is below the range of a double here: depot 750.3 * 4, site a 750 * 5 with no stock at the depot
    params = small(cost_cap=40.0).model_copy(
        update={
            "sites": [Site(site_name="a", demand_rate=750.0), Site(site_name="b", demand_rate=0.3)],
            "number_of_systems": 5,
        }
    )

    assert not compute.raised_precision_needed(params)
    assert all(check.level == "info" for check in precompute(None, params))
    table = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert table.loc[0, "expected_backorders"] == pytest.approx(750.3 * 5.0, rel=1e-15)
    assert (table["expected_backorders"].diff().dropna() < 0).all()
    for column in ("expected_backorders", "availability", "depot_backorder_variance"):
        assert table[column].tolist() == pytest.approx(raised[column].tolist(), rel=1e-13), column


@pytest.mark.parametrize("function", [analytic_efficient_curve, partial(precompute, None)])
def test_a_pipeline_beyond_the_decimals_is_refused_by_name_only_at_raised_precision(monkeypatch, function):
    params = small(cost_cap=2.0).model_copy(
        update={"sites": [Site(site_name="a", demand_rate=0.5), Site(site_name="b", demand_rate=1e50)]}
    )
    function(params)

    def computed(*args, **kwargs):
        raise AssertionError("a table was computed")

    monkeypatch.setattr(compute, "backorder_columns", computed)
    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, .* compute it without raised"):
        function(params, raised_precision=True)
    infinite = params.model_copy(update={"repair_turnaround_time": 1e300})
    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, inf, is not a finite number"):
        function(infinite)


def test_a_site_whose_mean_is_beyond_a_double_is_refused_by_name_where_only_its_table_shows_it():
    params = small("metric").model_copy(
        update={"sites": [Site(site_name="a", demand_rate=0.5), Site(site_name="b", demand_rate=5.0)], "transit_time_depot_to_site": 1e308}
    )
    refusal = "^b: demand_rate \\* repair_turnaround_time = inf is not a finite number"

    with pytest.raises(ValueError, match=refusal):
        site_tables(params, 0, 1.0, 1.0)
    with np.errstate(over="ignore"), pytest.raises(ValueError, match=refusal):
        list(compute._site_backorders(params, (np.ones(8), np.ones(8)), [0], raised_precision=False))


def test_postcheck_flags_a_negative_total_and_suggests_raised_precision():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[table.index[-1], "expected_backorders"] = -1e-15

    (check,) = postcheck(params, table)

    assert check.level == "warning" and check.suggests_raised_precision
    assert check.finding.startswith("expected_backorders is outside its valid range (at least 0) in 1 of 8 rows")
    (raised,) = postcheck(params, table, raised_precision=True)
    assert raised.level == "warning" and not raised.suggests_raised_precision


def test_postcheck_flags_rows_where_the_depot_variance_is_below_its_mean():
    params = small()
    table = analytic_efficient_curve(params)
    # equal to its mean up to rounding: the Poisson limit is then the negative binomial itself
    table.loc[5, "depot_backorder_variance"] = table.loc[5, "depot_expected_backorders"]
    assert [check.level for check in postcheck(params, table)] == ["info"]
    table.loc[5, "depot_backorder_variance"] *= 0.99

    (check,) = postcheck(params, table)

    assert check.finding.startswith("depot_backorder_variance is below depot_expected_backorders in 1 of 8 rows")
    assert postcheck(params.model_copy(update={"approximation": "metric"}), table)[0].level == "info"


def test_postcheck_flags_a_total_that_goes_up():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[4, "expected_backorders"] = table.loc[2, "expected_backorders"]

    (check,) = postcheck(params, table)

    assert check.finding == "expected_backorders goes up at 1 of 7 total stock levels, the first at 4."


@pytest.mark.parametrize(("cost_cap", "unit_price", "total"), [(0.3, 0.1, 3), (3.3, 1.1, 3), (0.75, 0.25, 3), (0.7, 0.25, 2), (0.2999, 0.1, 2), (5.0, 7.0, 0), (7.0, 1.0, 7)])
def test_max_total_stock_is_the_most_spares_the_cost_cap_pays_for(cost_cap, unit_price, total):
    params = small(cost_cap=cost_cap).model_copy(update={"unit_price": unit_price})

    assert max_total_stock(params) == total
    assert table_rows(params) == total + 1
    assert len(analytic_efficient_curve(params)) == total + 1


@pytest.mark.parametrize(("cost_cap", "total"), [(2e9 - 0.5, 1_999_999_999), (3e9 - 2.5, 2_999_999_997)])
def test_the_cost_cap_tolerance_is_in_spares_not_a_share_of_the_cap(cost_cap, total):
    params = small(cost_cap=cost_cap).model_copy(update={"unit_price": 1.0})

    assert max_total_stock(params) == total


def test_max_total_stock_of_a_huge_cost_cap_is_computed_at_once():
    params = small(cost_cap=1e30)

    assert abs(table_rows(params) - 1e30) <= 2


def test_with_no_transit_time_from_the_depot_a_site_holds_only_depot_backorders():
    params = small(cost_cap=12.0).model_copy(update={"transit_time_depot_to_site": 0.0})

    table = analytic_efficient_curve(params)

    for total, row in table.iterrows():
        depot_stock = int(row["stock_level_depot"])
        direct = sum(direct_site_ebo(params, depot_stock, b, row[f"stock_level_{b.site_name}"]) for b in params.sites)
        assert row["expected_backorders"] == pytest.approx(direct, rel=1e-9, abs=1e-15), total
    assert [check.level for check in postcheck(params, table)] == ["info"]


def test_a_site_pipeline_with_no_depot_backorders_is_empty():
    params = small().model_copy(update={"transit_time_depot_to_site": 0.0})

    tables = site_tables(params, 3, 0.0, 0.0)

    for table in tables.values():
        assert table["p"].tolist() == [1.0] + [0.0] * 4
        assert (table["expected_backorders"] == 0).all() and (table["backorder_prob"] == 0).all()


def test_postcheck_records_pipelines_below_the_smallest_double_and_flags_those_the_decimals_lost():
    params = small().model_copy(update={"transit_time_depot_to_site": 0.0})
    table = analytic_efficient_curve(params)
    table.loc[6, "depot_expected_backorders"] = 0.0

    (in_range, check) = postcheck(params, table)
    (raised,) = postcheck(params, table, raised_precision=True)

    # raised precision would not resolve it: its recursions lose those digits first
    assert (in_range.level, check.level, check.suggests_raised_precision) == ("info", "info", False)
    assert check.finding.startswith("depot_expected_backorders is not above zero in 1 of 8 rows")
    assert "below the smallest positive double" in check.decision
    assert (raised.finding, raised.level) == (check.finding, "warning")
    assert "Computed without raised precision" in raised.decision


def test_a_depot_stock_far_past_its_pipeline_leaves_no_warning():
    # the depot's backorders fall below the smallest double; with numpy's warnings as errors
    params = small(cost_cap=170.0).model_copy(
        update={
            "sites": [Site(site_name="a", demand_rate=0.1), Site(site_name="b", demand_rate=0.05)],
            "repair_turnaround_time": 1.0,
            "transit_time_site_to_depot": 0.0,
            "transit_time_depot_to_site": 0.0,
        }
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = analytic_efficient_curve(params)

    assert (table["depot_expected_backorders"] == 0).any()
    assert all(check.level == "info" for check in postcheck(params, table))


def test_a_small_pipeline_keeps_its_relative_precision_where_the_ratio_is_next_to_one():
    # V - 1 recovered from V = variance / mean had lost its digits: 2e-10 of the last row
    params = small(cost_cap=13.0).model_copy(
        update={
            "sites": [Site(site_name=f"b{i}", demand_rate=rate) for i, rate in enumerate([0.336, 0.0151, 0.0764])],
            "repair_turnaround_time": 0.2587,
            "transit_time_site_to_depot": 0.0,
            "transit_time_depot_to_site": 6.2e-6,
        }
    )

    doubles = analytic_efficient_curve(params)["expected_backorders"].tolist()
    raised = analytic_efficient_curve(params, raised_precision=True)["expected_backorders"].tolist()

    assert doubles == pytest.approx(raised, rel=1e-13, abs=0)


def test_raised_precision_agrees_with_doubles_at_a_deep_depot_stock():
    # V - 1 falls to about 1e-60 there, where 1 + (V - 1) holds none of it
    params = small(cost_cap=50.0).model_copy(
        update={
            "sites": [Site(site_name="a", demand_rate=1.0)],
            "repair_turnaround_time": 1.0,
            "transit_time_site_to_depot": 0.0,
            "transit_time_depot_to_site": 2.0,
        }
    )

    for depot_stock in (3, 25, 39):
        doubles = fixed_depot_solutions(params, depot_stock)["expected_backorders"].to_numpy()
        raised = fixed_depot_solutions(params, depot_stock, raised_precision=True)["expected_backorders"].to_numpy()
        # beyond about 1e-30 the decimals' recursions lose their digits
        assert raised == pytest.approx(doubles, rel=1e-12, abs=1e-40)


def test_rates_whose_sum_is_beyond_a_double_are_refused_by_name_and_never_run():
    params = small(cost_cap=4.0).model_copy(
        update={"sites": [Site(site_name=name, demand_rate=1.7e308) for name in ("a", "b")], "repair_turnaround_time": 1e-300}
    )

    assert table_rows(params) == 5 and work(params) == math.inf
    with pytest.raises(ValueError, match="depot: the mean number of units in its pipeline, inf"):
        precompute(None, params)
    # one site's own mean still finite
    rates = [1.7e308, 8.5e307, 5.67e307]
    mixed = small(cost_cap=4.0).model_copy(
        update={"sites": [Site(site_name=f"b{i}", demand_rate=rate) for i, rate in enumerate(rates)], "number_of_systems": 5}
    )
    assert work(mixed) == math.inf


def test_work_of_a_few_spares_far_below_a_large_pipeline_is_the_tables_rows():
    # no row reads the right tail there: counted, it was 200 to 10,000 times the run
    params = small(cost_cap=3.0).model_copy(update={"sites": [Site(site_name="a", demand_rate=1.0)], "number_of_systems": 10})

    assert work(params.model_copy(update={"repair_turnaround_time": 1e8})) < 1.5 * work(params)


def raw(**settings) -> DepotMultiSiteSingleLRURawInput:
    return DepotMultiSiteSingleLRURawInput(
        items=[ItemRawInput(item_name="pump", unit_price=100.0, repair_turnaround_time=240.0, repair_turnaround_time_unit="hour")],
        sites=[
            SiteRawInput(site_name="north", demand_rate=7.0, demand_rate_time_unit="week"),
            SiteRawInput(site_name="south", number_of_systems=10, operating_hours_per_system=6.0, mtbr_hours=120.0),
        ],
        **{"transit_time_site_to_depot": 1.0, "transit_time_depot_to_site": 36.0}
        | {"transit_time_depot_to_site_unit": "hour"}
        | settings,
    )


def test_resolve_converts_every_time_to_days_and_derives_the_defaults():
    params = resolve(raw())

    assert [site.demand_rate for site in params.sites] == pytest.approx([1.0, 0.5])
    assert params.repair_turnaround_time == pytest.approx(10.0)
    assert params.transit_time_site_to_depot == 1.0
    assert params.transit_time_depot_to_site == pytest.approx(1.5)
    assert params.approximation == "vari-metric"
    # 1.5 units a day over 12.5 days of transit and repair
    assert params.cost_cap == pytest.approx(100.0 * math.ceil(18.75 + 10 * math.sqrt(18.75) + 10))
    # north gives no fleet size
    assert params.number_of_systems is None
    assert resolve(raw(number_of_systems=20)).number_of_systems == 20


def test_number_of_systems_defaults_to_the_sites_fleets_added_up():
    given = raw()
    given.sites[0] = SiteRawInput(site_name="north", number_of_systems=30, mtbr_calendar_time=30.0)

    assert resolve(given).number_of_systems == 40


def test_approximation_is_read_in_any_letter_case():
    assert resolve(raw(approximation=" METRIC ")).approximation == "metric"
    assert resolve(raw(approximation="Vari-Metric")).approximation == "vari-metric"
    with pytest.raises(ValidationError):
        raw(approximation="poisson")


@pytest.mark.parametrize(("names", "kind"), [(["north", "north"], "repeated_site_name"), (["depot"], "reserved_site_name")])
def test_site_names_must_differ_and_not_be_the_depots(names, kind):
    with pytest.raises(ValidationError) as caught:
        DepotMultiSiteSingleLRURawInput(
            items=raw().items,
            sites=[SiteRawInput(site_name=name, demand_rate=1.0) for name in names],
            transit_time_site_to_depot=1.0,
            transit_time_depot_to_site=1.0,
        )

    assert [error["type"] for error in caught.value.errors()] == [kind]


def test_a_site_rate_that_rounds_to_zero_is_refused_at_the_site():
    given = raw()
    given.sites[1] = SiteRawInput(
        site_name="south", number_of_systems=10, operating_hours_per_system=1e-300, mtbr_hours=1e308
    )

    with pytest.raises(ValidationError) as caught:
        resolve(given)

    (error,) = caught.value.errors()
    assert error["loc"] == ("sites", 1, "demand_rate")


def test_the_items_sheet_holds_exactly_one_item():
    layout = get_model("depot_multi_site_single_lru").tabular
    frames = layout.to_frames(EXAMPLE)
    frames["items"] = pd.concat([frames["items"], frames["items"].assign(item_name="valve")])

    with pytest.raises(TabularInputError) as caught:
        layout.from_frames(frames)

    assert [str(problem) for problem in caught.value.problems] == ["items: expected at most 1 rows, found 2"]
