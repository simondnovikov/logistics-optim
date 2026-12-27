"""Model 4: the raw input, precision, and the checks made before and after the computation."""

import math
from functools import partial

import pandas as pd
import pytest
from pydantic import ValidationError
from single_site_single_lru_multi_sru_cases import small

from logistics_optim.models.single_site_single_lru_multi_sru import (
    EXAMPLE,
    SRU,
    ItemRawInput,
    SingleSiteSingleLRUMultiSRUInput,
    SingleSiteSingleLRUMultiSRURawInput,
    SRURawInput,
    analytic_efficient_curve,
    compute,
    lru_spares_within,
    lru_table,
    max_sru_stock,
    postcheck,
    precompute,
    resolve,
    sru_solutions,
    table_rows,
)
from logistics_optim.registry import get_model
from logistics_optim.tabular import TabularInputError


def test_precompute_records_double_precision_and_the_approximation():
    checks = precompute(None, small())

    assert [(check.item, check.level) for check in checks] == [("all", "info"), ("item", "info")]
    assert checks[0].decision == "The computation is run in double precision."
    assert "VARI-METRIC" in checks[1].decision
    assert "METRIC" in precompute(None, small("metric"))[1].decision
    (requested, _) = precompute(None, small(), raised_precision=True)
    assert (requested.finding, requested.level) == ("Raised precision was requested.", "info")


def test_a_large_pipeline_is_computed_in_doubles_as_at_raised_precision():
    # the LRU: 1,500 * (1 + 2) with no SRU stock; a: 1,500 * 2, where exp(-mean) is below the range of a double
    params = small(cost_cap=40.0).model_copy(
        update={
            "srus": [SRU(sru_name="a", demand_rate=1500.0, repair_turnaround_time=2.0, unit_price=1.0)],
            "number_of_systems": 3,
        }
    )

    assert all(check.level == "info" for check in precompute(None, params))
    table = analytic_efficient_curve(params)
    raised = analytic_efficient_curve(params, raised_precision=True)

    assert table.loc[0, "expected_backorders"] == pytest.approx(4500.0, rel=1e-15)
    for column in ("expected_backorders", "availability", "sru_backorder_variance"):
        assert table[column].tolist() == pytest.approx(raised[column].tolist(), rel=1e-13), column
    for _, curve in table.groupby("sru_step"):
        assert (curve.sort_values("stock_level_item")["expected_backorders"].diff().dropna() < 0).all()
    assert [check.level for check in postcheck(params, table)] == ["info"]


@pytest.mark.parametrize("function", [analytic_efficient_curve, sru_solutions, partial(precompute, None)])
def test_a_pipeline_beyond_the_decimals_is_refused_by_name_only_at_raised_precision(monkeypatch, function):
    params = small(cost_cap=2.0).model_copy(
        update={"srus": [SRU(sru_name="a", demand_rate=1e50, repair_turnaround_time=4.0, unit_price=1.0)]}
    )
    function(params)

    def computed(*args, **kwargs):
        raise AssertionError("a table was computed")

    monkeypatch.setattr(compute, "backorder_table", computed)
    monkeypatch.setattr(compute, "backorder_tables", computed)
    with pytest.raises(ValueError, match="item: the mean number of units in its pipeline, .* compute it without raised"):
        function(params, raised_precision=True)


def test_postcheck_flags_a_negative_value_and_suggests_raised_precision():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[table.index[-1], "sru_backorder_variance"] = -1e-15

    (check,) = postcheck(params, table)

    assert check.level == "warning" and check.suggests_raised_precision
    assert check.finding.startswith(f"sru_backorder_variance is outside its valid range (at least 0) in 1 of {len(table)}")
    (raised,) = postcheck(params, table, raised_precision=True)
    assert raised.level == "warning" and not raised.suggests_raised_precision


def test_postcheck_flags_backorders_going_up_with_the_lru_stock():
    params = small()
    table = analytic_efficient_curve(params)
    curve = table[table["sru_step"] == 2].sort_values("stock_level_item")
    table.loc[curve.index[2], "expected_backorders"] = table.loc[curve.index[0], "expected_backorders"]

    (check,) = postcheck(params, table)

    assert check.finding == (
        f"expected_backorders goes up with the LRU stock in 1 of {len(table)} rows, the first at SRU solution 2 "
        "and LRU stock 2."
    )


def test_postcheck_flags_an_sru_variance_below_its_mean_only_under_vari_metric():
    params = small()
    table = analytic_efficient_curve(params)
    table.loc[table.index[-1], "sru_backorder_variance"] = 0.99 * table.loc[table.index[-1], "sru_expected_backorders"]

    (check,) = postcheck(params, table)

    assert check.finding.startswith("sru_backorder_variance is below sru_expected_backorders in 1 of ")
    assert postcheck(params.model_copy(update={"approximation": "metric"}), table)[0].level == "info"


def test_an_lru_pipeline_with_no_mean_is_empty_and_flagged():
    params = small(lru_time=0.0)

    table, distribution = lru_table(params, 0.0, 0.0, 3, sru_stocked=True)

    assert distribution == "empty"
    assert table["p"].tolist() == [1.0, 0.0, 0.0, 0.0] and (table["expected_backorders"] == 0).all()
    curve = analytic_efficient_curve(params)
    curve.loc[5, "lru_distribution"] = "empty"
    (_, check) = postcheck(params, curve)
    assert check.level == "info" and "below the smallest positive double" in check.decision
    assert check.finding.startswith(f"The LRU's pipeline mean is not above zero in 1 of {len(curve)} rows")


@pytest.mark.parametrize(
    ("cost_cap", "sru_cost", "sru_levels", "lru_levels"),
    [(0.3, 0.1, 3, 3), (0.75, 0.25, 3, 3), (0.7, 0.25, 2, 2), (0.2999, 0.1, 2, 2), (5.0, 7.0, 0, 0)],
)
def test_the_cost_cap_pays_for_whole_spares_within_a_billionth_of_one(cost_cap, sru_cost, sru_levels, lru_levels):
    params = SingleSiteSingleLRUMultiSRUInput(
        unit_price=sru_cost,
        repair_turnaround_time_sru_in_stock=1.0,
        srus=[SRU(sru_name="a", demand_rate=0.5, repair_turnaround_time=2.0, unit_price=sru_cost)],
        cost_cap=cost_cap,
    )

    assert max_sru_stock(params) == {"a": sru_levels}
    assert lru_spares_within(params, 0.0) == lru_levels
    table = analytic_efficient_curve(params)
    assert len(table) == (sru_levels + 1) * (sru_levels + 2) // 2
    assert len(table) <= table_rows(params)


@pytest.mark.parametrize("cost_cap", [1.0, 5.0, 12.0, 30.0])
def test_table_rows_bounds_the_table(cost_cap):
    params = small(cost_cap=cost_cap)

    assert len(analytic_efficient_curve(params)) <= table_rows(params)


def test_table_rows_of_a_huge_cost_cap_is_computed_at_once():
    params = small(cost_cap=1e200)

    assert table_rows(params) > 1e300


def lru(**fields) -> ItemRawInput:
    return ItemRawInput(item_name="engine", unit_price=100.0, repair_turnaround_time_sru_in_stock=48.0, repair_turnaround_time_sru_in_stock_unit="hour", **fields)


def raw(item: ItemRawInput | None = None, srus: list[SRURawInput] | None = None, **settings) -> SingleSiteSingleLRUMultiSRURawInput:
    return SingleSiteSingleLRUMultiSRURawInput(
        items=[item or lru(demand_rate=7.0, demand_rate_time_unit="week", number_of_systems=12)],
        srus=srus
        or [
            SRURawInput(sru_name="blade", unit_price=10.0, repair_turnaround_time=10.0, share_of_lru_removals=0.25),
            SRURawInput(
                sru_name="pump", unit_price=20.0, repair_turnaround_time=1.0, repair_turnaround_time_unit="week",
                demand_rate=0.75,
            ),
        ],
        **settings,
    )


def test_resolve_converts_every_time_to_days_and_derives_the_defaults():
    params = resolve(raw())

    assert [sru.demand_rate for sru in params.srus] == pytest.approx([0.25, 0.75])
    assert [sru.repair_turnaround_time for sru in params.srus] == pytest.approx([10.0, 7.0])
    assert params.repair_turnaround_time_sru_in_stock == pytest.approx(2.0)
    assert params.approximation == "vari-metric"
    # the LRU's pipeline with no SRU stock: 1 a day for 2 days, plus 2.5 + 5.25 of the SRUs'
    assert params.cost_cap == pytest.approx(100.0 * math.ceil(9.75 + 10 * math.sqrt(9.75) + 10))
    assert params.number_of_systems == 12
    assert resolve(raw(number_of_systems=20)).number_of_systems == 20


def test_an_sru_share_needs_the_lrus_demand_rate():
    with pytest.raises(ValidationError) as caught:
        raw(item=lru())

    (error,) = caught.value.errors()
    assert (error["type"], error["loc"]) == ("missing_lru_demand_rate", ("srus",))
    assert error["msg"] == "blade give share_of_lru_removals, which needs the LRU's demand rate on the items sheet"
    direct = [SRURawInput(sru_name="blade", unit_price=10.0, repair_turnaround_time=10.0, demand_rate=0.5)]
    assert resolve(raw(item=lru(), srus=direct)).number_of_systems is None


def test_the_lrus_rate_from_model_1s_ways_gives_the_shares_their_rate():
    item = lru(number_of_systems=10, operating_hours_per_system=6.0, mtbr_hours=120.0)

    params = resolve(raw(item=item))

    assert params.srus[0].demand_rate == pytest.approx(0.125)


def test_precompute_records_every_path_and_warns_when_the_srus_do_not_add_up_to_the_lru():
    given = raw()
    assert [check.level for check in precompute(given, resolve(given))] == ["info"] * 5

    srus = [*given.srus[:1], given.srus[1].model_copy(update={"demand_rate": 1.0})]
    checks = precompute(raw(srus=srus), resolve(raw(srus=srus)))

    assert [(check.item, check.level) for check in checks[:4]] == [
        ("engine", "info"),
        ("blade", "info"),
        ("pump", "info"),
        ("engine", "warning"),
    ]
    assert checks[1].decision == "It is taken from the share path: 0.25 per day."
    assert checks[3].finding.startswith(
        "The SRUs' demand rates add up to 1.25 per day, more than 1% away from the LRU's own 1;"
    )


def test_an_sru_giving_both_ways_is_warned_about_when_they_disagree():
    both = SRURawInput(sru_name="blade", unit_price=10.0, repair_turnaround_time=10.0, demand_rate=0.5, share_of_lru_removals=0.25)
    given = raw(srus=[both])

    checks = [check for check in precompute(given, resolve(given)) if check.item == "blade"]

    assert checks[0].decision == "It is taken from the direct path: 0.5 per day."
    assert checks[1].level == "warning"
    assert checks[1].finding == "The share path gives a demand rate of 0.25 per day, more than 1% away from the direct path's 0.5."
    no_lru = [check for check in precompute(raw(item=lru(), srus=[both]), resolve(raw(item=lru(), srus=[both]))) if check.item == "blade"]
    assert no_lru[1].finding == "The share path's demand rate cannot be computed: the items sheet gives no demand rate for the LRU."


def test_approximation_is_read_in_any_letter_case():
    assert resolve(raw(approximation=" METRIC ")).approximation == "metric"
    with pytest.raises(ValidationError):
        raw(approximation="poisson")


@pytest.mark.parametrize(("names", "kind"), [(["blade", "blade"], "repeated_sru_name"), (["engine"], "sru_named_as_lru")])
def test_sru_names_must_differ_from_each_other_and_from_the_lru(names, kind):
    with pytest.raises(ValidationError) as caught:
        raw(srus=[SRURawInput(sru_name=name, unit_price=1.0, repair_turnaround_time=1.0, demand_rate=1.0) for name in names])

    assert [error["type"] for error in caught.value.errors()] == [kind]


@pytest.mark.parametrize("share", [0.0, 1.5])
def test_a_share_is_above_zero_and_at_most_one(share):
    with pytest.raises(ValidationError):
        SRURawInput(sru_name="blade", unit_price=1.0, repair_turnaround_time=1.0, share_of_lru_removals=share)


def test_an_sru_rate_that_rounds_to_zero_is_refused_at_the_sru():
    tiny = lru(demand_rate=5e-324)
    with pytest.raises(ValidationError) as caught:
        resolve(raw(item=tiny))

    assert [error["loc"] for error in caught.value.errors()] == [("srus", 0, "demand_rate")]


def test_tabular_round_trip_and_one_lru():
    layout = get_model("single_site_single_lru_multi_sru").tabular
    frames = layout.to_frames(EXAMPLE)

    assert list(frames) == ["items", "srus", "settings"]
    assert layout.from_frames(frames) == EXAMPLE
    frames["items"] = pd.concat([frames["items"], frames["items"].assign(item_name="gearbox")])
    with pytest.raises(TabularInputError) as caught:
        layout.from_frames(frames)
    assert [str(problem) for problem in caught.value.problems] == ["items: expected at most 1 rows, found 2"]
