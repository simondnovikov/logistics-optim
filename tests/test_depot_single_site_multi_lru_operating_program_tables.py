"""Model 9: the pipelines against closed forms, and the tables of the depot, the site and the items."""

import itertools
import math

import pytest
from depot_single_site_multi_lru_operating_program_cases import (
    ONE_ITEM,
    ONE_PROGRAM,
    means_of,
    one,
    small,
)

from logistics_optim.models.depot_single_site_multi_lru_operating_program import (
    OperatingPeriod,
    ProgramHours,
    item_table,
    item_tables,
    operating_hours,
    pipeline_means,
    shopping_list,
)


def poisson_pmf(mean: float, k: int) -> float:
    return math.exp(k * math.log(mean) - mean - math.lgamma(k + 1)) if mean > 0 else float(k == 0)


def negative_binomial_pmf(mean: float, ratio: float, k: int) -> float:
    """Failures before r = mean / (ratio - 1) successes of probability 1 /
    ratio: mean `mean`, variance `ratio * mean`."""
    r = mean / (ratio - 1)
    return math.exp(
        math.lgamma(k + r) - math.lgamma(r) - math.lgamma(k + 1) - r * math.log(ratio) + k * math.log1p(-1 / ratio)
    )


def direct_depot_moments(mean: float, depot_stock: int, terms: int = 300) -> tuple[float, float]:
    """Mean and variance of the depot's backorders, summed term by term from
    their distribution: a spike at zero and the tail of the Poisson depot
    repair pipeline beyond the depot stock (3-5)-(3-9)."""
    tail = [(k, poisson_pmf(mean, depot_stock + k)) for k in range(1, terms)]
    first = sum(k * p for k, p in tail)
    second = sum(k * k * p for k, p in tail)
    return first, second - first**2


def direct_pmf(params, item, depot_stock: int):
    """The site's pipeline distribution at this depot stock, from the
    pipelines' means summed day by day and the depot moments summed term by
    term (3-10, 3-11, 3-15)."""
    means = means_of(item, params)
    depot_mean, depot_variance = direct_depot_moments(means["depot_repair"], depot_stock)
    mean = means["site_repair"] + means["order_and_shipping"] + depot_mean
    variance = means["site_repair"] + means["order_and_shipping"] + depot_variance
    if params.approximation == "metric" or depot_stock == 0 or variance <= mean:
        return lambda k: poisson_pmf(mean, k)
    return lambda k: negative_binomial_pmf(mean, variance / mean, k)


def direct_ebo(pmf, stock: int, terms: int = 300) -> float:
    return sum((k - stock) * pmf(k) for k in range(stock + 1, stock + terms))


def direct_cdf(pmf, upto: int) -> float:
    return sum(pmf(k) for k in range(upto + 1))


# --- the pipelines against Hillestad and Carrillo's closed forms ---


def integrated_demand(program: list[OperatingPeriod], rate_per_hour: float, start: float, end: float, steps: int = 400) -> float:
    """The integral of the demand intensity over (start, end], the intensity
    on day k being the rate times the day's operating hours on (k - 1, k], by
    a midpoint sum."""
    days = {period.from_day: period.operating_hours_per_day for period in program}

    def intensity(t: float) -> float:
        day = math.ceil(t)
        hours = days[max(d for d in days if d <= max(day, 0))]
        return rate_per_hour * hours

    width = (end - start) / (steps * max(end - start, 1))
    count = round((end - start) / width) if end > start else 0
    return sum(intensity(start + (i + 0.5) * width) for i in range(count)) * width


@pytest.mark.parametrize("day", [0, 1, 3, 6, 9, 30])
def test_pipeline_means_are_the_integral_of_the_intensity_over_the_service_time(day):
    """Hillestad and Carrillo 1980 (pp. 7-8): with ample repair
    capacity the number in a service of fixed length d started by a
    nonhomogeneous Poisson process is Poisson with mean the integral of the
    intensity over the last d (Appendix A, cases B and E)."""
    item = small().items[0]
    program = small().operating_program
    rate = item.removals_per_operating_hour * item.quantity_per_system
    means = pipeline_means(item, ProgramHours(program), day)
    ost, drt = item.order_and_shipping_time, item.depot_repair_and_transit_time

    assert means["site_repair"] == pytest.approx(
        (1 - item.depot_repair_share) * integrated_demand(program, rate, day - item.site_repair_turnaround_time, day), rel=1e-9
    )
    assert means["order_and_shipping"] == pytest.approx(item.depot_repair_share * integrated_demand(program, rate, day - ost, day), rel=1e-9)
    assert means["depot_repair"] == pytest.approx(
        item.depot_repair_share * integrated_demand(program, rate, day - ost - drt, day - ost), rel=1e-9
    )


@pytest.mark.parametrize("day", range(14))
def test_demand_starting_on_day_1_fills_a_fixed_service_linearly(day):
    """Hillestad and Carrillo 1980, Appendix A: no demand before
    time 0 and constant demand m after it fill a service of fixed length d
    to m * min(t, d)."""
    item = ONE_ITEM
    program = [OperatingPeriod(from_day=0, operating_hours_per_day=0.0), OperatingPeriod(from_day=1, operating_hours_per_day=300.0)]
    m = item.removals_per_operating_hour * 300.0
    to_depot, ost = item.depot_repair_share, item.order_and_shipping_time

    means = pipeline_means(item, ProgramHours(program), day)

    assert means["site_repair"] == pytest.approx(m * (1 - to_depot) * min(day, item.site_repair_turnaround_time))
    assert means["order_and_shipping"] == pytest.approx(m * to_depot * min(day, ost))
    assert means["depot_repair"] == pytest.approx(m * to_depot * min(max(day - ost, 0), item.depot_repair_and_transit_time))


def test_operating_hours_add_up_days_before_0_at_the_day_0_rate():
    assert operating_hours(ONE_PROGRAM, -6, 3) == 7 * 80 + 3 * 500
    assert operating_hours(ONE_PROGRAM, 4, 20) == 500 + 16 * 300
    assert operating_hours(ONE_PROGRAM, 5, 4) == 0


def test_program_hours_are_the_day_by_day_sum_rounded_once():
    rates = [0.1, 1e-300, 7.3, 1e300, 0.0, 2.5]
    program = [OperatingPeriod(from_day=3 * i, operating_hours_per_day=rate) for i, rate in enumerate(rates)]
    hours = ProgramHours(program)

    def by_day(day: int) -> float:
        return rates[min(max(day, 0) // 3, len(rates) - 1)]

    for first, last in [(-4, 2), (1, 7), (2, 8), (5, 10), (9, 30), (12, 20), (-3, -1)]:
        assert hours(first, last) == math.fsum(by_day(day) for day in range(first, last + 1))
    assert ProgramHours([OperatingPeriod(from_day=0, operating_hours_per_day=1.7e308)])(1, 2) == math.inf


# --- depot, split and confidences against direct sums ---


@pytest.mark.parametrize("approximation", ["vari-metric", "metric"])
def test_item_tables_match_direct_sums(approximation):
    params = small(approximation)
    for item in params.items:
        table = item_table(params, item)
        means = means_of(item, params)
        for total in range(item.max_stock_level + 1):
            ebos = {s0: direct_ebo(direct_pmf(params, item, s0), total - s0) for s0 in range(total + 1)}
            best = min(ebos, key=ebos.get)
            row = table.loc[total]
            depot_mean, depot_variance = direct_depot_moments(means["depot_repair"], int(row["depot_stock_level"]))

            assert ebos[int(row["depot_stock_level"])] == pytest.approx(ebos[best], abs=1e-12)
            assert row["site_stock_level"] == total - row["depot_stock_level"]
            assert row["expected_backorders"] == pytest.approx(ebos[best], abs=1e-12)
            assert row[["depot_expected_backorders", "depot_backorder_variance"]].tolist() == pytest.approx(
                [depot_mean, depot_variance], abs=1e-12
            )
            local = means["site_repair"] + means["order_and_shipping"]
            assert row["pipeline_mean"] == pytest.approx(local + depot_mean, abs=1e-12)
            pmf = direct_pmf(params, item, int(row["depot_stock_level"]))
            for d in range(params.number_of_systems + 1):
                upto = int(row["site_stock_level"]) + d * item.quantity_per_system
                cdf = direct_cdf(pmf, upto)
                assert row[f"log_confidence_{d}"] == pytest.approx(math.log(cdf) if cdf > 0 else -math.inf, abs=1e-12)


def test_the_split_moves_spares_to_the_depot_where_that_lowers_site_backorders():
    table = item_table(one(), ONE_ITEM)

    assert table["depot_stock_level"].max() > 0
    assert (table["expected_backorders"].diff().dropna() <= 0).all()


def test_with_nothing_sent_to_the_depot_no_spare_is_held_there():
    item = ONE_ITEM.model_copy(update={"depot_repair_share": 0.0})
    params = one().model_copy(update={"items": [item]})
    table = item_table(params, item)

    assert (table["depot_stock_level"] == 0).all()
    assert table.loc[0, "expected_backorders"] == pytest.approx(means_of(item, params)["site_repair"])


def test_an_item_with_no_demand_in_its_pipelines_has_none_backordered():
    program = [OperatingPeriod(from_day=0, operating_hours_per_day=0.0), OperatingPeriod(from_day=20, operating_hours_per_day=50.0)]
    params = one().model_copy(update={"operating_program": program})
    table = item_table(params, ONE_ITEM)

    assert (table["expected_backorders"] == 0).all()
    assert (table.filter(like="log_confidence_") == 0).all().all()


# --- availability with cannibalization ---


def test_expected_systems_down_is_the_expected_most_systems_down_for_any_item():
    """Slay et al. 1996, Section 4.1, eqs. 4-1 to 4-8, and Section 4.2.2, eq. 4-13: with
    cannibalization the systems down are the most any item holds down,
    ceil(BO_l / QPA_l), and the expected number counts up to NAC + 1. Here
    by enumerating both items' backorders."""
    params = small(number_of_systems=4)
    tables = item_tables(params)
    table = shopping_list(tables, params.number_of_systems, params.cost_cap)
    for step in (0, 3, 7, 12):
        row = table.loc[step]
        pmfs = []
        for item in params.items:
            total = int(row[f"stock_level_{item.item_name}"])
            depot = int(tables[item.item_name].loc[total, "depot_stock_level"])
            pmf = direct_pmf(params, item, depot)
            site = total - depot
            backorders = [direct_cdf(pmf, site)] + [pmf(site + k) for k in range(1, 60)]
            pmfs.append((item.quantity_per_system, backorders))
        expected = sum(
            p1 * p2 * min(max(math.ceil(b1 / q1), math.ceil(b2 / q2)), params.number_of_systems + 1)
            for (q1, bo1), (q2, bo2) in [tuple(pmfs)]
            for (b1, p1), (b2, p2) in itertools.product(enumerate(bo1), enumerate(bo2))
        )

        assert row["expected_systems_down"] == pytest.approx(expected, abs=1e-10)
        assert row["availability"] == pytest.approx(1 - expected / params.number_of_systems, abs=1e-12)
