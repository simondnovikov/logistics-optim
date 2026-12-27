"""Model 11: the curve from an existing quantity or the pipelines' means."""

import itertools
import math

import pandas as pd
import pytest
from depot_multi_site_multi_lru_multi_sru_cases import (
    SITES,
    direct_backorders,
    lru,
    places,
    small,
    spent,
    stocks_at,
)
from pydantic import ValidationError
from sheets import eligibility, frames, problems

from logistics_optim.models.depot_multi_site_multi_lru_multi_sru import (
    EXAMPLE,
    SPEC,
    DepotMultiSiteMultiLRUMultiSRUInput,
    DepotMultiSiteMultiLRUMultiSRURawInput,
    LRUItem,
    SiteStock,
    SRUStock,
    analytic_total_efficient_curve,
    as_model_5,
    basket_for_availability_targets,
    compute,
    postcheck,
    precompute,
    resolve,
    table_rows,
    work,
)
from logistics_optim.models.depot_multi_site_single_lru_multi_sru import (
    table_rows as model_5_table_rows,
)

# --- existing quantity ---


def held(item: LRUItem, depot: int = 0, sites: dict[str, int] | None = None, srus: dict[str, int] | None = None) -> LRUItem:
    values = {name: getattr(item, name) for name in LRUItem.model_fields}
    return LRUItem(
        **values
        | {
            "depot_existing_quantity": depot,
            "site_stocks": [SiteStock(site_name=name, existing_quantity=stock) for name, stock in (sites or {}).items()],
            "sru_stocks": [SRUStock(sru_name=name, existing_quantity=stock) for name, stock in (srus or {}).items()],
        }
    )


def stocked(**update) -> DepotMultiSiteMultiLRUMultiSRUInput:
    """`small` with one pump at the depot, two at site s and a seal, and no radar."""
    pump, radar = small().items
    return small(items=[held(pump, 1, {"s": 2}, {"seal": 1}), radar], **update)


def least_of(item: LRUItem) -> tuple[int, ...]:
    return tuple(item.existing_quantity[place] for place in places(item))


def with_stock(raw: DepotMultiSiteMultiLRUMultiSRURawInput, site_stocks: list[tuple], depot: dict[str, int], srus: dict[str, int]) -> DepotMultiSiteMultiLRUMultiSRURawInput:
    """The raw input again, validated, with these stocks: rows of `site_stocks`, by LRU at the depot and by SRU."""
    values = raw.model_dump()
    for item in values["items"]:
        item["depot_existing_quantity"] = depot.get(item["item_name"], 0)
    for row in values["srus"]:
        row["existing_quantity"] = srus.get(row["sru_name"], 0)
    values["site_stocks"] = [{"item_name": item, "site_name": site, "existing_quantity": stock} for item, site, stock in site_stocks]
    return DepotMultiSiteMultiLRUMultiSRURawInput.model_validate(values)


@pytest.mark.parametrize("raised_precision", [False, True])
@pytest.mark.parametrize("update", [{}, {"cost_cap": 4e5, "number_of_systems": None}], ids=["example", "a cost cap"])
def test_no_existing_quantity_written_out_is_none_given(update, raised_precision):
    raw = EXAMPLE.model_copy(update=update)
    values = raw.model_dump(exclude={"site_stocks"})
    for item in values["items"]:
        del item["depot_existing_quantity"]
    for row in values["srus"]:
        del row["existing_quantity"]
    left_out = DepotMultiSiteMultiLRUMultiSRURawInput.model_validate(values)
    zeros = with_stock(raw, [(item.item_name, site.site_name, 0) for item in raw.items for site in raw.sites], {}, {})
    precision = {"raised_precision": raised_precision}

    one, other = resolve(left_out), resolve(zeros)

    assert one == other and left_out.site_stocks == [] and len(zeros.site_stocks) == 6
    # and with zeros in the final input
    explicit = one.model_copy(
        update={
            "items": [
                held(item, 0, dict.fromkeys(["north", "south", "east"], 0), {sru.sru_name: 0 for sru in item.srus})
                for item in one.items
            ]
        }
    )
    table = analytic_total_efficient_curve(one, **precision)
    pd.testing.assert_frame_equal(analytic_total_efficient_curve(explicit, **precision), table, check_exact=True)
    assert table_rows(explicit, **precision) == table_rows(one, **precision)
    assert work(explicit, **precision) == work(one, **precision)
    assert precompute(zeros, explicit, **precision) == precompute(left_out, one, **precision)
    assert postcheck(explicit, table, **precision) == postcheck(one, table, **precision)
    assert not [check for check in precompute(zeros, other) if "already owned" in check.finding]


@pytest.mark.parametrize("raised_precision", [False, True])
def test_every_row_is_at_or_above_the_existing_quantity_and_pays_for_what_is_bought(raised_precision):
    params = stocked(number_of_systems=4)
    pump, radar = params.items

    table = analytic_total_efficient_curve(params, raised_precision=raised_precision)

    assert stocks_at(table.iloc[0], pump) == (1, 0, 2, 0, 1) == least_of(pump)
    assert stocks_at(table.iloc[0], radar) == (0, 0, 0, 0)
    assert table["cumulative_cost"].iloc[0] == 0 and table["item_purchased"].iloc[0] is None
    of_least = pd.DataFrame([{f"stock_level_{i.item_name}_{place}": i.existing_quantity[place] for i in (pump, radar) for place in places(i)}])
    for _, row in table.iterrows():
        ebos = []
        for item in params.items:
            assert all(s >= floor for s, floor in zip(stocks_at(row, item), least_of(item), strict=True))
            ebos.append(direct_backorders(params, item, stocks_at(row, item)))
        bought = sum(spent(row.to_frame().T, item).iloc[0] - spent(of_least, item).iloc[0] for item in params.items)
        assert row["cumulative_cost"] == pytest.approx(bought, abs=1e-12)
        assert row["expected_backorders"] == pytest.approx(sum(ebos), rel=1e-9)
        assert row["availability"] == pytest.approx((1 - ebos[0] / 4) * (1 - ebos[1] / 4), rel=1e-9)
    assert len(table) <= table_rows(params, raised_precision=raised_precision)


def best_at_each_cost(params: DepotMultiSiteMultiLRUMultiSRUInput) -> list[tuple[float, float]]:
    """(cost, backorders) of the combinations of stocks at or above those
    held that no cheaper one matches, up to `cost_cap`: each family's own,
    from (5.1)-(5.3), and then their sums."""
    fronts = []
    for item in params.items:
        prices = [item.unit_price] * (1 + len(item.sites)) + [sru.unit_price for sru in item.srus]
        points = []

        def add(bought: tuple[int, ...], left: float, item=item, prices=prices, points=points) -> None:
            if len(bought) == len(prices):
                stock = tuple(s + more for s, more in zip(least_of(item), bought, strict=True))
                points.append((params.cost_cap - left, direct_backorders(params, item, stock)))
                return
            price = prices[len(bought)]
            for more in range(math.floor(left / price + 1e-9) + 1):
                add((*bought, more), left - more * price)

        add((), params.cost_cap)
        fronts.append(front(points))
    return front([(xa + xb, ya + yb) for (xa, ya), (xb, yb) in itertools.product(*fronts)])


def front(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
    kept: list[tuple[float, float]] = []
    for x, y in sorted(points):
        if not kept or y < kept[-1][1]:
            kept.append((x, y))
    return kept


def gaps_to_the_best(params: DepotMultiSiteMultiLRUMultiSRUInput) -> list[float]:
    """At each row of the table, how far its backorders are above the
    fewest of any stocks at or above those held that cost no more, as a share."""
    best = best_at_each_cost(params)
    gaps = []
    for _, row in analytic_total_efficient_curve(params).iterrows():
        least = min(y for x, y in best if x <= row["cumulative_cost"] + 1e-9)
        gaps.append(row["expected_backorders"] / least - 1)
    return gaps


def test_no_row_has_fewer_backorders_than_the_best_stocks_at_or_above_those_held():
    gaps = gaps_to_the_best(stocked(cost_cap=5.0))

    # on this input the heuristic finds the best at every row
    assert len(gaps) > 5 and gaps == pytest.approx([0.0] * len(gaps), abs=1e-9)


def test_the_depots_step_can_miss_the_best_where_the_sites_hold_stock():
    """The source's second step takes the sites to hold nothing: here three
    LRUs at the depot and no SRU are not efficient to it, and with the stock
    at site n they are the start of the best for the whole cap."""
    pump = lru("pump", (0.4, 0.6), [("valve", 0.25, 2.0, 0.4), ("seal", 0.75, 2.0, 0.7)], unit_price=1.0, max_item_cost=100.0)
    radar = lru("radar", (0.1, 0.1), [("board", 0.2, 1.0, 0.7)], unit_price=1.0, max_item_cost=100.0)
    params = small(
        items=[held(pump, 0, {"n": 1}, {"seal": 2}), held(radar, 2, {"n": 2, "s": 2}, {"board": 1})],
        transit_time_site_to_depot=1.2,
        cost_cap=5.0,
    )

    gaps = gaps_to_the_best(params)

    assert gaps[:-1] == pytest.approx([0.0] * (len(gaps) - 1), abs=1e-9)
    assert 0.4 < gaps[-1] < 0.6


def test_the_list_from_no_stock_holds_less_somewhere_than_the_existing_quantity():
    pump, radar = small().items
    free = analytic_total_efficient_curve(small())
    params = small(items=[held(pump, 0, {"s": 3}, {"seal": 2}), radar])

    table = analytic_total_efficient_curve(params)

    dearer = free[free["cumulative_cost"] > 3 * 1.0 + 2 * 0.3]
    assert (dearer["stock_level_pump_s"] < 3).any() and (dearer["stock_level_pump_seal"] < 2).any()
    assert (table["stock_level_pump_s"] >= 3).all() and (table["stock_level_pump_seal"] >= 2).all()


def test_both_caps_are_for_what_is_bought():
    params = stocked(cost_cap=4.0)
    pump, radar = params.items
    table = analytic_total_efficient_curve(params)
    # its own existing quantity alone is worth 3.3
    own = [sum(s * p for s, p in zip(stocks_at(row, pump), (1.0, 1.0, 1.0, 0.4, 0.3), strict=True)) for _, row in table.iterrows()]
    assert table["cumulative_cost"].max() <= 4.0 + 1e-9 < max(own)

    short = small(items=[pump.model_copy(update={"max_item_cost": 1.0}), radar])
    table = analytic_total_efficient_curve(short)
    assert spent(table, pump).max() - 3.3 <= 1.0 + 1e-9
    assert spent(table, pump).max() > 3.3 and table["item_purchased"].iloc[-1] == "radar"


def test_existing_quantity_that_meets_a_target_costs_nothing_and_one_short_of_the_fleet_is_blank():
    pump, radar = small().items
    plenty = small(
        items=[held(pump, 5, {"n": 3, "s": 2}, {"valve": 3, "seal": 2}), held(radar, 5, {"n": 2, "s": 3}, {"board": 4})],
        number_of_systems=20,
    )
    table = analytic_total_efficient_curve(plenty)
    baskets = basket_for_availability_targets(table, [0.8, 0.95])
    assert table["availability"].iloc[0] > 0.95
    assert baskets["cumulative_cost"].tolist() == [0.0, 0.0] and baskets["stock_level_pump_depot"].tolist() == [5, 5]

    short = small(items=[held(pump, 0, {}, {"seal": 1}), radar], number_of_systems=2)
    table = analytic_total_efficient_curve(short)
    assert math.isnan(table["availability"].iloc[0]) and table["availability"].iloc[-1] > 0
    (warning,) = [check for check in postcheck(short, table) if check.level == "warning"]
    assert warning.item == "pump, radar" and warning.finding.startswith("availability is blank in")


def test_the_existing_quantity_is_recorded_once_without_names():
    params = stocked()

    (check,) = [check for check in precompute(None, params) if "Spares already owned" in check.finding]

    assert check.level == "info" and "already owned: 4 in all" in check.finding
    assert "cumulative_cost, cost_cap and max_item_cost count what is bought above them" in check.decision
    names = [item.item_name for item in params.items] + [place for item in params.items for place in places(item) if len(place) > 1]
    assert not any(name in check.finding + check.decision for name in names)
    # with stock at the depot the sites' pipelines are never as long as with none
    assert [("were none already owned" in check.finding) for check in precompute(None, params) if "largest mean" in check.finding] == [True]


def test_the_rows_bounded_are_those_of_the_curves_from_the_existing_quantity():
    params = small(items=[held(small().items[0], 2, {"n": 2}), small().items[1]], cost_cap=8.0)
    pump, radar = params.items
    from_held = model_5_table_rows(as_model_5(params, pump), least_stocks=pump.existing_quantity)

    assert from_held != model_5_table_rows(as_model_5(params, pump))
    assert table_rows(params) == from_held + model_5_table_rows(as_model_5(params, radar)) - 1


def test_a_familys_curve_from_deep_existing_quantity_is_not_told_to_lower_the_cap(monkeypatch):
    params, original = stocked(), compute.model_5.analytic_efficient_curve
    table = analytic_total_efficient_curve(params)
    monkeypatch.setattr(
        compute.model_5,
        "analytic_efficient_curve",
        lambda alone, **keywords: original(alone, **keywords).assign(sru_expected_backorders=-1e-46),
    )

    decisions = {check.item: check.decision for check in postcheck(params, table, raised_precision=True) if check.level == "warning"}

    # only the pump's family starts from some
    assert decisions["pump"].endswith("read their values as zero.")
    assert decisions["radar"].endswith("read their values as zero, or lower cost_cap.")


@pytest.mark.parametrize("seals", [0, 1])
def test_what_removes_a_raised_precision_residue_is_not_a_lower_cap_with_existing_quantity(seals):
    pump, radar = small().items
    params = small(items=[held(pump, srus={"seal": seals}), radar])
    table = analytic_total_efficient_curve(params).assign(expected_backorders=-1e-46)

    (warning, *_) = postcheck(params, table, raised_precision=True)

    assert warning.level == "warning" and "read them as zero" in warning.decision
    assert ("lower cost_cap" in warning.decision) == (seals == 0)


def test_the_defaults_and_the_stocks_are_resolved_from_the_sheets():
    none = resolve(EXAMPLE)
    raw = with_stock(EXAMPLE, [("radar", "south", 2), ("engine", "north", 0)], {"engine": 300}, {"receiver": 4})

    params = resolve(raw)

    engine, radar = params.items
    assert engine.existing_quantity == {"depot": 300, "north": 0, "south": 0, "east": 0} | {sru.sru_name: 0 for sru in engine.srus}
    assert radar.existing_quantity["south"] == 2 and radar.existing_quantity["receiver"] == 4 and sum(radar.existing_quantity.values()) == 6
    # what is bought, whatever is held
    assert [item.max_item_cost for item in params.items] == [item.max_item_cost for item in none.items]
    given = SPEC.tabular.to_frames(raw)
    assert SPEC.tabular.from_frames(given) == raw
    without = {name: sheet for name, sheet in given.items() if name != "site_stocks"}
    for sheets in (without, without | {"site_stocks": given["site_stocks"].iloc[:0]}):
        result = eligibility(SPEC, sheets)
        assert result.can_run and not result.missing


def test_wrong_site_stocks_rows_are_refused_at_their_row():
    stocks = pd.DataFrame({"item_name": ["radar", "radar", "rader", "radar"], "site_name": ["south", "south", "south", "west"], "existing_quantity": 1})

    assert problems(SPEC, frames(SPEC, site_stocks=stocks)) == [
        ("site_stocks", 1, None, "repeated_site_stock", "radar at south has more than one row"),
        ("site_stocks", 2, "item_name", "unknown_site_stocks_name", "rader is not on the items sheet"),
        ("site_stocks", 3, "site_name", "unknown_site_stocks_name", "west is not on the sites sheet"),
    ]


def test_the_final_input_refuses_stock_of_what_the_lru_lacks():
    pump, _ = small().items
    with pytest.raises(ValidationError, match="pump: its site_stocks name west, not among its sites"):
        held(pump, 0, {"west": 1})
    with pytest.raises(ValidationError, match="pump: its sru_stocks name board, not among its srus"):
        held(pump, 0, {}, {"board": 1})
    twice = [SRUStock(sru_name="seal", existing_quantity=1)] * 2
    with pytest.raises(ValidationError, match="sru_name must be unique across the sru_stocks of pump"):
        LRUItem(**{name: getattr(pump, name) for name in LRUItem.model_fields} | {"sru_stocks": twice})


@pytest.mark.parametrize("raised_precision", [False, True])
def test_from_the_pipelines_means_the_curve_is_that_of_the_same_existing_quantity_and_paid_for(raised_precision):
    # the pump's pipelines are 1.6, 2.5 and 1.5 units and its SRUs' 3.5 and 1.2, the radar's 0.9, 1, 2 and 1.8
    off = small(transit_time_depot_to_site=5.0, cost_cap=30.0)
    pump, radar = off.items
    valve, seal = pump.srus
    pump = pump.model_copy(
        update={
            "srus": [
                valve.model_copy(update={"repair_turnaround_time": 7.0}),
                seal.model_copy(update={"repair_turnaround_time": 4.0}),
            ],
            "max_item_cost": 12.0,
            "site_stocks": [SiteStock(site_name="s", existing_quantity=2)],
            "sru_stocks": [SRUStock(sru_name="valve", existing_quantity=1)],
        }
    )
    radar = radar.model_copy(update={"max_item_cost": 14.0})
    off = off.model_copy(update={"items": [pump, radar], "number_of_systems": 20})
    on = off.model_copy(update={"items": [i.model_copy(update={"start_at_pipeline_mean": True}) for i in off.items]})
    starts = {"pump": (1, 2, 2, 3, 1), "radar": (0, 1, 2, 1)}
    costs = {"pump": 3 * 1.0 + 2 * 0.4 + 0.3, "radar": 3 * 1.7 + 0.5}
    held = [
        item.model_copy(
            update={
                "depot_existing_quantity": starts[item.item_name][0],
                "site_stocks": [
                    SiteStock(site_name=site, existing_quantity=stock)
                    for site, stock in zip(SITES, starts[item.item_name][1:3], strict=True)
                ],
                "sru_stocks": [
                    SRUStock(sru_name=sru.sru_name, existing_quantity=stock)
                    for sru, stock in zip(item.srus, starts[item.item_name][3:], strict=True)
                ],
                "max_item_cost": item.max_item_cost - costs[item.item_name],
            }
        )
        for item in off.items
    ]

    table = analytic_total_efficient_curve(on, raised_precision=raised_precision)

    cost = sum(costs.values())
    expected = analytic_total_efficient_curve(
        off.model_copy(update={"items": held, "cost_cap": 30.0 - cost}), raised_precision=raised_precision
    )
    assert table["cumulative_cost"].tolist() == pytest.approx((expected["cumulative_cost"] + cost).tolist(), rel=1e-12)
    pd.testing.assert_frame_equal(
        table.drop(columns="cumulative_cost"), expected.drop(columns="cumulative_cost"), check_exact=True
    )
    assert {item.item_name: stocks_at(table.iloc[0], item) for item in off.items} == starts and len(table) > 5
