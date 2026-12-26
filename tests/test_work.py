import math
import random
import time
from collections.abc import Callable
from decimal import Decimal, localcontext
from functools import partial

import numpy as np
import pytest
from pydantic import BaseModel

from logistics_optim.availability import (
    decimal_fleet_systems_down_at,
    fleet_systems_at,
    fleet_systems_down_work,
)
from logistics_optim.models.depot_multi_site_multi_lru.schema import (
    LRUItem as Model10Item,
)
from logistics_optim.models.depot_multi_site_multi_lru.schema import (
    SiteStock,
)
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru.schema import (
    LRUItem as Model11Item,
)
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru.schema import (
    SRUStock,
)
from logistics_optim.models.depot_multi_site_single_lru.compute import (
    negative_binomial_columns,
)
from logistics_optim.models.depot_multi_site_single_lru.schema import Site
from logistics_optim.models.depot_multi_site_single_lru_multi_sru.schema import (
    Site as Model5Site,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program.schema import (
    OperatingPeriod,
)
from logistics_optim.models.single_site_multi_lru.schema import LRUItem
from logistics_optim.models.single_site_multi_lru_aircraft_availability.schema import (
    Application,
    Item,
    ProductVariant,
)
from logistics_optim.models.single_site_single_lru_multi_sru.schema import SRU
from logistics_optim.pipeline_start import FIELD
from logistics_optim.precision import decimal_context
from logistics_optim.registry import get_model, list_models

# `work` is an upper bound: a run takes at most C_MAX seconds per unit of it on
# the development machine (where a unit, a row of Model 1's recursion, takes
# about UNIT, and runs stay under 4e-6 per unit), with a margin for timer noise and
# a loaded machine; faster machines stay further below
UNIT = 2.5e-6
C_MAX = 7e-6

Variant = tuple[str, BaseModel, bool]

# SRUs whose backorder probabilities run out (cheap) or are left (dear) long
# before the cap: while Model 1's tables were the recursions in doubles, Step 1
# went on buying the cheap one at quotients of rounding residue, one solution
# per spare; from the definitions its quotients stay positive and tiny
RESIDUE_SRUS = [
    SRU(sru_name="cheap", demand_rate=0.1, repair_turnaround_time=1.0, unit_price=0.025),
    SRU(sru_name="dear", demand_rate=1.0, repair_turnaround_time=10.0, unit_price=1.0),
]


def held(item: BaseModel, depot: int, sites: dict[str, int] | None = None, srus: dict[str, int] | None = None) -> BaseModel:
    """An LRU of Model 10 or 11 with this existing quantity; Model 10's horizon is as far above it as it was above none."""
    sites, srus = sites or {}, srus or {}
    update = {
        "depot_existing_quantity": depot,
        "site_stocks": [SiteStock(site_name=name, existing_quantity=stock) for name, stock in sites.items()],
    }
    if isinstance(item, Model10Item):
        update["max_stock_level"] = item.max_stock_level + depot + sum(sites.values())
    else:
        update["sru_stocks"] = [SRUStock(sru_name=name, existing_quantity=stock) for name, stock in srus.items()]
    return item.model_copy(update=update)


def held_everywhere(item: BaseModel, stock: int) -> BaseModel:
    srus = {sru.sru_name: stock for sru in getattr(item, "srus", [])}
    return held(item, stock, {site.site_name: stock for site in item.sites}, srus)


def model_1(p: BaseModel) -> list[Variant]:
    return [
        ("example", p, False),
        ("100k rows", p.model_copy(update={"max_stock_level": 100_000}), False),
        # in doubles at any pipeline mean, every row summed from the tail probabilities
        ("pipeline mean 600", p.model_copy(update={"max_stock_level": 30_000, "demand_rate": 60.0}), False),
        ("pipeline mean 100k", p.model_copy(update={"max_stock_level": 110_000, "demand_rate": 10_000.0}), False),
        ("pipeline mean 1e17", p.model_copy(update={"max_stock_level": 20_000, "demand_rate": 1e16}), False),
        # rows up to the mean, summed from the left tail, from about 39 standard deviations below it
        (
            "pipeline mean 1e6, rows to the mean",
            p.model_copy(update={"max_stock_level": 1_000_000, "demand_rate": 1e5, "number_of_systems": None}),
            False,
        ),
        # a short table whose fleet reaches the mean: the left sums over 39 standard deviations for 11 rows
        (
            "pipeline mean 1e10, fleet at the mean",
            p.model_copy(update={"max_stock_level": 10, "demand_rate": 1e9, "number_of_systems": 10**10}),
            False,
        ),
        ("raised precision", p.model_copy(update={"max_stock_level": 30_000}), True),
        ("raised precision, pipeline mean 3,000", p.model_copy(update={"max_stock_level": 4_000, "demand_rate": 300.0}), True),
        # each exp of a logarithm near -1e17 takes about twice as long
        ("raised precision, pipeline mean 1e17", p.model_copy(update={"max_stock_level": 20_000, "demand_rate": 1e16}), True),
        (
            "raised precision, pipeline mean 1e17, fleet of 20k",
            p.model_copy(update={"max_stock_level": 30, "demand_rate": 1e16, "number_of_systems": 20_000}),
            True,
        ),
        # in doubles the levels N above the rows; in decimals the recursion run N stock levels further
        ("fleet of 100k", p.model_copy(update={"number_of_systems": 100_000}), False),
        (
            "pipeline mean 1e5, fleet of 100k",
            p.model_copy(update={"max_stock_level": 120_000, "demand_rate": 1e4, "number_of_systems": 100_000}),
            False,
        ),
        ("raised precision, fleet of 20k", p.model_copy(update={"number_of_systems": 20_000}), True),
    ]


def model_2(p: BaseModel) -> list[Variant]:
    def items(count: int, scale: int) -> list[BaseModel]:
        return [
            p.items[i % 3].model_copy(
                update={"item_name": f"i{i}", "max_stock_level": p.items[i % 3].max_stock_level * scale}
            )
            for i in range(count)
        ]

    def stocked(count: int, stock: int, more: int) -> list[BaseModel]:
        return [item.model_copy(update={"existing_quantity": stock, "max_stock_level": stock + more}) for item in items(count, 1)]

    # many cheap items run out of backorder probability long before the cap
    cheap = [
        LRUItem(item_name=f"c{i}", demand_rate=0.01, repair_turnaround_time=1.0, unit_price=0.001, max_stock_level=60)
        for i in range(30)
    ]
    dear = LRUItem(item_name="dear", demand_rate=40.0, repair_turnaround_time=10.0, unit_price=1000.0, max_stock_level=10)
    # one cheap item with a long pipeline bought first, among many dear ones
    long = LRUItem(item_name="long", demand_rate=1.0, repair_turnaround_time=300.0, unit_price=1.0, max_stock_level=450)
    dears = [
        LRUItem(item_name=f"d{i}", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1e6, max_stock_level=5)
        for i in range(60)
    ]
    return [
        ("example", p, False),
        ("3 items", p.model_copy(update={"items": items(3, 50), "cost_cap": 3e7}), False),
        ("24 items", p.model_copy(update={"items": items(24, 10), "cost_cap": 5e6}), False),
        ("raised precision", p.model_copy(update={"items": items(3, 30), "cost_cap": 2e7}), True),
        ("residue", p.model_copy(update={"items": [*cheap, dear], "cost_cap": 1e4 + 30 * 60 * 0.001}), False),
        ("one cheap, 60 dear", p.model_copy(update={"items": [long, *dears], "cost_cap": 300.0}), False),
        ("example's items x 150", p.model_copy(update={"items": items(150, 1), "cost_cap": 3e4}), False),
        # the tables hold the rows below the existing quantity too, and few steps are left to buy
        ("much held, little bought", p.model_copy(update={"items": stocked(3, 150_000, 5)}), False),
        ("much held, little bought, raised precision", p.model_copy(update={"items": stocked(3, 5_000, 5)}), True),
        ("held of some items only", p.model_copy(update={"items": [*stocked(12, 2_000, 200), *items(24, 10)[12:]], "cost_cap": 5e6}), False),
        (
            "held of some items only, raised precision",
            p.model_copy(update={"items": [*stocked(2, 1_000, 100), items(3, 10)[2]], "cost_cap": 5e6}),
            True,
        ),
    ]


def model_3(p: BaseModel) -> list[Variant]:
    def sites(count: int) -> list[Site]:
        return [Site(site_name=f"b{i}", demand_rate=p.sites[i % 3].demand_rate) for i in range(count)]

    apart = [Site(site_name=f"b{i}", demand_rate=p.sites[0].demand_rate * share) for i, share in enumerate([5.0, 0.1, 0.005])]
    return [
        ("example", p, False),
        # its loop over the depot stocks runs to the end, as at 30 sites, where the example's stops early
        ("12 sites, metric", p.model_copy(update={"sites": sites(12), "cost_cap": p.cost_cap / 3, "approximation": "metric"}), False),
        ("30 sites", p.model_copy(update={"sites": sites(30), "cost_cap": p.cost_cap / 5}), False),
        # pipelines of very different reach, whose tables are computed together
        ("rates 1,000 times apart", p.model_copy(update={"sites": apart}), False),
        ("raised precision", p.model_copy(update={"cost_cap": p.cost_cap / 2}), True),
        # the sites' tables again, N rows longer, and N x N pairs convolved a site and row
        ("fleet of 400", p.model_copy(update={"number_of_systems": 400}), False),
        ("12 sites, fleet of 200", p.model_copy(update={"sites": sites(12), "cost_cap": p.cost_cap / 3, "number_of_systems": 200}), False),
        ("raised precision, fleet of 100", p.model_copy(update={"cost_cap": p.cost_cap / 2, "number_of_systems": 100}), True),
    ]


def model_4(p: BaseModel) -> list[Variant]:
    def srus(count: int) -> list[BaseModel]:
        return [p.srus[i % 3].model_copy(update={"sru_name": f"s{i}"}) for i in range(count)]

    return [
        ("example", p, False),
        ("20 SRUs", p.model_copy(update={"srus": srus(20), "cost_cap": 1e6}), False),
        ("200 SRUs", p.model_copy(update={"srus": srus(200), "cost_cap": 5e4}), False),
        ("raised precision", p.model_copy(update={"srus": srus(3), "cost_cap": 5e5}), True),
        ("residue", p.model_copy(update={"srus": RESIDUE_SRUS, "cost_cap": 52.0, "unit_price": 1e3}), False),
        # each LRU table as many rows longer as there are systems
        ("fleet of 2000", p.model_copy(update={"number_of_systems": 2000}), False),
        ("raised precision, fleet of 500", p.model_copy(update={"srus": srus(3), "cost_cap": 5e5, "number_of_systems": 500}), True),
    ]


def model_5(p: BaseModel) -> list[Variant]:
    def variant(cost_cap: float, sites: int, srus: int, lru_cost: float) -> BaseModel:
        return p.model_copy(
            update={
                # the fleet's demand rate kept as it is
                "sites": [
                    Model5Site(
                        site_name=f"b{i}",
                        demand_rate=p.sites[i % 3].demand_rate * 3 / sites,
                        unit_price=p.sites[i % 3].unit_price * lru_cost,
                    )
                    for i in range(sites)
                ],
                "srus": [p.srus[i % 3].model_copy(update={"sru_name": f"s{i}"}) for i in range(srus)],
                "cost_cap": cost_cap,
                "depot_unit_price": p.depot_unit_price * lru_cost,
            }
        )

    residue = p.model_copy(
        update={
            "srus": RESIDUE_SRUS,
            "cost_cap": 48.0,
            "depot_unit_price": 1e3,
            "sites": [Model5Site(site_name="b0", demand_rate=1.1, unit_price=1e3)],
        }
    )
    return [
        ("example", p, False),
        ("12 sites", variant(7e5, 12, 3, 1.0), False),
        # far past where the depot's backorders vanish, where most of Step 2 is efficient
        ("cheap LRU", variant(1.5e6, 3, 3, 0.5), False),
        ("raised precision", variant(5e5, 3, 3, 1.0), True),
        ("residue", residue, False),
        # sites far cheaper than the depot and the SRUs, whose prices set the allowance on the cap
        (
            "cheap sites",
            p.model_copy(
                update={
                    "sites": [site.model_copy(update={"unit_price": 1.0}) for site in p.sites],
                    "depot_unit_price": 1.9e13,
                    "srus": [sru.model_copy(update={"unit_price": 1.9e13}) for sru in p.srus],
                    "cost_cap": 1.0,
                }
            ),
            False,
        ),
        ("no repair or transit time to the depot", p.model_copy(update={"repair_turnaround_time_sru_in_stock": 0.0, "transit_time_site_to_depot": 0.0, "cost_cap": p.cost_cap / 2}), False),
        ("30 sites", variant(p.cost_cap, 30, 3, 1.0), False),
        (
            "unequal site prices",
            p.model_copy(
                update={
                    "sites": [
                        site.model_copy(update={"unit_price": cost})
                        for site, cost in zip(p.sites, [15_000.0, 61_000.0, 240_000.0], strict=True)
                    ]
                }
            ),
            False,
        ),
        # Model 4's bound on Step 2's points just below STEP_2_ROWS_COMPUTED (19,911),
        # where Steps 1-2 are computed, and just above it (20,040), where they are not
        ("Step 2 computed", p.model_copy(update={"cost_cap": 3.03e6}), False),
        ("Step 2 not computed", p.model_copy(update={"cost_cap": 3.04e6}), False),
        # pipelines of very different reach, whose tables are computed together
        (
            "rates 1,000 times apart",
            p.model_copy(
                update={
                    "sites": [
                        site.model_copy(update={"demand_rate": p.sites[0].demand_rate * share})
                        for site, share in zip(p.sites, [2.0, 0.05, 0.002], strict=True)
                    ]
                }
            ),
            False,
        ),
        # the sites' tables again, N rows longer, and N x N pairs convolved a site and row
        ("fleet of 300", p.model_copy(update={"number_of_systems": 300}), False),
        ("12 sites, fleet of 100", variant(7e5, 12, 3, 1.0).model_copy(update={"number_of_systems": 100}), False),
        ("raised precision, fleet of 60", variant(5e5, 3, 3, 1.0).model_copy(update={"number_of_systems": 60}), True),
    ]


MODEL_8 = "single_site_multi_lru_aircraft_availability"


def model_8(p: BaseModel) -> list[Variant]:
    def scaled(count: int, scale: int, product_variants: int = 2, quantity_per_system: int = 1, share: float = 1.0, rate: float = 1.0) -> BaseModel:
        items = [
            Item(
                item_name=f"i{i}",
                demand_rate=p.items[i % 4].demand_rate * rate,
                repair_turnaround_time=p.items[i % 4].repair_turnaround_time,
                unit_price=p.items[i % 4].unit_price,
                max_stock_level=p.items[i % 4].max_stock_level * scale,
            )
            for i in range(count)
        ]
        kinds = [ProductVariant(product_variant_name=f"s{k}", number_of_systems=40 // product_variants + 1, operating_hours_per_system=1.0 + k % 3) for k in range(product_variants)]
        applications = [
            Application(item_name=item.item_name, product_variant_name=kind.product_variant_name, quantity_per_system=quantity_per_system, application_share=share)
            for item in items
            for kind in kinds
        ]
        return p.model_copy(update={"items": items, "product_variants": kinds, "applications": applications})

    # many cheap items whose availability is lost in rounding long before the cap
    cheap = [Item(item_name=f"c{i}", demand_rate=0.01, repair_turnaround_time=1.0, unit_price=0.001, max_stock_level=60) for i in range(30)]
    dear = Item(item_name="dear", demand_rate=3.0, repair_turnaround_time=10.0, unit_price=1000.0, max_stock_level=10)
    residue_product_variant = ProductVariant(product_variant_name="s", number_of_systems=40)
    residue = p.model_copy(
        update={
            "items": [*cheap, dear],
            "product_variants": [residue_product_variant],
            "applications": [Application(item_name=i.item_name, product_variant_name="s", quantity_per_system=1, application_share=1.0) for i in [*cheap, dear]],
            "cost_cap": 1e4 + 30 * 60 * 0.001,
        }
    )
    stocked = [
        Item(item_name=f"h{i}", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=5, existing_quantity=5)
        for i in range(200)
    ]
    held = p.model_copy(
        update={
            "items": stocked,
            "product_variants": [residue_product_variant],
            "applications": [Application(item_name=i.item_name, product_variant_name="s", quantity_per_system=1, application_share=1.0) for i in stocked],
        }
    )
    def hourly(count: int, product_variants: int, max_stock_level: int, share: float = 1.0) -> BaseModel:
        items = [
            Item(item_name=f"f{i}", demand_rate=0.001, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=max_stock_level, demand_per_operating_hour=True)
            for i in range(count)
        ]
        kinds = [ProductVariant(product_variant_name=f"s{k}", number_of_systems=1, operating_hours_per_system=1.0 + k) for k in range(product_variants)]
        applications = [
            Application(item_name=item.item_name, product_variant_name=kind.product_variant_name, quantity_per_system=1, application_share=share)
            for item in items
            for kind in kinds
        ]
        return p.model_copy(update={"items": items, "product_variants": kinds, "applications": applications, "cost_cap": 1e9})

    def unused(count: int, product_variants: int, cost_cap: float) -> BaseModel:
        items = [Item(item_name=f"u{i}", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=3) for i in range(count)]
        kinds = [ProductVariant(product_variant_name=f"s{k}", number_of_systems=2) for k in range(product_variants)]
        applications = [Application(item_name=item.item_name, product_variant_name="s0", quantity_per_system=1, application_share=1.0) for item in items]
        return p.model_copy(update={"items": items, "product_variants": kinds, "applications": applications, "cost_cap": cost_cap})

    def applied(empty: float, product_variants: int, max_stock_level: int, count: int = 1, share: float = 1.0) -> BaseModel:
        # one aircraft per product variant, every item once on each, a share `empty` of its slots
        # empty at stock 0
        items = [
            Item(item_name=f"q{i}", demand_rate=empty * share * product_variants / 10.0, repair_turnaround_time=10.0, unit_price=1.0, max_stock_level=max_stock_level)
            for i in range(count)
        ]
        kinds = [ProductVariant(product_variant_name=f"s{k}", number_of_systems=1) for k in range(product_variants)]
        applications = [
            Application(item_name=item.item_name, product_variant_name=kind.product_variant_name, quantity_per_system=1, application_share=share)
            for item in items
            for kind in kinds
        ]
        return p.model_copy(update={"items": items, "product_variants": kinds, "applications": applications, "cost_cap": 1e9})

    return [
        ("example", p, False),
        # many applications at raised precision, x above 0.01: a Decimal logarithm per term, and on a share an
        # exponential and a logarithm more
        ("half the slots empty on 600 product variants, raised precision", applied(0.5, 600, 10), True),
        ("2% of the slots empty on 300 product variants, raised precision", applied(0.02, 300, 30), True),
        ("half the slots empty on a share of 300 product variants, raised precision", applied(0.5, 300, 10, share=0.5), True),
        ("1% of the slots empty, a share of 200 product variants, 3 items", applied(0.0098, 200, 20, count=3, share=0.5), True),
        # the same with one unit to buy, where each application's fixed cost at raised precision weighs most
        ("half the slots empty on a share of 1000 product variants, 1 level, raised precision", applied(0.5, 1000, 1, share=0.5), True),
        ("1 hourly item on a share of 300 product variants, 1 level, raised precision", hourly(1, 300, 1, share=0.3), True),
        # many applications per stock level: the use factors and the checks per application
        ("1 hourly item on 3000 product variants, nothing to buy", hourly(1, 3000, 0), False),
        ("2 hourly items on 500 product variants, on a share", hourly(2, 500, 0, share=0.3), False),
        ("30 hourly items on 30 product variants, 1 level", hourly(30, 30, 1), True),
        # many product variants no item is on: the passes over the product variants, and postcheck's
        # check of items never bought
        ("1 item, 20000 product variants without it", unused(1, 20_000, 1e9), False),
        ("300 items never bought, 5000 product variants without them", unused(300, 5_000, 0.5), False),
        ("300 items never bought, 5000 product variants without them, raised precision", unused(300, 5_000, 0.5), True),
        ("4 items", scaled(4, 50).model_copy(update={"cost_cap": 3e8}), False),
        ("40 items", scaled(40, 10).model_copy(update={"cost_cap": 5e7}), False),
        ("raised precision", scaled(4, 20).model_copy(update={"cost_cap": 3e7}), True),
        ("residue", residue, False),
        # pipelines near the installed units, on half the aircraft: units bought in groups
        ("groups", scaled(8, 5, product_variants=1, quantity_per_system=4, share=0.5, rate=7.0).model_copy(update={"cost_cap": 1e8}), False),
        ("30 product variants", scaled(8, 5, product_variants=30).model_copy(update={"cost_cap": 1e8}), False),
        ("example's items x 150", scaled(150, 1).model_copy(update={"cost_cap": 3e6}), False),
        # the checks' fixed cost per item, with nothing to buy
        ("200 items held", held, True),
    ]


def model_9(p: BaseModel) -> list[Variant]:
    def items(count: int, scale: int = 1) -> list[BaseModel]:
        return [
            p.items[i % 4].model_copy(
                update={"item_name": f"i{i}", "max_stock_level": p.items[i % 4].max_stock_level * scale}
            )
            for i in range(count)
        ]

    # a peak forty times the example's, its radar's pipeline above 500 units
    peak = [period.model_copy(update={"operating_hours_per_day": period.operating_hours_per_day * 40}) for period in p.operating_program]
    cheap = [p.items[0].model_copy(update={"item_name": f"c{i}", "unit_price": 1.0, "max_stock_level": 20}) for i in range(80)]

    def shallow(count: int, depth: int) -> list[BaseModel]:
        return [item.model_copy(update={"max_stock_level": depth}) for item in items(count)]

    def daily(count: int) -> list[BaseModel]:
        return [OperatingPeriod(from_day=d, operating_hours_per_day=48.0 + d % 7) for d in range(count)]

    def long_program(item_count: int, days: int) -> BaseModel:
        shallow = [item.model_copy(update={"max_stock_level": 2}) for item in items(item_count)]
        return p.model_copy(
            update={
                "items": shallow,
                "operating_program": daily(days),
                "evaluation_day": days - 1,
                "number_of_systems": 1,
                "cost_cap": 1e12,
            }
        )
    return [
        ("example", p, False),
        ("raised precision", p, True),
        ("400 systems", p.model_copy(update={"number_of_systems": 400}), False),
        ("40 items", p.model_copy(update={"items": items(40)}), False),
        ("items 5 times as deep", p.model_copy(update={"items": items(4, 5)}), False),
        ("deep, raised precision", p.model_copy(update={"items": items(2, 6)}), True),
        (
            "pipeline mean 520",
            p.model_copy(
                update={
                    "operating_program": peak,
                    "items": [p.items[0].model_copy(update={"max_stock_level": 700})],
                    "cost_cap": 1e12,
                }
            ),
            False,
        ),
        (
            "40 items, 200 systems, metric",
            p.model_copy(update={"items": items(40), "number_of_systems": 200, "approximation": "metric"}),
            False,
        ),
        ("80 cheap items, 1,600 steps", p.model_copy(update={"items": cheap, "number_of_systems": 50, "cost_cap": 1e9}), False),
        ("one item, one system", p.model_copy(update={"items": items(1), "number_of_systems": 1}), False),
        ("100 items, 800 daily periods", long_program(100, 800), False),
        ("300 items, 300 daily periods", long_program(300, 300), False),
        ("one item, 10,000 daily periods", long_program(1, 10_000), False),
        ("900 items, one period", long_program(900, 1), False),
        # few rows per item and many values of D: the shopping list's fixed costs per item and D.
        # These three and the decimal one below set the low end of the range the README states; they
        # pass the 7 microseconds without the decimal terms too, so they guard the range, not the terms
        ("one item of no stock, 5,000 systems", p.model_copy(update={"items": shallow(1, 0), "number_of_systems": 5_000}), False),
        ("60 items of no stock, 300 systems", p.model_copy(update={"items": shallow(60, 0), "number_of_systems": 300}), False),
        (
            "20 items 3 deep, 100 systems, raised precision",
            p.model_copy(update={"items": shallow(20, 3), "number_of_systems": 100, "cost_cap": 1e12}),
            True,
        ),
        # the peak's item, its confidences next to 0 at little stock, at 30 values of D
        (
            "pipeline mean 520, 100 deep, 30 systems",
            p.model_copy(
                update={
                    "operating_program": peak,
                    "items": [p.items[0].model_copy(update={"max_stock_level": 100})],
                    "number_of_systems": 30,
                    "cost_cap": 1e12,
                }
            ),
            False,
        ),
    ]


def model_6(p: BaseModel) -> list[Variant]:
    def sites(count: int) -> list[Site]:
        return [Site(site_name=f"b{i}", demand_rate=p.sites[i % 3].demand_rate) for i in range(count)]

    return [
        ("example", p, False),
        ("12 sites", p.model_copy(update={"sites": sites(12), "cost_cap": p.cost_cap * 1.5}), False),
        ("30 sites", p.model_copy(update={"sites": sites(30), "cost_cap": p.cost_cap * 2}), False),
        ("raised precision", p, True),
        # the pooled system's pipeline above 500 where Model 3's are not
        ("pooled above 500", p.model_copy(update={"transit_time_depot_to_site": 800.0}), False),
    ]


def model_7(p: BaseModel) -> list[Variant]:
    # a symmetric network at M = 30, its box 2M on every variable
    symmetric = p.model_copy(
        update={
            "number_of_systems": 30,
            "demand_rate_per_system": 1.0,
            "share_to_site_repair": 0.5,
            "share_site_repair_to_depot": 0.5,
            "site_mean_repair_time": 0.2,
            "depot_mean_repair_time": 0.2,
            "max_stock_level": 60,
            "max_site_channels": 60,
            "max_depot_channels": 60,
        }
    )
    return [
        ("example", p, False),
        ("symmetric box at M = 30", symmetric, False),
        ("300 systems", p.model_copy(update={"number_of_systems": 300, "max_stock_level": 60, "max_site_channels": 40, "max_depot_channels": 50}), False),
        ("many spares, few channels", p.model_copy(update={"max_stock_level": 400, "max_site_channels": 3, "max_depot_channels": 8}), False),
        ("one channel each", p.model_copy(update={"max_stock_level": 2000, "max_site_channels": 1, "max_depot_channels": 1}), False),
        # few terms per pair of channel numbers: the pairs' fixed costs dominate
        ("many depot channels, few spares", p.model_copy(update={"number_of_systems": 29, "max_stock_level": 4, "max_site_channels": 19, "max_depot_channels": 33}), False),
        # records the shape DEPOT_CHANNEL_WORK is for; it ran under C_MAX before that term too
        ("one site channel, many depot channels", p.model_copy(update={"number_of_systems": 29, "max_stock_level": 4, "max_site_channels": 1, "max_depot_channels": 33}), False),
        ("no spares, a square box", p.model_copy(update={"number_of_systems": 30, "max_stock_level": 0, "max_site_channels": 30, "max_depot_channels": 60}), False),
        ("raised precision", p.model_copy(update={"max_stock_level": 12, "max_site_channels": 6, "max_depot_channels": 12}), True),
        ("raised precision, 200 systems", p.model_copy(update={"number_of_systems": 200, "max_stock_level": 4, "max_site_channels": 3, "max_depot_channels": 3}), True),
        # few products per factor: the exponentials dominate, kept (a square box) or beyond KEPT_FACTORS
        ("raised precision, no spares, a square box", p.model_copy(update={"number_of_systems": 30, "max_stock_level": 0, "max_site_channels": 30, "max_depot_channels": 30}), True),
        ("raised precision, 1000 systems, 110 site channels", p.model_copy(update={"number_of_systems": 1000, "max_stock_level": 0, "max_site_channels": 110, "max_depot_channels": 2}), True),
    ]


MODEL_10 = "depot_multi_site_multi_lru"


def model_10(p: BaseModel) -> list[Variant]:
    def items(count: int, depth: int, sites: int = 3) -> list[Model10Item]:
        # every site's rate its own, so that no two share a table
        return [
            p.items[i % 3].model_copy(
                update={
                    "item_name": f"i{i}",
                    "max_stock_level": depth,
                    "sites": [
                        Site(site_name=f"b{j}", demand_rate=p.items[i % 3].sites[j % 3].demand_rate * (1 + j / 1000))
                        for j in range(sites)
                    ],
                }
            )
            for i in range(count)
        ]

    cheap = p.items[0].model_copy(update={"item_name": "cheap", "unit_price": 1.0, "max_stock_level": 120})
    return [
        ("example", p, False),
        ("raised precision", p.model_copy(update={"items": items(3, 20)}), True),
        ("40 LRUs, 4 spares each", p.model_copy(update={"items": items(40, 4)}), False),
        ("20 LRUs, 4 spares each, raised precision", p.model_copy(update={"items": items(20, 4)}), True),
        # the fixed costs of an LRU's curve and of its checks, with nothing to buy
        ("100 LRUs of no spares", p.model_copy(update={"items": items(100, 0)}), False),
        ("2 LRUs of no spares", p.model_copy(update={"items": items(2, 0)}), False),
        ("2 LRUs, 60 sites", p.model_copy(update={"items": items(2, 6, 60)}), False),
        ("2 LRUs, 40 sites, raised precision", p.model_copy(update={"items": items(2, 6, 40)}), True),
        ("one cheap LRU to its horizon, 10 dear", p.model_copy(update={"items": [cheap, *items(10, 3)], "cost_cap": 1e9}), False),
        # every curve is computed as far as the cap alone would buy, and few steps fit under it together
        ("30 LRUs, a cap of a few spares", p.model_copy(update={"items": items(30, 80), "cost_cap": 2e4}), False),
        # every table has the rows below the existing quantity too: a site's again at every depot
        # stock
        ("much held, little bought", p.model_copy(update={"items": [held_everywhere(item, 20_000) for item in items(3, 4)]}), False),
        (
            "much held, little bought, raised precision",
            p.model_copy(update={"items": [held_everywhere(item, 500) for item in items(3, 4)]}),
            True,
        ),
        # the held rows alone, with nothing to buy
        ("much held, nothing to buy", p.model_copy(update={"items": [held_everywhere(item, 500_000) for item in items(3, 0)]}), False),
        (
            "much held, nothing to buy, raised precision",
            p.model_copy(update={"items": [held_everywhere(item, 2_000) for item in items(3, 0)]}),
            True,
        ),
        # only some places' tables are longer, and the others' pipelines as they were
        ("held at some places only", p.model_copy(update={"items": [held(item, 0, {"b1": 5_000}) for item in items(3, 20)]}), False),
        ("held at the depot of one LRU only", p.model_copy(update={"items": [held(items(1, 20)[0], 5_000), *items(3, 20)[1:]]}), False),
        (
            "held at some places only, raised precision",
            p.model_copy(update={"items": [held(item, 0, {"b1": 200}) for item in items(3, 12)]}),
            True,
        ),
    ]


MODEL_11 = "depot_multi_site_multi_lru_multi_sru"


def model_11(p: BaseModel) -> list[Variant]:
    def families(count: int, cap: float, sites: int = 3, srus: int | None = None) -> list[BaseModel]:
        # every site's and SRU's rate its own, so that no two share a table; the fleet's rate kept as it is
        items = []
        for i in range(count):
            item = p.items[i % 2]
            items.append(
                item.model_copy(
                    update={
                        "item_name": f"i{i}",
                        "max_item_cost": cap,
                        "sites": [
                            Site(site_name=f"b{j}", demand_rate=item.sites[j % 3].demand_rate * 3 / sites * (1 + (i + j) / 1000))
                            for j in range(sites)
                        ],
                        "srus": [
                            item.srus[k % len(item.srus)].model_copy(update={"sru_name": f"i{i}s{k}", "demand_rate": item.srus[k % len(item.srus)].demand_rate * (1 + i / 1000) * len(item.srus) / (srus or len(item.srus))})
                            for k in range(srus or len(item.srus))
                        ],
                    }
                )
            )
        return items

    cheap = families(1, 1.0)[0].model_copy(
        update={
            "item_name": "cheap",
            "unit_price": 1.0,
            "srus": [sru.model_copy(update={"unit_price": 1.0}) for sru in families(1, 1.0)[0].srus],
            # about its default horizon at a price of 1
            "max_item_cost": 120.0,
        }
    )
    return [
        ("example", p, False),
        ("raised precision", p, True),
        ("10 families", p.model_copy(update={"items": families(10, 3e5), "cost_cap": 2e6}), False),
        ("10 families, raised precision", p.model_copy(update={"items": families(10, 2e5), "cost_cap": 1e6}), True),
        # the fixed costs of a family's curve and of its checks, with little to buy
        ("40 families of a few spares", p.model_copy(update={"items": families(40, 6e4), "cost_cap": 2e6}), False),
        ("2 families of nothing", p.model_copy(update={"items": families(2, 1.0)}), False),
        ("2 families, 12 sites", p.model_copy(update={"items": families(2, 5e5, 12)}), False),
        # the least backorders of the later depot stocks are computed, and nearly every depot stock is gone through all the same
        ("2 families, 30 sites", p.model_copy(update={"items": families(2, 3e5, 30)}), False),
        ("2 families, 8 SRUs each", p.model_copy(update={"items": families(2, 4e5, srus=8)}), False),
        ("2 families, 8 SRUs each, raised precision", p.model_copy(update={"items": families(2, 2e5, srus=8)}), True),
        ("one cheap family to its horizon, 4 dear", p.model_copy(update={"items": [cheap, *families(4, 2e5)], "cost_cap": 1e9}), False),
        # every table has the rows below the existing quantity too: the depot's at every SRU
        # solution, a site's at every efficient solution of Step 2
        ("much held, little bought", p.model_copy(update={"items": [held_everywhere(item, 5_000) for item in families(2, 1.5e5)]}), False),
        (
            "much held, little bought, raised precision",
            p.model_copy(update={"items": [held_everywhere(item, 300) for item in families(2, 1.5e5)]}),
            True,
        ),
        # the held rows alone, with nothing to buy
        ("much held, nothing to buy", p.model_copy(update={"items": [held_everywhere(item, 1_000_000) for item in families(2, 1.0)]}), False),
        (
            "much held, nothing to buy, raised precision",
            p.model_copy(update={"items": [held_everywhere(item, 3_000) for item in families(2, 1.0)]}),
            True,
        ),
        # only some places' tables are longer, and the others' pipelines as they were
        ("held at one site only", p.model_copy(update={"items": [held(item, 0, {"b1": 5_000}) for item in families(2, 3e5)]}), False),
        ("held at the depot only", p.model_copy(update={"items": [held(item, 5_000) for item in families(2, 3e5)]}), False),
        (
            "held of one SRU only",
            p.model_copy(update={"items": [held(item, 0, {}, {item.srus[0].sru_name: 100_000}) for item in families(2, 3e5)]}),
            False,
        ),
        (
            "held at one site only, raised precision",
            p.model_copy(update={"items": [held(item, 0, {"b1": 300}) for item in families(2, 2e5)]}),
            True,
        ),
        (
            "held at the depot only, raised precision",
            p.model_copy(update={"items": [held(item, 300) for item in families(2, 2e5)]}),
            True,
        ),
    ]


VARIANTS: dict[str, Callable[[BaseModel], list[Variant]]] = {
    "single_site_single_lru": model_1,
    "single_site_multi_lru": model_2,
    "depot_multi_site_single_lru": model_3,
    "single_site_single_lru_multi_sru": model_4,
    "depot_multi_site_single_lru_multi_sru": model_5,
    "depot_multi_site_single_lru_lateral": model_6,
    "finite_fleet_repair_channels": model_7,
    MODEL_8: model_8,
    "depot_single_site_multi_lru_operating_program": model_9,
    MODEL_10: model_10,
    MODEL_11: model_11,
}


def random_input(name: str, p: BaseModel, rng: random.Random) -> BaseModel:
    """An input of `name` with prices, rates and times spread over orders of magnitude."""

    def spread(low: float, high: float) -> float:
        return 10 ** rng.uniform(low, high)

    def some_stock(most: int = 30) -> int:
        return rng.choice([0, 0, rng.randint(0, most)])

    if name == "single_site_single_lru":
        return p.model_copy(
            update={"demand_rate": spread(-2, 2), "repair_turnaround_time": spread(-1, 2), "max_stock_level": rng.randint(1, 10_000)}
        )
    if name == "single_site_multi_lru":
        items = [
            LRUItem(
                item_name=f"i{j}",
                demand_rate=spread(-2, 1),
                repair_turnaround_time=spread(-1, 2.5),
                unit_price=spread(0, 4),
                max_stock_level=(level := rng.randint(1, 2000)),
                existing_quantity=some_stock(min(level, 30)),
            )
            for j in range(rng.randint(2, 40))
        ]
        return p.model_copy(update={"items": items, "cost_cap": spread(1, 6)})
    if name == MODEL_8:
        product_variants = [
            ProductVariant(product_variant_name=f"s{k}", number_of_systems=rng.randint(1, 40), operating_hours_per_system=spread(-1, 1))
            for k in range(rng.randint(1, 4))
        ]
        items = [
            Item(
                item_name=f"i{j}",
                demand_rate=spread(-2, 1),
                repair_turnaround_time=spread(-1, 2),
                unit_price=spread(0, 4),
                max_stock_level=(level := rng.randint(1, 2000)),
                existing_quantity=some_stock(min(level, 30)),
            )
            for j in range(rng.randint(1, 30))
        ]
        applications = [
            Application(item_name=item.item_name, product_variant_name=kind.product_variant_name, quantity_per_system=rng.randint(1, 4), application_share=rng.choice([1.0, spread(-1, 0)]))
            for item in items
            for kind in product_variants
            if kind is product_variants[0] or rng.random() < 0.5
        ]
        return p.model_copy(update={"items": items, "product_variants": product_variants, "applications": applications, "cost_cap": spread(1, 6)})
    if name == "depot_multi_site_single_lru":
        sites = [Site(site_name=f"b{j}", demand_rate=spread(-2, 0.7)) for j in range(rng.randint(1, 12))]
        return p.model_copy(
            update={
                "sites": sites,
                "unit_price": spread(0, 3),
                "cost_cap": spread(1, 4),
                "repair_turnaround_time": spread(-1, 1.5),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    if name == MODEL_10:
        sites = [f"b{j}" for j in range(rng.randint(1, 6))]
        items = [
            held(
                Model10Item(
                    item_name=f"i{i}",
                    unit_price=spread(0, 3),
                    repair_turnaround_time=spread(-1, 1.5),
                    sites=[Site(site_name=site, demand_rate=spread(-2, 0.7)) for site in sites],
                    max_stock_level=rng.randint(0, 40),
                ),
                some_stock(),
                {site: some_stock() for site in sites},
            )
            for i in range(rng.randint(2, 8))
        ]
        return p.model_copy(
            update={
                "items": items,
                "cost_cap": spread(1, 4),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    if name == MODEL_11:
        sites = [f"b{j}" for j in range(rng.randint(1, 5))]
        items = [
            Model11Item(
                item_name=f"i{i}",
                unit_price=spread(0, 3),
                repair_turnaround_time_sru_in_stock=rng.choice([0.0, spread(-1, 1.5)]),
                sites=[Site(site_name=site, demand_rate=spread(-2, 0.7)) for site in sites],
                srus=[
                    SRU(sru_name=f"i{i}s{k}", demand_rate=spread(-2, 0.5), repair_turnaround_time=spread(-1, 2), unit_price=spread(-1, 3))
                    for k in range(rng.randint(1, 4))
                ],
                max_item_cost=spread(1, 4.5),
            )
            for i in range(rng.randint(2, 6))
        ]
        items = [
            held(item, some_stock(), {site: some_stock() for site in sites}, {sru.sru_name: some_stock() for sru in item.srus})
            for item in items
        ]
        return p.model_copy(
            update={
                "items": items,
                "cost_cap": spread(1, 4.5),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
            }
        )
    if name == "depot_single_site_multi_lru_operating_program":
        items = [
            p.items[0].model_copy(
                update={
                    "item_name": f"i{j}",
                    "unit_price": spread(0, 4),
                    "removals_per_operating_hour": spread(-4, -1),
                    "quantity_per_system": rng.choice([1, 1, 2, 4]),
                    "depot_repair_share": rng.random(),
                    "site_repair_turnaround_time": rng.randint(0, 10),
                    "order_and_shipping_time": rng.randint(0, 15),
                    "depot_repair_and_transit_time": rng.randint(0, 60),
                    "max_stock_level": rng.randint(0, 60),
                }
            )
            for j in range(rng.randint(1, 8))
        ]
        days = sorted(rng.sample(range(1, 40), rng.randint(0, 4)))
        program = [OperatingPeriod(from_day=day, operating_hours_per_day=spread(0, 3)) for day in [0, *days]]
        return p.model_copy(
            update={
                "items": items,
                "operating_program": program,
                "evaluation_day": rng.randint(0, 50),
                "number_of_systems": rng.randint(1, 100),
                "cost_cap": spread(1, 6),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    if name == "depot_multi_site_single_lru_lateral":
        sites = [Site(site_name=f"b{j}", demand_rate=spread(-2, 0.7)) for j in range(rng.randint(2, 12))]
        return p.model_copy(
            update={
                "sites": sites,
                "unit_price": spread(0, 3),
                "cost_cap": spread(1, 4),
                "repair_turnaround_time": spread(-1, 1.5),
                "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
                "transit_time_depot_to_site": spread(-1, 1.5),
                "lateral_transit_time": rng.choice([0.0, spread(-1, 1)]),
            }
        )
    if name == "finite_fleet_repair_channels":
        return p.model_copy(
            update={
                "number_of_systems": rng.randint(1, 300),
                "demand_rate_per_system": spread(-3, 0),
                "share_to_site_repair": rng.choice([1.0, rng.uniform(0.01, 1)]),
                "share_site_repair_to_depot": rng.choice([0.0, 1.0, rng.uniform(0, 1)]),
                "site_mean_repair_time": spread(-1, 1.5),
                "depot_mean_repair_time": spread(-1, 2),
                "unit_price": spread(0, 4),
                "site_channel_cost": spread(0, 4),
                "depot_channel_cost": spread(0, 4),
                "max_stock_level": rng.randint(0, 100),
                "max_site_channels": rng.randint(1, 40),
                "max_depot_channels": rng.randint(1, 40),
            }
        )
    srus = [
        SRU(sru_name=f"s{j}", demand_rate=spread(-2, 0.5), repair_turnaround_time=spread(-1, 2.5), unit_price=spread(-1, 4))
        for j in range(rng.randint(1, 6))
    ]
    if name == "single_site_single_lru_multi_sru":
        return p.model_copy(
            update={
                "srus": srus,
                "unit_price": spread(0, 4),
                "repair_turnaround_time_sru_in_stock": spread(-1, 1.5),
                "cost_cap": spread(1, 5),
                "approximation": rng.choice(["metric", "vari-metric"]),
            }
        )
    sites = [
        Model5Site(site_name=f"b{j}", demand_rate=spread(-2, 0.7), unit_price=spread(0, 4))
        for j in range(rng.randint(1, 6))
    ]
    return p.model_copy(
        update={
            "srus": srus,
            "sites": sites,
            "depot_unit_price": spread(0, 4),
            "repair_turnaround_time_sru_in_stock": rng.choice([0.0, spread(-1, 1.5)]),
            "transit_time_site_to_depot": rng.choice([0.0, spread(-1, 1)]),
            "transit_time_depot_to_site": rng.choice([0.0, spread(-1, 1)]),
            "cost_cap": spread(1, 5),
        }
    )


# random inputs per model, each with at most this much work, so that they run fast
RANDOM_INPUTS = 15
RANDOM_WORK = 3e4
# several curves each, so that all but the smallest inputs are above that
RANDOM_WORK_OF = {MODEL_10: 2e5, MODEL_11: 1e6}


def random_variants(name: str, p: BaseModel) -> list[Variant]:
    spec = get_model(name)
    rng = random.Random(name)
    variants = []
    while len(variants) < RANDOM_INPUTS:
        params, raised = random_input(name, p, rng), rng.random() < 0.2
        try:
            spec.precompute(None, params, raised_precision=raised)
        except ValueError:
            continue
        if spec.work(params, raised_precision=raised) > RANDOM_WORK_OF.get(name, RANDOM_WORK):
            continue
        variants.append((f"random {len(variants)}", params, raised))
    return variants


def from_the_pipelines_means(params: BaseModel) -> BaseModel:
    """`params` with `start_at_pipeline_mean` on for every item."""
    on = {FIELD: True}
    if FIELD in type(params).model_fields:
        return params.model_copy(update=on)
    return params.model_copy(update={"items": [item.model_copy(update=on) for item in params.items]})


WITH_A_START = [spec.name for spec in list_models() if FIELD in set(spec.tabular.column_docs()["column"])]


def started_variants(name: str, p: BaseModel) -> list[Variant]:
    if name not in WITH_A_START:
        return []
    params = from_the_pipelines_means(p)
    return [("from the pipelines' means", params, False), ("from the pipelines' means, raised precision", params, True)]


# models whose `work` bounds their precompute and postcheck too, not only the core table
CHECKS_IN_WORK = {MODEL_8, MODEL_10, MODEL_11}


def run_time(name: str, params: BaseModel, raised: bool) -> float:
    spec = get_model(name)
    start = time.perf_counter()
    if name in CHECKS_IN_WORK:
        spec.precompute(None, params, raised_precision=raised)
    table = spec.core_table(params, raised_precision=raised)
    if name in CHECKS_IN_WORK:
        spec.postcheck(params, table, raised_precision=raised)
    return time.perf_counter() - start


def fastest_of_three(name: str, params: BaseModel, raised: bool) -> float:
    return min(run_time(name, params, raised) for _ in range(3))


# seconds: other work on the machine often outlasts several short runs that follow each other at once
PAUSE = 5


def fastest_until_within(cases: list[tuple[float, Callable[[], float]]], *, most_runs: int = 6) -> list[float]:
    """The fastest of up to `most_runs` runs of each case, a limit and a timed run, in case another process held
    the machine for some. The fastest is within the limit exactly when one of them is, so the first that is ends
    a case. Those over it are run again together, so that however many are, the pauses are `most_runs - 1`."""
    fastest = [timed_run() for _, timed_run in cases]
    for _ in range(most_runs - 1):
        over = [i for i, (limit, _) in enumerate(cases) if fastest[i] > limit]
        if not over:
            break
        time.sleep(PAUSE)
        for i in over:
            fastest[i] = min(fastest[i], cases[i][1]())
    return fastest


def test_every_model_has_timing_cases():
    assert set(VARIANTS) == {spec.name for spec in list_models()}


@pytest.mark.parametrize(
    ("run_times", "runs", "fastest"),
    [
        # the first run within the limit of 1 is the last
        ([0.9, 0.5], 1, 0.9),
        ([1.0], 1, 1.0),
        ([3.0, 2.0, 0.9, 0.5], 3, 0.9),
        ([7.0, 6.0, 5.0, 4.0, 3.0, 0.9], 6, 0.9),
        # six over it: no more are tried, and the fastest is over it
        ([7.0, 6.0, 2.0, 4.0, 3.0, 5.0, 0.9], 6, 2.0),
    ],
)
def test_a_case_is_run_again_only_while_every_run_is_over_the_limit(monkeypatch, run_times, runs, fastest):
    left, pauses = iter(run_times), []
    monkeypatch.setattr(time, "sleep", pauses.append)

    assert fastest_until_within([(1.0, lambda: next(left))]) == [fastest]
    assert len(list(left)) == len(run_times) - runs
    assert pauses == [PAUSE] * (runs - 1)


def test_the_cases_over_their_limits_share_the_pauses(monkeypatch):
    ran, pauses = [], []
    monkeypatch.setattr(time, "sleep", pauses.append)

    def case(name: str, *run_times: float) -> tuple[float, Callable[[], float]]:
        left = iter(run_times)
        return 1.0, lambda: ran.append(name) or next(left)

    cases = [case("within", 0.5), case("held up", 3.0, 0.9), *(case(f"over {i}", *[2.0] * 6) for i in range(50))]

    assert fastest_until_within(cases) == [0.5, 0.9, *[2.0] * 50]
    assert [ran.count(name) for name in ("within", "held up", "over 0", "over 49")] == [1, 2, 6, 6]
    assert pauses == [PAUSE] * 5


@pytest.mark.timed
@pytest.mark.parametrize("name", list(VARIANTS))
def test_work_bounds_the_run_time(name):
    spec = get_model(name)
    example = spec.resolve(spec.example)
    above = []
    variants = [*VARIANTS[name](example), *started_variants(name, example), *random_variants(name, example)]
    works = [spec.work(params, raised_precision=raised) for _, params, raised in variants]
    run_times = fastest_until_within(
        [(C_MAX * work, partial(run_time, name, params, raised)) for work, (_, params, raised) in zip(works, variants, strict=True)]
    )
    for (label, _, _), work, seconds in zip(variants, works, run_times, strict=True):
        if not label.startswith("random"):
            # how loose the bound is, as a run time over the actual one, which is most often a single run's
            print(f"{name}: {label}: {seconds:.3f} s, work x UNIT is {work * UNIT / seconds:.2g} times that")
        if seconds > C_MAX * work:
            above.append((label, seconds / work))
    assert not above


@pytest.mark.parametrize("name", WITH_A_START)
def test_a_start_at_the_pipelines_means_adds_no_work_and_no_rows(name):
    spec = get_model(name)
    example = spec.resolve(spec.example)
    fewer = 0
    for label, off, raised in VARIANTS[name](example):
        on = from_the_pipelines_means(off)
        rows, most = (spec.table_rows(params, raised_precision=raised) for params in (on, off))
        assert rows <= most, label
        assert spec.work(on, raised_precision=raised) <= spec.work(off, raised_precision=raised), label
        fewer += rows < most
    assert fewer


@pytest.mark.timed
@pytest.mark.parametrize("name", list(VARIANTS))
def test_work_of_a_huge_input_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    bounded = name in ("single_site_single_lru", "finite_fleet_repair_channels")
    update = {"max_stock_level": 10**200} if bounded else {"cost_cap": 1e200}
    if name in ("single_site_multi_lru", MODEL_8, "depot_single_site_multi_lru_operating_program", MODEL_10):
        update["items"] = [item.model_copy(update={"max_stock_level": 10**200}) for item in params.items]
    if name == MODEL_11:
        update["items"] = [item.model_copy(update={"max_item_cost": 1e200}) for item in params.items]

    start = time.perf_counter()
    work = spec.work(params.model_copy(update=update))

    assert time.perf_counter() - start < 0.1
    # a stock level of a table in doubles is half a unit
    assert work >= 1e199 and not math.isnan(work)


# Model 11's work computes Model 5's first two steps for each family, and reads no fleet (below)
@pytest.mark.timed
@pytest.mark.parametrize("name", [name for name in VARIANTS if name != MODEL_11])
@pytest.mark.parametrize("fleet", [int(1e155), 10**400])
def test_work_of_a_huge_fleet_is_infinite_or_finite_never_an_error(name, fleet):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    if name == MODEL_8:
        # Model 8's fleet is its product variants' aircraft
        product_variants = [params.product_variants[0].model_copy(update={"number_of_systems": fleet}), *params.product_variants[1:]]
        params = params.model_copy(update={"product_variants": product_variants})
    else:
        params = params.model_copy(update={"number_of_systems": fleet})

    start = time.perf_counter()
    work = spec.work(params)

    assert time.perf_counter() - start < 0.1
    assert not math.isnan(work)
    # Models 2, 6, 8 and 10 do not run their tables further for a fleet, and Models 1 and 4 in doubles read
    # the levels N above their rows, not the N levels between
    one_pipeline = ("single_site_single_lru", "single_site_single_lru_multi_sru")
    if name not in (*one_pipeline, "single_site_multi_lru", "depot_multi_site_single_lru_lateral", MODEL_8, MODEL_10):
        assert work >= 1e154
    if name in one_pipeline:
        assert spec.work(params, raised_precision=True) >= 1e154


@pytest.mark.parametrize("fleet", [int(1e155), 10**400])
def test_work_of_model_11_does_not_read_the_fleet(fleet):
    spec = get_model(MODEL_11)
    params = spec.resolve(spec.example)

    assert spec.work(params.model_copy(update={"number_of_systems": fleet})) == spec.work(params)


SHEETS = {
    "single_site_multi_lru": ("items", "item_name"),
    "depot_multi_site_single_lru": ("sites", "site_name"),
    "depot_multi_site_single_lru_lateral": ("sites", "site_name"),
    "single_site_single_lru_multi_sru": ("srus", "sru_name"),
    "depot_multi_site_single_lru_multi_sru": ("srus", "sru_name"),
    MODEL_8: ("items", "item_name"),
    "depot_single_site_multi_lru_operating_program": ("items", "item_name"),
    MODEL_10: ("items", "item_name"),
}


@pytest.mark.timed
@pytest.mark.parametrize(
    ("name", "sheet"),
    [*((name, sheet) for name, (sheet, _) in SHEETS.items()), ("depot_multi_site_single_lru_multi_sru", "sites")],
)
def test_work_of_10000_rows_is_estimated_at_once(name, sheet):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    rows = getattr(params, sheet)
    label = {"items": "item_name", "sites": "site_name", "srus": "sru_name"}[sheet]
    many = [rows[i % len(rows)].model_copy(update={label: f"x{i}"}) for i in range(10_000)]

    def seconds() -> float:
        start = time.perf_counter()
        spec.work(params.model_copy(update={sheet: many}))
        return time.perf_counter() - start

    [fastest] = fastest_until_within([(0.5, seconds)], most_runs=3)
    assert fastest < 0.5


@pytest.mark.timed
def test_model_9_with_10000_items_and_10000_periods_is_resolved_and_estimated_at_once():
    spec = get_model("depot_single_site_multi_lru_operating_program")
    raw = spec.example
    items = [raw.items[i % 4].model_copy(update={"item_name": f"x{i}", "max_stock_level": None}) for i in range(10_000)]
    program = [raw.operating_program[0].model_copy(update={"from_day": d}) for d in range(10_000)]
    many = raw.model_copy(update={"items": items, "operating_program": program, "evaluation_day": 9_999})

    start = time.perf_counter()
    params = spec.resolve(many)
    spec.precompute(many, params)
    spec.work(params)

    assert time.perf_counter() - start < 5


MODEL_5 = "depot_multi_site_single_lru_multi_sru"


# Models 5 and 11 compute Model 5's first two steps for their bound, as their `table_rows` do
@pytest.mark.timed
@pytest.mark.parametrize("name", [name for name in VARIANTS if name not in (MODEL_5, MODEL_11)])
def test_work_of_the_example_is_estimated_at_once(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)

    start = time.perf_counter()
    spec.work(params)

    assert time.perf_counter() - start < 0.02


def fastest_work_of_three(name: str, params: BaseModel) -> float:
    spec = get_model(name)
    timings = []
    for _ in range(3):
        start = time.perf_counter()
        spec.work(params)
        timings.append(time.perf_counter() - start)
    return min(timings)


@pytest.mark.timed
def test_work_of_model_5s_example_takes_a_fraction_of_the_run():
    spec = get_model(MODEL_5)
    params = spec.resolve(spec.example)

    # it computes Steps 1 and 2, as `table_rows` does
    assert fastest_work_of_three(MODEL_5, params) < fastest_of_three(MODEL_5, params, False) / 2


@pytest.mark.timed
def test_work_of_model_5_with_many_sites_is_estimated_at_once():
    spec = get_model(MODEL_5)
    # Steps 1 and 2 are computed, and Step 3 is bounded for each of many sites
    params = spec.resolve(spec.example).model_copy(
        update={
            "depot_unit_price": 1.0,
            "repair_turnaround_time_sru_in_stock": 4.0,
            "transit_time_site_to_depot": 1.0,
            "transit_time_depot_to_site": 1.0,
            "sites": [Model5Site(site_name=f"b{j}", demand_rate=0.08, unit_price=1e3 * (1 + j % 7)) for j in range(10_000)],
            "srus": [SRU(sru_name="s", demand_rate=1.0, repair_turnaround_time=1.0, unit_price=1e12)],
            "cost_cap": 380.0,
        }
    )

    def seconds() -> float:
        start = time.perf_counter()
        spec.work(params)
        return time.perf_counter() - start

    [fastest] = fastest_until_within([(0.5, seconds)], most_runs=3)
    assert fastest < 0.5


@pytest.mark.timed
def test_table_rows_of_model_5_with_many_srus_is_estimated_at_once():
    spec = get_model(MODEL_5)
    params = spec.resolve(spec.example)
    srus = [params.srus[i % 3].model_copy(update={"sru_name": f"x{i}"}) for i in range(10_000)]

    def seconds() -> float:
        start = time.perf_counter()
        spec.table_rows(params.model_copy(update={"srus": srus}))
        return time.perf_counter() - start

    [fastest] = fastest_until_within([(0.5, seconds)], most_runs=3)
    assert fastest < 0.5


# as before `work` computed Steps 1 and 2: below both thresholds `table_rows` is unchanged
MODEL_5_TABLE_ROWS = {"example": 1931, "12 sites": 402, "cheap LRU": 2853, "raised precision": 235, "unequal site prices": 7326}


def test_table_rows_of_model_5_where_steps_1_2_are_computed():
    spec = get_model(MODEL_5)
    variants = {label: (params, raised) for label, params, raised in model_5(spec.resolve(spec.example))}

    for label, rows in MODEL_5_TABLE_ROWS.items():
        params, raised = variants[label]
        assert spec.table_rows(params, raised_precision=raised) == rows


def test_work_beyond_a_double_is_infinite_where_table_rows_is_not():
    spec = get_model("single_site_single_lru")
    params = spec.resolve(spec.example).model_copy(update={"max_stock_level": 10**400})

    assert spec.table_rows(params) == 10**400 + 1
    assert spec.work(params) == math.inf


def with_stock(params: BaseModel, place: str, stock: int) -> BaseModel:
    """The first item with this existing quantity: at the depot, its first site or of its first SRU, or of the item itself."""
    first, *others = params.items
    if place == "item":
        first = first.model_copy(update={"existing_quantity": stock, "max_stock_level": stock + 1})
    elif place == "depot":
        first = held(first, stock)
    elif place == "site":
        first = held(first, 0, {first.sites[0].site_name: stock})
    else:
        first = held(first, 0, {}, {first.srus[0].sru_name: stock})
    return params.model_copy(update={"items": [first, *others]})


STOCK_PLACES = [
    ("single_site_multi_lru", "item"),
    *((name, place) for name in (MODEL_10, MODEL_11) for place in ("depot", "site")),
    (MODEL_11, "sru"),
]


@pytest.mark.timed
@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("cost_cap", [None, 1e200, 1.7e308])
@pytest.mark.parametrize(("name", "place"), STOCK_PLACES)
def test_work_of_a_huge_existing_quantity_is_infinite_at_once(name, place, cost_cap, raised):
    spec = get_model(name)
    params = with_stock(spec.resolve(spec.example), place, 10**400)
    if cost_cap:
        params = params.model_copy(update={"cost_cap": cost_cap})

    start = time.perf_counter()
    work = spec.work(params, raised_precision=raised)

    # Model 11 stops at the first family, which holds the stock, before it computes any first steps
    assert time.perf_counter() - start < 0.1
    assert work == math.inf
    # what is held is no row: only what is bought above it is
    assert 0 < spec.table_rows(params, raised_precision=raised) < 1e300


TINY = 1e-300
ABSURD = {
    "single_site_single_lru": [{"demand_rate": 1e200, "repair_turnaround_time": 1e200}, {"max_stock_level": 10**400}],
    "single_site_multi_lru": [{"cost_cap": 1.7e308}, {"items": TINY}, {"items": 10**400}],
    "depot_single_site_multi_lru_operating_program": [
        {"cost_cap": 1.7e308},
        {"items": TINY},
        {"items": 10**400},
        {"number_of_systems": 10**400},
    ],
    "depot_multi_site_single_lru": [{"cost_cap": 1.7e308}, {"unit_price": TINY}],
    "depot_multi_site_single_lru_lateral": [{"cost_cap": 1.7e308}, {"unit_price": TINY}],
    "single_site_single_lru_multi_sru": [{"cost_cap": 1.7e308}, {"unit_price": TINY}, {"srus": TINY}],
    MODEL_8: [{"cost_cap": 1.7e308}, {"items": TINY}, {"items": 10**400}],
    MODEL_10: [{"cost_cap": 1.7e308}, {"items": TINY}, {"items": 10**400}],
    MODEL_11: [{"cost_cap": 1.7e308}, {"items": TINY}],
    "depot_multi_site_single_lru_multi_sru": [
        {"cost_cap": 1.7e308},
        {"depot_unit_price": TINY},
        {"srus": TINY},
        {"repair_turnaround_time_sru_in_stock": 1e300},
        {"srus": 1e200},
    ],
    "finite_fleet_repair_channels": [
        {"max_stock_level": 10**400},
        {"max_site_channels": 10**400, "max_depot_channels": 10**400},
        {"number_of_systems": 10**400},
    ],
}


def absurd(params: BaseModel, update: dict) -> BaseModel:
    """`update` applied, where a value of `items` or `srus` is a price (or, for
    an item, a stock level beyond a double), or for SRUs a rate and a time."""
    rows = {}
    for sheet in ("items", "srus"):
        if sheet in update:
            value = update.pop(sheet)
            if value == 10**400:
                change = {"max_stock_level": value}
            elif value == 1e200:
                change = {"demand_rate": value, "repair_turnaround_time": value}
            else:
                change = {"unit_price": value}
            rows[sheet] = [row.model_copy(update=change) for row in getattr(params, sheet)]
    return params.model_copy(update=update | rows)


@pytest.mark.parametrize(("name", "update"), [(name, update) for name, updates in ABSURD.items() for update in updates])
def test_work_is_never_nan_and_raises_only_where_table_rows_does(name, update):
    spec = get_model(name)
    params = absurd(spec.resolve(spec.example), dict(update))
    try:
        spec.table_rows(params)
    except (ValueError, OverflowError):
        return

    work = spec.work(params)

    assert work >= 0 and not math.isnan(work)


def test_work_of_a_depot_with_no_time_does_not_raise():
    spec = get_model("depot_multi_site_single_lru_multi_sru")
    params = spec.resolve(spec.example).model_copy(update={"repair_turnaround_time_sru_in_stock": 0.0, "transit_time_site_to_depot": 0.0})

    assert 0 < spec.work(params) < math.inf


@pytest.mark.parametrize("name", list(VARIANTS))
def test_raised_precision_adds_work(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)

    assert spec.work(params, raised_precision=True) > spec.work(params)


FLEET_ROWS = [
    # few sites and few systems, where a row is all fixed cost; many sites; and many systems, where it is convolutions
    *[(sites, fleet, 200, False) for sites, fleet in [(2, 5), (3, 36), (30, 36), (150, 36), (30, 300)]],
    (2, 5, 60, True),
    (3, 36, 30, True),
    (30, 36, 6, True),
]


@pytest.mark.timed
@pytest.mark.parametrize(("sites", "fleet", "rows", "raised"), FLEET_ROWS)
def test_fleet_work_bounds_rows_that_share_nothing(sites, fleet, rows, raised):
    number, top = Decimal if raised else float, 12
    distributions = {f"s{j}": (number(0.5 + 7 * j / sites), number(0.1 * (1 + j % 3))) for j in range(sites)}
    levels = np.random.default_rng(sites).integers(0, top + 1, (rows, sites))

    def seconds() -> float:
        start = time.perf_counter()
        if raised:
            decimal_fleet_systems_down_at(tables, levels, fleet, distributions)
        else:
            fleet_systems_at([*distributions.values()], levels, fleet)
        return time.perf_counter() - start

    work = rows * fleet_systems_down_work(sites, fleet, in_decimal=raised)
    with localcontext(decimal_context() if raised else None):
        tables = {name: negative_binomial_columns(*values, top) for name, values in distributions.items()} if raised else {}
        [took] = fastest_until_within([(C_MAX * work, seconds)])
    print(f"{sites} sites, {fleet} systems, {'raised precision' if raised else 'doubles'}: {took / work:.2g} s a unit")
    assert took <= C_MAX * work
