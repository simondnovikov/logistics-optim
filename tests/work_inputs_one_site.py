"""The timing cases and random inputs of Models 1, 2, 4, 7 and 8 (tests/test_work.py)."""

import random

from pydantic import BaseModel

from logistics_optim.models.single_site_multi_lru.schema import LRUItem
from logistics_optim.models.single_site_multi_lru_aircraft_availability.schema import (
    Application,
    Item,
    ProductVariant,
)
from logistics_optim.models.single_site_single_lru_multi_sru.schema import SRU

Variant = tuple[str, BaseModel, bool]


def spread(rng: random.Random, low: float, high: float) -> float:
    """A number between 10 ** `low` and 10 ** `high`, spread over the orders of magnitude."""
    return 10 ** rng.uniform(low, high)


def some_stock(rng: random.Random, most: int = 30) -> int:
    return rng.choice([0, 0, rng.randint(0, most)])


def random_srus(rng: random.Random) -> list[SRU]:
    return [
        SRU(sru_name=f"s{j}", demand_rate=spread(rng, -2, 0.5), repair_turnaround_time=spread(rng, -1, 2.5), unit_price=spread(rng, -1, 4))
        for j in range(rng.randint(1, 6))
    ]


# SRUs whose backorder probabilities run out (cheap) or are left (dear) long
# before the cap: while Model 1's tables were the recursions in doubles, Step 1
# went on buying the cheap one at quotients of rounding residue, one solution
# per spare; from the definitions its quotients stay positive and tiny
RESIDUE_SRUS = [
    SRU(sru_name="cheap", demand_rate=0.1, repair_turnaround_time=1.0, unit_price=0.025),
    SRU(sru_name="dear", demand_rate=1.0, repair_turnaround_time=10.0, unit_price=1.0),
]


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


def random_model_1(p: BaseModel, rng: random.Random) -> BaseModel:
    return p.model_copy(
        update={"demand_rate": spread(rng, -2, 2), "repair_turnaround_time": spread(rng, -1, 2), "max_stock_level": rng.randint(1, 10_000)}
    )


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


def random_model_2(p: BaseModel, rng: random.Random) -> BaseModel:
    items = [
        LRUItem(
            item_name=f"i{j}",
            demand_rate=spread(rng, -2, 1),
            repair_turnaround_time=spread(rng, -1, 2.5),
            unit_price=spread(rng, 0, 4),
            max_stock_level=(level := rng.randint(1, 2000)),
            existing_quantity=some_stock(rng, min(level, 30)),
        )
        for j in range(rng.randint(2, 40))
    ]
    return p.model_copy(update={"items": items, "cost_cap": spread(rng, 1, 6)})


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


def random_model_4(p: BaseModel, rng: random.Random) -> BaseModel:
    return p.model_copy(
        update={
            "srus": random_srus(rng),
            "unit_price": spread(rng, 0, 4),
            "repair_turnaround_time_sru_in_stock": spread(rng, -1, 1.5),
            "cost_cap": spread(rng, 1, 5),
            "approximation": rng.choice(["metric", "vari-metric"]),
        }
    )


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


def random_model_8(p: BaseModel, rng: random.Random) -> BaseModel:
    product_variants = [
        ProductVariant(product_variant_name=f"s{k}", number_of_systems=rng.randint(1, 40), operating_hours_per_system=spread(rng, -1, 1))
        for k in range(rng.randint(1, 4))
    ]
    items = [
        Item(
            item_name=f"i{j}",
            demand_rate=spread(rng, -2, 1),
            repair_turnaround_time=spread(rng, -1, 2),
            unit_price=spread(rng, 0, 4),
            max_stock_level=(level := rng.randint(1, 2000)),
            existing_quantity=some_stock(rng, min(level, 30)),
        )
        for j in range(rng.randint(1, 30))
    ]
    applications = [
        Application(item_name=item.item_name, product_variant_name=kind.product_variant_name, quantity_per_system=rng.randint(1, 4), application_share=rng.choice([1.0, spread(rng, -1, 0)]))
        for item in items
        for kind in product_variants
        if kind is product_variants[0] or rng.random() < 0.5
    ]
    return p.model_copy(update={"items": items, "product_variants": product_variants, "applications": applications, "cost_cap": spread(rng, 1, 6)})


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


def random_model_7(p: BaseModel, rng: random.Random) -> BaseModel:
    return p.model_copy(
        update={
            "number_of_systems": rng.randint(1, 300),
            "demand_rate_per_system": spread(rng, -3, 0),
            "share_to_site_repair": rng.choice([1.0, rng.uniform(0.01, 1)]),
            "share_site_repair_to_depot": rng.choice([0.0, 1.0, rng.uniform(0, 1)]),
            "site_mean_repair_time": spread(rng, -1, 1.5),
            "depot_mean_repair_time": spread(rng, -1, 2),
            "unit_price": spread(rng, 0, 4),
            "site_channel_cost": spread(rng, 0, 4),
            "depot_channel_cost": spread(rng, 0, 4),
            "max_stock_level": rng.randint(0, 100),
            "max_site_channels": rng.randint(1, 40),
            "max_depot_channels": rng.randint(1, 40),
        }
    )
