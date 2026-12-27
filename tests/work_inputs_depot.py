"""The timing cases and random inputs of Models 3, 5, 6, 9, 10 and 11 (tests/test_work.py)."""

import random

from pydantic import BaseModel
from work_inputs_one_site import RESIDUE_SRUS, Variant, random_srus, some_stock, spread

from logistics_optim.models.depot_multi_site_multi_lru.schema import (
    LRUItem as Model10Item,
)
from logistics_optim.models.depot_multi_site_multi_lru.schema import SiteStock
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru.schema import (
    LRUItem as Model11Item,
)
from logistics_optim.models.depot_multi_site_multi_lru_multi_sru.schema import SRUStock
from logistics_optim.models.depot_multi_site_single_lru.schema import Site
from logistics_optim.models.depot_multi_site_single_lru_multi_sru.schema import (
    Site as Model5Site,
)
from logistics_optim.models.depot_single_site_multi_lru_operating_program.schema import (
    OperatingPeriod,
)
from logistics_optim.models.single_site_single_lru_multi_sru.schema import SRU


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


def random_model_3(p: BaseModel, rng: random.Random) -> BaseModel:
    sites = [Site(site_name=f"b{j}", demand_rate=spread(rng, -2, 0.7)) for j in range(rng.randint(1, 12))]
    return p.model_copy(
        update={
            "sites": sites,
            "unit_price": spread(rng, 0, 3),
            "cost_cap": spread(rng, 1, 4),
            "repair_turnaround_time": spread(rng, -1, 1.5),
            "transit_time_site_to_depot": rng.choice([0.0, spread(rng, -1, 1)]),
            "transit_time_depot_to_site": rng.choice([0.0, spread(rng, -1, 1)]),
            "approximation": rng.choice(["metric", "vari-metric"]),
        }
    )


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


def random_model_5(p: BaseModel, rng: random.Random) -> BaseModel:
    srus = random_srus(rng)
    sites = [
        Model5Site(site_name=f"b{j}", demand_rate=spread(rng, -2, 0.7), unit_price=spread(rng, 0, 4))
        for j in range(rng.randint(1, 6))
    ]
    return p.model_copy(
        update={
            "srus": srus,
            "sites": sites,
            "depot_unit_price": spread(rng, 0, 4),
            "repair_turnaround_time_sru_in_stock": rng.choice([0.0, spread(rng, -1, 1.5)]),
            "transit_time_site_to_depot": rng.choice([0.0, spread(rng, -1, 1)]),
            "transit_time_depot_to_site": rng.choice([0.0, spread(rng, -1, 1)]),
            "cost_cap": spread(rng, 1, 5),
        }
    )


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


def random_model_9(p: BaseModel, rng: random.Random) -> BaseModel:
    items = [
        p.items[0].model_copy(
            update={
                "item_name": f"i{j}",
                "unit_price": spread(rng, 0, 4),
                "removals_per_operating_hour": spread(rng, -4, -1),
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
    program = [OperatingPeriod(from_day=day, operating_hours_per_day=spread(rng, 0, 3)) for day in [0, *days]]
    return p.model_copy(
        update={
            "items": items,
            "operating_program": program,
            "evaluation_day": rng.randint(0, 50),
            "number_of_systems": rng.randint(1, 100),
            "cost_cap": spread(rng, 1, 6),
            "approximation": rng.choice(["metric", "vari-metric"]),
        }
    )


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


def random_model_6(p: BaseModel, rng: random.Random) -> BaseModel:
    sites = [Site(site_name=f"b{j}", demand_rate=spread(rng, -2, 0.7)) for j in range(rng.randint(2, 12))]
    return p.model_copy(
        update={
            "sites": sites,
            "unit_price": spread(rng, 0, 3),
            "cost_cap": spread(rng, 1, 4),
            "repair_turnaround_time": spread(rng, -1, 1.5),
            "transit_time_site_to_depot": rng.choice([0.0, spread(rng, -1, 1)]),
            "transit_time_depot_to_site": spread(rng, -1, 1.5),
            "lateral_transit_time": rng.choice([0.0, spread(rng, -1, 1)]),
        }
    )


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


def random_model_10(p: BaseModel, rng: random.Random) -> BaseModel:
    sites = [f"b{j}" for j in range(rng.randint(1, 6))]
    items = [
        held(
            Model10Item(
                item_name=f"i{i}",
                unit_price=spread(rng, 0, 3),
                repair_turnaround_time=spread(rng, -1, 1.5),
                sites=[Site(site_name=site, demand_rate=spread(rng, -2, 0.7)) for site in sites],
                max_stock_level=rng.randint(0, 40),
            ),
            some_stock(rng),
            {site: some_stock(rng) for site in sites},
        )
        for i in range(rng.randint(2, 8))
    ]
    return p.model_copy(
        update={
            "items": items,
            "cost_cap": spread(rng, 1, 4),
            "transit_time_site_to_depot": rng.choice([0.0, spread(rng, -1, 1)]),
            "transit_time_depot_to_site": rng.choice([0.0, spread(rng, -1, 1)]),
            "approximation": rng.choice(["metric", "vari-metric"]),
        }
    )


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


def random_model_11(p: BaseModel, rng: random.Random) -> BaseModel:
    sites = [f"b{j}" for j in range(rng.randint(1, 5))]
    items = [
        Model11Item(
            item_name=f"i{i}",
            unit_price=spread(rng, 0, 3),
            repair_turnaround_time_sru_in_stock=rng.choice([0.0, spread(rng, -1, 1.5)]),
            sites=[Site(site_name=site, demand_rate=spread(rng, -2, 0.7)) for site in sites],
            srus=[
                SRU(sru_name=f"i{i}s{k}", demand_rate=spread(rng, -2, 0.5), repair_turnaround_time=spread(rng, -1, 2), unit_price=spread(rng, -1, 3))
                for k in range(rng.randint(1, 4))
            ],
            max_item_cost=spread(rng, 1, 4.5),
        )
        for i in range(rng.randint(2, 6))
    ]
    items = [
        held(item, some_stock(rng), {site: some_stock(rng) for site in sites}, {sru.sru_name: some_stock(rng) for sru in item.srus})
        for item in items
    ]
    return p.model_copy(
        update={
            "items": items,
            "cost_cap": spread(rng, 1, 4.5),
            "transit_time_site_to_depot": rng.choice([0.0, spread(rng, -1, 1)]),
            "transit_time_depot_to_site": rng.choice([0.0, spread(rng, -1, 1)]),
        }
    )
