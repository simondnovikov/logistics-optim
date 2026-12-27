"""Model 5: the checks made before the efficient curve is computed, and those of the curve."""

from __future__ import annotations

import math
from collections.abc import Mapping

import pandas as pd

from ...availability import availability_findings, pooled_units_checks
from ...checks import Check, out_of_range
from ...input_paths import PATHS_AGREE_WITHIN
from ...pipeline_start import start_checks
from ...precision import pipeline_precision_checks, rounding_checks
from ..depot_multi_site_single_lru.schema import DEPOT
from .pipelines import (
    DEPOT_STOCK,
    _one_lru_price,
    check_computable,
    lru_demand_rate,
    pipeline_means,
    pipeline_start,
)
from .schema import DepotMultiSiteSingleLRUMultiSRUInput


def precompute(
    raw: object, params: DepotMultiSiteSingleLRUMultiSRUInput, *, raised_precision: bool = False
) -> list[Check]:
    """How this input's table will be computed, as a record: the sites' and
    the SRUs' input paths, whether the SRUs' rates add up to the LRU's,
    the prices and the cost cap taken by default, the start at the
    pipelines' means (`start_checks`), the arithmetic and the pipeline
    distributions. `ValueError` if it cannot be computed at all
    (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    start = pipeline_start(params)
    return [
        *_path_checks(raw, params),
        *(pooled_units_checks(params.item_name, raw.items[0].quantity_per_system, params.number_of_systems) if hasattr(raw, "items") else []),
        *_default_checks(raw, params),
        *start_checks(start, params.item_name),
        *_precision_checks(params, raised_precision=raised_precision, started=bool(start.on)),
        approximation_check(),
    ]


def _path_checks(raw: object, params: DepotMultiSiteSingleLRUMultiSRUInput) -> list[Check]:
    lam_00 = lru_demand_rate(params)
    checks = [check for site in getattr(raw, "sites", []) for check in site.path_checks()]
    checks += [check for sru in getattr(raw, "srus", []) for check in sru.path_checks(lam_00)]
    return checks + sru_rate_checks(params)


def sru_rate_checks(params: DepotMultiSiteSingleLRUMultiSRUInput) -> list[Check]:
    """A `warning`, under the LRU's name, when the SRUs' demand rates add
    up to more than `PATHS_AGREE_WITHIN` away from the sites'."""
    lam_00 = lru_demand_rate(params)
    total = math.fsum(sru.demand_rate for sru in params.srus)
    if abs(total - lam_00) <= PATHS_AGREE_WITHIN * lam_00:
        return []
    return [
        Check(
            "precompute",
            params.item_name,
            f"The SRUs' demand rates add up to {total:g} per day, more than {PATHS_AGREE_WITHIN:.0%} away from "
            f"the sites' added up, {lam_00:g}; the model has every removed LRU need exactly one of its SRUs replaced.",
            "The sites' sum is used as the LRU's demand rate at the workshop, and each SRU's own rate for its "
            "pipeline; check the sites' and the SRUs' rates or shares.",
            "warning",
        )
    ]


def _default_checks(raw: object, params: DepotMultiSiteSingleLRUMultiSRUInput) -> list[Check]:
    items = getattr(raw, "items", None)
    if not items:
        return []
    unit_price = items[0].unit_price
    checks = []
    if raw.depot_unit_price is None:
        checks.append(
            Check(
                "precompute",
                DEPOT,
                "No depot_unit_price was given.",
                f"The item's unit_price, {unit_price:,.15g}, is used.",
                "info",
            )
        )
    checks += [
        Check(
            "precompute",
            site.site_name,
            "No unit_price was given for this site.",
            f"The item's unit_price, {unit_price:,.15g}, is used.",
            "info",
        )
        for site in raw.sites
        if site.unit_price is None
    ]
    if raw.cost_cap is None:
        checks.append(
            Check(
                "precompute",
                "all",
                "No cost_cap was given.",
                f"cost_cap is {params.cost_cap:,.15g}: Model 1's default horizon of spare LRUs for the whole fleet's "
                "pipeline with no stock anywhere, each at the dearest price of a spare LRU.",
                "info",
            )
        )
    return checks


def _precision_checks(
    params: DepotMultiSiteSingleLRUMultiSRUInput, *, raised_precision: bool, started: bool
) -> list[Check]:
    return pipeline_precision_checks(
        pipeline_means(params),
        raised_precision=raised_precision,
        computed="The SRUs', the depot's and the sites' recursions and the totals of expected backorders",
        started=started,
    )


def approximation_check() -> Check:
    """The `info` check naming the approximation, METRIC, the only one."""
    return Check(
        "precompute",
        "all",
        "The approximation is metric, the only one the source gives for this model.",
        "The number of LRUs in repair at the depot and every site's pipeline are taken as Poisson (METRIC).",
        "info",
    )


def postcheck(
    params: DepotMultiSiteSingleLRUMultiSRUInput,
    table: pd.DataFrame,
    *,
    raised_precision: bool = False,
    least_stocks: Mapping[str, int] | None = None,
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    below zero, expected backorders that go up with the site stock on one
    of Step 3's curves (one SRU solution and depot stock) or, with one LRU
    price everywhere, with the total LRU stock on one SRU solution's curve,
    the rows where a pipeline was taken as empty, and an `availability`
    that is not what it has to be (`availability_findings`), with what
    would remove them: a lower cost_cap only without `least_stocks` or a
    start at the pipelines' means, where the table starts whatever the cap."""
    findings = out_of_range(
        table,
        {
            "expected_backorders": (0.0, None),
            "depot_expected_backorders": (0.0, None),
            "sru_expected_backorders": (0.0, None),
        },
    )
    site_stock = table[[f"stock_level_{site.site_name}" for site in params.sites]].sum(axis=1)
    by_curve = table.assign(site_stock=site_stock).sort_values(["sru_step", DEPOT_STOCK, "site_stock"], kind="stable")
    rises = by_curve.groupby(["sru_step", DEPOT_STOCK])["expected_backorders"].diff() > 0
    if rises.any():
        first = by_curve.loc[rises[rises].index[0]]
        findings.append(
            f"expected_backorders goes up with the site stock on one of Step 3's curves in {int(rises.sum())} of "
            f"{len(table)} rows, the first at SRU solution {int(first['sru_step'])}, depot stock "
            f"{int(first[DEPOT_STOCK])} and site stock {int(first['site_stock'])}."
        )
    if _one_lru_price(params):
        # with one price, each row is the least backorders at its SRU solution and total LRU stock
        lru_stock = site_stock + table[DEPOT_STOCK]
        by_stock = table.assign(lru_stock=lru_stock).sort_values(["sru_step", "lru_stock"], kind="stable")
        rises = by_stock.groupby("sru_step")["expected_backorders"].diff() > 0
        if rises.any():
            first = by_stock.loc[rises[rises].index[0]]
            findings.append(
                f"expected_backorders goes up with the LRU stock in {int(rises.sum())} of {len(table)} rows, the "
                f"first at SRU solution {int(first['sru_step'])} and LRU stock {int(first['lru_stock'])}."
            )
    empty_rows = []
    empty = table["depot_distribution"] == "empty"
    if empty.any():
        empty_rows.append(
            f"The LRU's pipeline at the depot has no positive mean in {int(empty.sum())} of {len(table)} rows, the "
            f"first at solution {empty.idxmax()}; with no transit time to the depot and no repair time it was "
            "taken as empty there, although it holds a small positive number of units."
        )
    empty = table["site_distribution"] == "empty"
    if empty.any():
        empty_rows.append(
            f"The sites' pipelines have no positive mean in {int(empty.sum())} of {len(table)} rows, the first at "
            f"solution {empty.idxmax()}; with no transit time from the depot they were taken as empty there, "
            "although they hold a small positive number of units."
        )
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    start = pipeline_start(params, least_stocks)
    held = bool(start.on) or any(start.stocks[params.item_name].values())
    return rounding_checks(findings, table, in_decimal=raised_precision, empty=empty_rows, existing_quantity=held)
