"""Model 3: the checks made before the efficient curve is computed, and those of the curve."""

from __future__ import annotations

import pandas as pd

from ...availability import availability_findings, pooled_units_checks
from ...checks import Check, out_of_range
from ...pipeline_start import start_checks
from ...precision import pipeline_precision_checks, rounding_checks
from .pipelines import DEPOT_STOCK, check_computable, pipeline_means, pipeline_start
from .schema import DepotMultiSiteSingleLRUInput


def precompute(raw: object, params: DepotMultiSiteSingleLRUInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: the sites'
    input paths, the start at the pipelines' means (`start_checks`), the
    arithmetic and the sites' pipeline distribution. `ValueError` if it
    cannot be computed at all (`check_computable`)."""
    check_computable(params, raised_precision=raised_precision)
    paths = [check for site in getattr(raw, "sites", []) for check in site.path_checks()]
    pooled = pooled_units_checks(params.item_name, raw.items[0].quantity_per_system, params.number_of_systems) if hasattr(raw, "items") else []
    start = pipeline_start(params)
    return [
        *paths,
        *pooled,
        *start_checks(start, params.item_name),
        *precision_checks(pipeline_means(params), raised_precision=raised_precision, started=bool(start.on)),
        approximation_check(params),
    ]


def precision_checks(means: dict[str, float], *, raised_precision: bool, started: bool = False) -> list[Check]:
    """`pipeline_precision_checks` of the largest mean of each pipeline
    (`pipeline_means`)."""
    return pipeline_precision_checks(
        means,
        raised_precision=raised_precision,
        computed="Every pipeline's recursion and the totals of expected backorders",
        started=started,
    )


def approximation_check(params: DepotMultiSiteSingleLRUInput) -> Check:
    if params.approximation == "metric":
        decision = "Every site's pipeline is taken as Poisson (METRIC)."
    else:
        decision = (
            "A site's pipeline is taken as negative binomial with its mean and variance when the depot holds "
            "stock, and as Poisson when it holds none (VARI-METRIC)."
        )
    return Check("precompute", "all sites", f"The approximation is {params.approximation}.", decision, "info")


def postcheck(
    params: DepotMultiSiteSingleLRUInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    below zero, a total that goes up, or a depot backorder variance
    below its mean where the depot holds stock, and an `availability` that
    is not what it has to be (`availability_findings`), with what would
    remove them."""
    findings = postcheck_findings(params, table)
    if params.number_of_systems:
        findings += availability_findings(table, params.number_of_systems)
    return rounding_checks(
        findings,
        table,
        in_decimal=raised_precision,
        empty=empty_findings(params, table),
        existing_quantity=bool(pipeline_start(params).on),
    )


# a variance below its mean by at most this share of it is equal to it up to rounding
VARIANCE_TOLERANCE = 1e-12


def variance_below_mean(variance: pd.Series, mean: pd.Series) -> pd.Series:
    """Where a backorder variance, not itself below zero, is below its mean
    by more than rounding, which the source's analysis rules out."""
    return (variance >= 0) & (variance < mean - VARIANCE_TOLERANCE * mean.abs())


def postcheck_findings(
    params: DepotMultiSiteSingleLRUInput, table: pd.DataFrame, *, backorders: str = "expected_backorders"
) -> list[str]:
    """`postcheck`'s findings, one sentence each, with the sites' expected
    backorders read from the column `backorders`."""
    findings = out_of_range(
        table,
        {
            backorders: (0.0, None),
            "depot_expected_backorders": (0.0, None),
            "depot_backorder_variance": (0.0, None),
        },
    )
    rises = table[backorders].astype(float).diff() > 0
    if rises.any():
        findings.append(
            f"{backorders} goes up at {int(rises.sum())} of {len(table) - 1} total stock levels, "
            f"the first at {rises.idxmax()}."
        )
    if params.approximation == "vari-metric":
        under = (table[DEPOT_STOCK] > 0) & variance_below_mean(
            table["depot_backorder_variance"], table["depot_expected_backorders"]
        )
        if under.any():
            findings.append(
                f"depot_backorder_variance is below depot_expected_backorders in {int(under.sum())} of "
                f"{len(table)} rows where the depot holds stock, the first at total stock {under.idxmax()}, "
                "although the source's analysis has it above there; at that depot stock the sites' pipelines "
                "were taken as Poisson, the limit of the negative binomial as its variance approaches its mean."
            )
    return findings


def empty_findings(params: DepotMultiSiteSingleLRUInput, table: pd.DataFrame) -> list[str]:
    """The rows where the sites' pipelines were taken as empty, a sentence,
    if there are any: with no transit time from the depot, and the
    depot's expected backorders not above zero as a double."""
    if params.transit_time_depot_to_site > 0:
        return []
    empty = (table[DEPOT_STOCK] > 0) & (table["depot_expected_backorders"] <= 0)
    if not empty.any():
        return []
    finding = (
        f"depot_expected_backorders is not above zero in {int(empty.sum())} of {len(table)} rows, the "
        f"first at total stock {empty.idxmax()}; with no transit time from the depot the sites' "
        "pipelines were taken as empty there, although they hold a small positive number of units."
    )
    return [finding]
