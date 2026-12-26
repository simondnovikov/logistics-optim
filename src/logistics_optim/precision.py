"""The arithmetic a model computes in: doubles, or decimals of
`DECIMAL_DIGITS` digits when raised precision is asked for, and the checks
that record which.

In doubles a model sums every row from the source's definitions
(`logistics_optim.tails`), which keep their relative precision at any
pipeline mean. In decimals it runs the source's recursions, whose
subtractions `DECIMAL_DIGITS` digits resolve. The functions here take the
model's pipelines as `means`, the largest mean of each by name.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal

import pandas as pd

from .availability import in_range_check
from .checks import Check

# Decimal digits a recursion is run in at raised precision.
DECIMAL_DIGITS = 50

# The recursions of the decimal path subtract a backorder probability, at
# most 1, from expected backorders of about the pipeline's mean, which
# `DECIMAL_DIGITS` digits resolve up to 10^(DECIMAL_DIGITS - 1). The double
# path sums its rows from the definitions and subtracts nothing that large.
DECIMALS_RESOLVE_UP_TO = 10.0 ** (DECIMAL_DIGITS - 1)


def decimal_context() -> Context:
    """The context of every decimal computation."""
    # every setting given: what is left out is copied from decimal.DefaultContext,
    # which the host application may have changed
    return Context(
        prec=DECIMAL_DIGITS, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, capitals=1, clamp=0, flags=[], traps=[]
    )


def rounded_sum(values: Sequence) -> float | Decimal:
    """The sum of doubles, all of one sign, rounded once (infinite beyond
    their range), so that it never rises where a value falls; of
    `Decimal`s, in the active decimal context."""
    if isinstance(values[0], Decimal):
        return sum(values)
    try:
        return math.fsum(values)
    except OverflowError:
        return sum(values)


def check_pipelines_computable(means: Mapping[str, float], *, raised_precision: bool = False) -> None:
    """`ValueError`, naming the first pipeline whose mean is not a finite
    double or, with `raised_precision`, is above `DECIMALS_RESOLVE_UP_TO`."""
    for name, mean in means.items():
        if not math.isfinite(mean):
            raise ValueError(f"{name}: the mean number of units in its pipeline, {mean!r}, is not a finite number")
        if raised_precision and mean > DECIMALS_RESOLVE_UP_TO:
            raise ValueError(
                # every digit a double has, so that a mean just above the limit does not print as it
                f"{name}: the mean number of units in its pipeline, {mean!r}, is above "
                f"{DECIMALS_RESOLVE_UP_TO:g}, where {DECIMAL_DIGITS}-digit arithmetic cannot subtract a backorder "
                "probability of 1 from expected backorders of that size; compute it without raised precision"
            )


def pipeline_precision_checks(
    means: Mapping[str, float],
    *,
    raised_precision: bool,
    computed: str,
    existing_quantity: bool = False,
    started: bool = False,
) -> list[Check]:
    """The precompute's record of the arithmetic, one `info` check.
    `computed` names what is computed in decimals at raised precision;
    `existing_quantity` says that the table starts from some, so that the
    pipelines may never be as long as `means` has them, with no stock;
    `started` the same of a table that starts at some pipelines' means."""
    if raised_precision:
        return [
            Check(
                "precompute",
                "all",
                "Raised precision was requested.",
                f"{computed} are computed in {DECIMAL_DIGITS}-digit decimal arithmetic, and the results rounded to "
                "doubles.",
                "info",
            )
        ]
    largest = max(means, key=means.get)
    without = (
        ", were there no stock anywhere," if started else ", were none already owned," if existing_quantity else ""
    )
    return [
        Check(
            "precompute",
            "all",
            f"The largest mean number of units in a pipeline{without} is "
            f"{means[largest]:g}, {largest}'s. Every stock level's "
            "backorder probability and expected backorders are computed from their definitions, which double "
            "precision resolves at any mean.",
            "The computation is run in double precision.",
            "info",
        )
    ]


def rounding_checks(
    findings: list[str],
    table: pd.DataFrame,
    *,
    in_decimal: bool,
    empty: list[str] | None = None,
    existing_quantity: bool = False,
) -> list[Check]:
    """The postcheck's `findings` on an efficient-curve `table` as `warning`s
    of rounding residue, suggesting raised precision when the table was
    computed in doubles; `in_range_check` when there are none. `empty` says
    which pipelines were taken as empty although they hold something: in
    doubles a mean below the smallest double, recorded as `info`, and in
    decimals one whose recursion lost it, a finding like the others.
    `existing_quantity` says that the table starts from some, already owned or bought
    for the start, which a lower cost_cap leaves where it is."""
    empty = empty or []
    if in_decimal:
        findings, empty = findings + empty, []
    notes = [
        Check(
            "postcheck",
            "all",
            finding,
            "That number of units, or the time it stands for at the arrival rate, is below the smallest positive "
            "double, so the pipeline and its backorders are taken as 0.",
            "info",
        )
        for finding in empty
    ]
    if not findings:
        return [in_range_check(table, "all"), *notes]
    if in_decimal:
        decision = (
            f"These rows lie below what the recursions resolve even in {DECIMAL_DIGITS}-digit arithmetic. Computed "
            "without raised precision, every stock level's values are summed from their definitions, which resolve "
            f"them; or read their values as zero{'' if existing_quantity else ', or lower cost_cap'}."
        )
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic at stock levels where the true value is close "
            f"to its bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
        )
    return [Check("postcheck", "all", finding, decision, "warning", not in_decimal) for finding in findings] + notes
