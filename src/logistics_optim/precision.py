"""The arithmetic a model computes in: doubles, or decimals of
`DECIMAL_DIGITS` digits where doubles would fail or when asked, and the
checks that record which and why.

A model's recursions start from the probability that a pipeline is empty,
at least exp(-mean) of the units in it. The functions here take the model's
pipelines as `means`, the largest mean of each by name.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import MAX_EMAX, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal

import pandas as pd

from .availability import in_range_check
from .checks import Check

# Decimal digits a recursion is run in at raised precision.
DECIMAL_DIGITS = 50

# the pipeline mean above which a recursion runs at raised precision, with a
# margin below the ~708 where doubles stop representing exp(-mean)
RAISED_PRECISION_ABOVE = 500.0


def decimal_context() -> Context:
    """The context of every decimal computation."""
    # every setting given: what is left out is copied from decimal.DefaultContext,
    # which the host application may have changed
    return Context(
        prec=DECIMAL_DIGITS, rounding=ROUND_HALF_EVEN, Emin=MIN_EMIN, Emax=MAX_EMAX, capitals=1, clamp=0, flags=[], traps=[]
    )


def starts_in_decimals(mean: float) -> bool:
    """Whether exp(-mean) is representable in `DECIMAL_DIGITS`-digit arithmetic."""
    context = decimal_context()
    return Decimal(-mean).exp(context).is_normal(context)


def check_pipelines_computable(means: Mapping[str, float]) -> None:
    """`ValueError`, naming the first pipeline whose probability of zero is
    not representable even in `DECIMAL_DIGITS`-digit arithmetic."""
    # exp(-mean) falls with the mean: with the largest representable, so is every other
    if starts_in_decimals(max(means.values())):
        return
    for name, mean in means.items():
        if not starts_in_decimals(mean):
            raise ValueError(
                f"{name}: the mean number of units in its pipeline, {mean:g}, is beyond the range of the "
                f"recursions, which start from exp(-mean), even in {DECIMAL_DIGITS}-digit arithmetic"
            )


def pipelines_need_decimals(means: Mapping[str, float]) -> bool:
    """Whether some pipeline's recursion needs raised precision."""
    return max(means.values()) > RAISED_PRECISION_ABOVE


def pipeline_precision_checks(
    means: Mapping[str, float], *, raised_precision: bool, computed: str, conditions: Mapping[str, str]
) -> list[Check]:
    """The precompute's record of the arithmetic: a `warning` for each
    pipeline whose mean is above `RAISED_PRECISION_ABOVE`, or one `info`
    check. `computed` names what is computed in decimals, and `conditions`
    says of a pipeline when its mean is that large (" with no stock at the
    depot")."""
    in_decimal = (
        f"{computed} are computed in {DECIMAL_DIGITS}-digit decimal arithmetic, and the results rounded to doubles."
    )
    checks = [
        Check(
            "precompute",
            name,
            f"The mean number of units in its pipeline{conditions.get(name, '')} is {mean:g}, above "
            f"{RAISED_PRECISION_ABOVE:g}. The recursion starts from exp(-{mean:g}) or a larger value: double "
            "precision cannot represent that beyond about 708, and below that its rounding residue grows with "
            "the mean.",
            in_decimal,
            "warning",
        )
        for name, mean in means.items()
        if mean > RAISED_PRECISION_ABOVE
    ]
    if checks:
        return checks
    if raised_precision:
        return [Check("precompute", "all", "Raised precision was requested.", in_decimal, "info")]
    largest = max(means, key=means.get)
    return [
        Check(
            "precompute",
            "all",
            f"The mean number of units in every pipeline is at most {RAISED_PRECISION_ABOVE:g} "
            f"(the largest, {largest}'s, is {means[largest]:g}).",
            "The computation is run in double precision.",
            "info",
        )
    ]


def rounding_checks(findings: list[str], table: pd.DataFrame, *, in_decimal: bool) -> list[Check]:
    """The postcheck's `findings` on an efficient-curve `table` as `warning`s
    of rounding residue, suggesting raised precision when the table was
    computed in doubles; `in_range_check` when there are none."""
    if not findings:
        return [in_range_check(table, "all")]
    if in_decimal:
        decision = (
            f"These rows lie below what the recursions resolve even in {DECIMAL_DIGITS}-digit arithmetic; "
            "read their values as zero, or lower cost_cap."
        )
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic at stock levels where the true value is close "
            f"to its bound. Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
        )
    return [Check("postcheck", "all", finding, decision, "warning", not in_decimal) for finding in findings]
