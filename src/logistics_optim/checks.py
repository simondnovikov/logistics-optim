"""What a model decided before computing a table and found in it afterwards.

Every model has a `precompute`, which inspects the input and decides how to
compute it (or raises `ValueError` when it cannot be computed at all), and a
`postcheck`, which inspects the computed table. Both return `Check`s, so
that every decision and finding reaches the reader of the result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import pandas as pd


@dataclass(frozen=True)
class Check:
    """One decision or finding. `level` is `warning` when the reader of the
    result has to be told, `info` when it only records what was done.
    `suggests_raised_precision` marks a finding that computing the same
    model at raised precision would remove."""

    stage: Literal["precompute", "postcheck"]
    item: str
    finding: str
    decision: str
    level: Literal["info", "warning"]
    suggests_raised_precision: bool = False

    def __str__(self) -> str:
        return f"{self.item}: {self.finding} {self.decision}"


def checks_frame(checks: list[Check]) -> pd.DataFrame:
    """One row per check, for a sheet of the result workbook."""
    columns = ["stage", "item", "level", "finding", "decision", "suggests_raised_precision"]
    return pd.DataFrame([{column: getattr(check, column) for column in columns} for check in checks], columns=columns)


def out_of_range(table: pd.DataFrame, bounds: dict[str, tuple[float | None, float | None]]) -> list[str]:
    """For each column with values outside its `(low, high)` bounds (`None`
    for no bound), one sentence: how many rows, from which index, the most
    extreme value."""
    findings = []
    for column, (low, high) in bounds.items():
        values = table[column].astype(float)
        outside = pd.Series(False, index=values.index)
        if low is not None:
            outside |= values < low
        if high is not None:
            outside |= values > high
        if not outside.any():
            continue
        bad = values[outside]
        extreme = bad.min() if low is not None and bad.min() < low else bad.max()
        if high is None:
            allowed = f"at least {low:g}"
        elif low is None:
            allowed = f"at most {high:g}"
        else:
            allowed = f"[{low:g}, {high:g}]"
        # repr: the shortest text that is this double, so 1.0000000000000007 is not shown as 1
        findings.append(
            f"{column} is outside its valid range ({allowed}) in {len(bad)} of {len(values)} rows, "
            f"the first at {table.index.name or 'row'} {bad.index[0]}, the most extreme {float(extreme)!r}."
        )
    return findings
