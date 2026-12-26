"""Alternative ways of supplying one quantity in a raw input.

A raw input class declares them as data:

    INPUT_PATHS = {"arrival_rate": {"direct": ("arrival_rate",),
                                    "derived": ("operating_hours_per_system", ...)}}

and calls `check_input_paths(self)` from a model validator, so the rule that
is enforced and the rule that `TabularLayout.missing_inputs` reports are the
same one: at least one path per target has all of its fields. The first
complete one, in `INPUT_PATHS` order, is used (`complete_path`); a model
records the others as a check (`complete_paths`). Fields of a path that is
not complete are ignored.

A field written `<sheet>.<column>` is a column of another sheet of the same
raw input, given when every row of that sheet gives it. A row validated on
its own cannot see that sheet and counts such a field as given; the input
holding both sheets passes them as `sheets` (sheet name: its rows) to judge
it, and validates the rows again with them.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence

from pydantic import BaseModel
from pydantic_core import PydanticCustomError

from .checks import Check

Sheets = Mapping[str, Sequence[BaseModel]]

# another complete path more than this fraction of the used path's value away is reported
PATHS_AGREE_WITHIN = 0.01


def _given(model: BaseModel, field: str, sheets: Sheets | None) -> bool:
    if "." in field:
        if sheets is None:
            return True
        sheet, column = field.split(".", 1)
        rows = sheets.get(sheet, ())
        return bool(rows) and all(getattr(row, column) is not None for row in rows)
    return getattr(model, field) is not None


def check_input_paths(model: BaseModel, sheets: Sheets | None = None) -> None:
    for paths in type(model).INPUT_PATHS.values():
        if not any(all(_given(model, field, sheets) for field in path) for path in paths.values()):
            ways = ", or ".join(" + ".join(path) for path in paths.values())
            raise PydanticCustomError("missing_input_path", "give {ways}", {"ways": ways})


def complete_paths(model: BaseModel, target: str, sheets: Sheets | None = None) -> list[str]:
    """The names of the paths that can supply `target`, in `INPUT_PATHS` order."""
    return [
        name
        for name, path in type(model).INPUT_PATHS[target].items()
        if all(_given(model, field, sheets) for field in path)
    ]


def complete_path(model: BaseModel, target: str, sheets: Sheets | None = None) -> str:
    """The name of the path that supplies `target`: the first complete one;
    `check_input_paths` has made sure there is one."""
    return complete_paths(model, target, sheets)[0]


def arrival_rate_path_checks(item: str, paths: Sequence[str], rate_from: Callable[[str], float]) -> list[Check]:
    """Which of the complete `paths` gave `item`'s arrival rate, the first,
    and a warning for each other one whose rate is more than
    `PATHS_AGREE_WITHIN` away from it or cannot be computed. `rate_from`
    gives a path's rate per day."""
    used, *others = paths
    rate = rate_from(used)
    checks = [
        Check(
            "precompute",
            item,
            f"The arrival rate can be computed from: {', '.join(paths)}.",
            f"It is taken from the {used} path: {rate:g} per day.",
            "info",
        )
    ]
    for other in others:
        try:
            other_rate = rate_from(other)
            if other_rate == 0 or not math.isfinite(other_rate):
                raise ArithmeticError(f"it comes out as {other_rate:g}")
        except (ValueError, ArithmeticError) as error:
            # a path not used never stops a run that the used one allows
            finding = f"The {other} path's arrival rate cannot be computed: {error}."
            decision = f"The {used} path's value is used; check the {other} path's inputs."
        else:
            if abs(other_rate - rate) <= PATHS_AGREE_WITHIN * rate:
                continue
            finding = (
                f"The {other} path gives an arrival rate of {other_rate:g} per day, "
                f"more than {PATHS_AGREE_WITHIN:.0%} away from the {used} path's {rate:g}."
            )
            decision = f"The {used} path's value is used; check which of the two inputs is right."
        checks.append(Check("precompute", item, finding, decision, "warning"))
    return checks
