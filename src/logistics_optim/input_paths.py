"""Alternative ways of supplying one quantity in a raw input.

A raw input class declares them as data:

    INPUT_PATHS = {"arrival_rate": {"direct": ("arrival_rate",),
                                    "derived": ("utilization_per_system", ...)}}

and calls `check_input_paths(self)` from a model validator, so the rule that
is enforced and the rule that `TabularLayout.missing_inputs` reports are the
same one: exactly one path per target has all of its fields. Fields of a
path that is not complete are ignored.
"""

from __future__ import annotations

from pydantic import BaseModel
from pydantic_core import PydanticCustomError


def check_input_paths(model: BaseModel) -> None:
    for paths in type(model).INPUT_PATHS.values():
        complete = [
            path for path in paths.values() if all(getattr(model, field) is not None for field in path)
        ]
        if len(complete) == 1:
            continue
        ways = ", or ".join(" + ".join(path) for path in paths.values())
        if not complete:
            raise PydanticCustomError("missing_input_path", "give {ways}", {"ways": ways})
        raise PydanticCustomError("conflicting_input_paths", "give only one of: {ways}", {"ways": ways})


def complete_path(model: BaseModel, target: str) -> str:
    """The name of the path that supplies `target`; `check_input_paths`
    has made sure there is exactly one."""
    (name,) = (
        name
        for name, path in type(model).INPUT_PATHS[target].items()
        if all(getattr(model, field) is not None for field in path)
    )
    return name
