"""Alternative ways of supplying one quantity in a raw input.

A raw input class declares them as data:

    INPUT_PATHS = {"arrival_rate": {"direct": ("arrival_rate",),
                                    "derived": ("utilization_per_system", ...)}}

and calls `check_input_paths(self)` from a model validator, so the rule that
is enforced and the rule that `TabularLayout.missing_inputs` reports are the
same one: at least one path per target has all of its fields. The first
complete one, in `INPUT_PATHS` order, is used (`complete_path`); a model
records the others as a check (`complete_paths`). Fields of a path that is
not complete are ignored.
"""

from __future__ import annotations

from pydantic import BaseModel
from pydantic_core import PydanticCustomError


def check_input_paths(model: BaseModel) -> None:
    for paths in type(model).INPUT_PATHS.values():
        if not any(all(getattr(model, field) is not None for field in path) for path in paths.values()):
            ways = ", or ".join(" + ".join(path) for path in paths.values())
            raise PydanticCustomError("missing_input_path", "give {ways}", {"ways": ways})


def complete_paths(model: BaseModel, target: str) -> list[str]:
    """The names of the paths that can supply `target`, in `INPUT_PATHS` order."""
    return [
        name
        for name, path in type(model).INPUT_PATHS[target].items()
        if all(getattr(model, field) is not None for field in path)
    ]


def complete_path(model: BaseModel, target: str) -> str:
    """The name of the path that supplies `target`: the first complete one;
    `check_input_paths` has made sure there is one."""
    return complete_paths(model, target)[0]
