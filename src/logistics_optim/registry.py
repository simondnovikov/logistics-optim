"""Enumerate the models in this package without knowing their names.

Each model subpackage defines a module-level `SPEC`; `list_models()` finds
them by walking `logistics_optim.models`. A `ModelSpec` only points at the
model's own classes and functions — the models do not share a compute
protocol beyond the core table's `cumulative_cost` and
`expected_backorders` columns, and `availability` when the input gives
`number_of_systems`.
"""

from __future__ import annotations

import importlib
import pkgutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import resources
from typing import Any

import pandas as pd
from matplotlib.figure import Figure
from pydantic import BaseModel

from .checks import Check
from .tabular import TabularLayout

_MODELS_PACKAGE = "logistics_optim.models"


@dataclass(frozen=True)
class ModelSpec:
    """Running a model: `resolve` the raw input, call `precompute(raw,
    params)` (the record of how it will be computed; `ValueError`, before
    anything is computed, for an input it cannot be computed for), compute
    `core_table(params)`, then `postcheck(params, table)` (the record of
    what the table shows that its reader has to know). All three take
    `raised_precision=True` to compute the same equations in more digits,
    which a postcheck finding may suggest (`Check.suggests_raised_precision`).
    `table_rows(params, *, raised_precision=False)` is the most rows the core
    table can have when computed at that precision, known before the core
    table is computed, so a caller can decline a table it has no room for;
    pass the same `raised_precision` as to `core_table` (most models'
    bound does not depend on it). `work(params, *, raised_precision=False)`
    likewise bounds how many elementary steps computing it takes, so a
    caller can decline a computation that would take too long; most models
    count from the input alone, while Model 5 may compute its first two
    steps, within bounds, and then raises where `table_rows` does. Its unit is
    one row of Model 1's recursion in double precision: a run takes at
    most a fixed number of seconds per unit, which `tests/test_work.py`
    checks. `example` is one valid raw input, the one in the repository's
    `examples/<name>.xlsx`."""

    name: str
    raw_input: type[BaseModel]
    final_input: type[BaseModel]
    resolve: Callable[[Any], Any]
    core_table: Callable[..., pd.DataFrame]
    table_rows: Callable[..., int]
    work: Callable[..., float]
    precompute: Callable[..., list[Check]]
    postcheck: Callable[..., list[Check]]
    availability_baskets: Callable[[pd.DataFrame, list[float]], pd.DataFrame]
    plots: Mapping[str, Callable[[pd.DataFrame], Figure]]
    example: BaseModel
    tabular: TabularLayout

    def example_frames(self) -> dict[str, pd.DataFrame]:
        """The example as the sheets of a workbook, then a `guide` sheet
        describing every column."""
        return self.tabular.to_frames(self.example) | {"guide": self.tabular.column_docs()}

    @property
    def title(self) -> str:
        """The heading of the model's README."""
        readme = resources.files(f"{_MODELS_PACKAGE}.{self.name}").joinpath("README.md")
        return readme.read_text().splitlines()[0].removeprefix("# ")


def list_models() -> list[ModelSpec]:
    package = importlib.import_module(_MODELS_PACKAGE)
    return [
        importlib.import_module(f"{_MODELS_PACKAGE}.{module.name}").SPEC
        for module in pkgutil.iter_modules(package.__path__)
        if module.ispkg
    ]


def get_model(name: str) -> ModelSpec:
    specs = {spec.name: spec for spec in list_models()}
    if name not in specs:
        raise KeyError(f"unknown model {name!r}; available: {sorted(specs)}")
    return specs[name]
