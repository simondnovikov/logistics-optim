"""Enumerate the models in this package without knowing their names.

Each model subpackage defines a module-level `SPEC`; `list_models()` finds
them by walking `logistics_optim.models`. A `ModelSpec` only points at the
model's own classes and functions — the models do not share a compute
protocol beyond the core table's `cumulative_cost` and
`expected_backorders` columns.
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

from .tabular import TabularLayout

_MODELS_PACKAGE = "logistics_optim.models"


@dataclass(frozen=True)
class ModelSpec:
    """`core_table`, `table_rows` and `input_warnings` take the final input.
    `table_rows` is the most rows the core table can have, known without
    computing it, so a caller can decline a table it has no room for.
    `input_warnings` lists the limitations that apply to that input without
    stopping the model; an input the model cannot be computed for makes it,
    and `core_table`, raise `ValueError` before computing anything."""

    name: str
    raw_input: type[BaseModel]
    final_input: type[BaseModel]
    resolve: Callable[[Any], Any]
    core_table: Callable[[Any], pd.DataFrame]
    table_rows: Callable[[Any], int]
    input_warnings: Callable[[Any], list[str]]
    availability_baskets: Callable[[pd.DataFrame, int, list[float]], pd.DataFrame]
    plots: Mapping[str, Callable[[pd.DataFrame], Figure]]
    tabular: TabularLayout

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
