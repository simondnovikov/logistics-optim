"""Which models can run on a given set of tables, and what the others lack."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from pydantic import BaseModel

from .registry import ModelSpec, list_models
from .tabular import MissingInput, TabularInputError, TabularProblem

_MISSING_KINDS = {"missing", "missing_input_path"}


@dataclass(frozen=True)
class Eligibility:
    """`missing` is the data that would have to be added; `problems` is
    everything else that stops the model (invalid values, unknown columns,
    the wrong number of rows)."""

    model: ModelSpec
    missing: tuple[MissingInput, ...]
    problems: tuple[TabularProblem, ...]

    @property
    def can_run(self) -> bool:
        return not self.missing and not self.problems


def check_eligibility(frames: dict[str, pd.DataFrame]) -> list[Eligibility]:
    """One result per registered model, in registry order, judged as
    `read_frames` reads the tables: a model that `can_run` is one whose
    `read_frames` succeeds."""
    results = []
    for spec in list_models():
        own = own_columns(spec, frames)
        try:
            spec.tabular.from_frames(own)
            problems: list[TabularProblem] = []
        except TabularInputError as error:
            problems = [p for p in error.problems if p.kind not in _MISSING_KINDS]
        results.append(Eligibility(spec, tuple(spec.tabular.missing_inputs(own)), tuple(problems)))
    return results


def read_frames(spec: ModelSpec, frames: dict[str, pd.DataFrame]) -> BaseModel:
    """`spec.tabular.from_frames` on one set of tables that may also hold
    other models' data: a column that only other registered models read on
    the same sheet is ignored; a column no model reads is still an
    `unknown_column` problem (it is most likely a typo)."""
    return spec.tabular.from_frames(own_columns(spec, frames))


def own_columns(spec: ModelSpec, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """The frames without the columns that only other registered models
    read on that sheet, names matched as `from_frames` matches them."""
    own = _columns(spec)
    others: dict[str, set[str]] = {}
    for other in list_models():
        if other.name != spec.name:
            for sheet, columns in _columns(other).items():
                others.setdefault(sheet, set()).update(columns)
    kept = {}
    for name, frame in frames.items():
        sheet = str(name).strip().lower()
        foreign = [
            column
            for column in frame.columns
            if (key := str(column).strip().lower()) in others.get(sheet, set()) and key not in own.get(sheet, set())
        ]
        kept[name] = frame.drop(columns=foreign)
    return kept


def _columns(spec: ModelSpec) -> dict[str, set[str]]:
    return {sheet: set(frame.columns) for sheet, frame in spec.tabular.template_frames().items()}
