"""Which models can run on a given set of tables, and what the others lack."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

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
    """One result per registered model, in registry order. A column that
    another model reads on the same sheet is not a problem for a model that
    does not; a column no model reads is (it is most likely a typo)."""
    specs = list_models()
    columns = {spec.name: _columns(spec) for spec in specs}
    results = []
    for spec in specs:
        others: dict[str, set[str]] = {}
        for name, sheets in columns.items():
            if name != spec.name:
                for sheet, sheet_columns in sheets.items():
                    others.setdefault(sheet, set()).update(sheet_columns)
        own = _without(frames, others, columns[spec.name])
        try:
            spec.tabular.from_frames(own)
            problems: list[TabularProblem] = []
        except TabularInputError as error:
            problems = [p for p in error.problems if p.kind not in _MISSING_KINDS]
        results.append(
            Eligibility(spec, tuple(spec.tabular.missing_inputs(own)), tuple(problems))
        )
    return results


def _columns(spec: ModelSpec) -> dict[str, set[str]]:
    return {sheet: set(frame.columns) for sheet, frame in spec.tabular.template_frames().items()}


def _without(
    frames: dict[str, pd.DataFrame], others: dict[str, set[str]], own: dict[str, set[str]]
) -> dict[str, pd.DataFrame]:
    """The frames without the columns that only other models read on that
    sheet, names matched as `from_frames` matches them."""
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
