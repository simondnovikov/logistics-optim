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
    """One result per registered model, in registry order."""
    results = []
    for spec in list_models():
        try:
            spec.tabular.from_frames(frames)
            problems: list[TabularProblem] = []
        except TabularInputError as error:
            problems = [p for p in error.problems if p.kind not in _MISSING_KINDS]
        results.append(
            Eligibility(spec, tuple(spec.tabular.missing_inputs(frames)), tuple(problems))
        )
    return results
