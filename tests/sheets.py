"""A model's example as its sheets, some of them replaced, and what is said of them: for the tests of a raw input."""

import pandas as pd
import pytest

from logistics_optim.eligibility import Eligibility, check_eligibility, read_frames
from logistics_optim.registry import ModelSpec
from logistics_optim.tabular import TabularInputError


def frames(spec: ModelSpec, **sheets: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return spec.tabular.to_frames(spec.example) | sheets


def example_sheet(spec: ModelSpec, name: str) -> pd.DataFrame:
    return frames(spec)[name]


def blank(spec: ModelSpec, sheet: str, *columns: str) -> pd.DataFrame:
    frame = example_sheet(spec, sheet).astype(object)
    frame[list(columns)] = None
    return frame


def problems(spec: ModelSpec, given: dict[str, pd.DataFrame]) -> list[tuple]:
    with pytest.raises(TabularInputError) as caught:
        read_frames(spec, given)
    return [(p.sheet, p.row, p.column, p.kind, p.message) for p in caught.value.problems]


def eligibility(spec: ModelSpec, given: dict[str, pd.DataFrame]) -> Eligibility:
    (result,) = [result for result in check_eligibility(given) if result.model.name == spec.name]
    return result
