"""Conversion between tables and a model's raw (organization-facing) input.

Organizations usually hold their data as tables, not as Pydantic objects.
`TabularLayout` maps a raw input class onto named sheets (plain
`DataFrame`s, no file I/O): every `list[BaseModel]` field becomes a sheet
with one row per element, and the remaining fields become the columns of a
single-row sheet.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, get_args, get_origin

import pandas as pd
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined


@dataclass(frozen=True)
class TabularProblem:
    """One reason a set of sheets could not become a raw input. `row` is the
    0-based position in the sheet's frame; `row`/`column` are None when the
    problem concerns the whole row or sheet."""

    sheet: str
    row: int | None
    column: str | None
    message: str

    def __str__(self) -> str:
        where = self.sheet
        if self.row is not None:
            where += f", row {self.row + 1}"
        if self.column is not None:
            where += f", column {self.column}"
        return f"{where}: {self.message}"


class TabularInputError(ValueError):
    def __init__(self, problems: list[TabularProblem]) -> None:
        self.problems = problems
        super().__init__("; ".join(str(p) for p in problems))


def _row_model(annotation: Any) -> type[BaseModel] | None:
    if get_origin(annotation) is list:
        (element,) = get_args(annotation)
        if isinstance(element, type) and issubclass(element, BaseModel):
            return element
    return None


def _is_blank(value: Any) -> bool:
    if isinstance(value, str):
        return not value.strip()
    return bool(pd.isna(value))


def _records(frame: pd.DataFrame) -> tuple[list[dict[str, Any]], list[int]]:
    """Non-blank rows as dicts of their non-blank cells, with each row's
    position in `frame`."""
    records, positions = [], []
    for position, row in enumerate(frame.to_dict("records")):
        record = {
            column: value.item() if hasattr(value, "item") else value
            for column, value in row.items()
            if not _is_blank(value)
        }
        if record:
            records.append(record)
            positions.append(position)
    return records, positions


class TabularLayout:
    def __init__(self, raw_input: type[BaseModel], *, scalar_sheet: str) -> None:
        self.raw_input = raw_input
        self.scalar_sheet = scalar_sheet
        self.row_models: dict[str, type[BaseModel]] = {
            name: row_model
            for name, field in raw_input.model_fields.items()
            if (row_model := _row_model(field.annotation)) is not None
        }
        self.scalar_columns = [name for name in raw_input.model_fields if name not in self.row_models]

    def _sheet_models(self) -> dict[str, tuple[type[BaseModel], list[str]]]:
        sheets = {name: (model, list(model.model_fields)) for name, model in self.row_models.items()}
        if self.scalar_columns:
            sheets[self.scalar_sheet] = (self.raw_input, self.scalar_columns)
        return sheets

    def template_frames(self) -> dict[str, pd.DataFrame]:
        """One empty frame per sheet, with every column the sheet accepts."""
        return {sheet: pd.DataFrame(columns=columns) for sheet, (_, columns) in self._sheet_models().items()}

    def column_docs(self) -> pd.DataFrame:
        """One row per (sheet, column): whether it is required, its default,
        its description, and which alternative input path it belongs to."""
        rows = []
        for sheet, (model, columns) in self._sheet_models().items():
            path_of = {
                column: f"{target}: {path}"
                for target, paths in getattr(model, "INPUT_PATHS", {}).items()
                for path, path_columns in paths.items()
                for column in path_columns
            }
            for column in columns:
                field = model.model_fields[column]
                rows.append(
                    {
                        "sheet": sheet,
                        "column": column,
                        "required": field.is_required(),
                        "default": None if field.default is PydanticUndefined else field.default,
                        "input_path": path_of.get(column),
                        "description": field.description,
                    }
                )
        return pd.DataFrame(rows)

    def to_frames(self, raw: BaseModel) -> dict[str, pd.DataFrame]:
        frames = {
            sheet: pd.DataFrame(
                [element.model_dump() for element in getattr(raw, sheet)],
                columns=list(model.model_fields),
            )
            for sheet, model in self.row_models.items()
        }
        if self.scalar_columns:
            frames[self.scalar_sheet] = pd.DataFrame(
                [raw.model_dump(include=set(self.scalar_columns))], columns=self.scalar_columns
            )
        return frames

    def from_frames(self, frames: dict[str, pd.DataFrame]) -> BaseModel:
        """Build and validate the raw input. Sheets other than this layout's
        are ignored; a missing sheet counts as empty. Raises
        `TabularInputError` listing every problem found."""
        problems: list[TabularProblem] = []
        data: dict[str, Any] = {}
        positions: dict[str, list[int]] = {}

        for sheet, (_, columns) in self._sheet_models().items():
            frame = frames.get(sheet, pd.DataFrame())
            problems += [
                TabularProblem(sheet, None, str(column), "unknown column")
                for column in frame.columns
                if column not in columns
            ]
            records, positions[sheet] = _records(frame)
            if sheet in self.row_models:
                data[sheet] = records
            elif len(records) > 1:
                problems.append(
                    TabularProblem(sheet, None, None, f"expected one row, found {len(records)}")
                )
            elif records:
                data.update(records[0])
        if problems:
            raise TabularInputError(problems)

        try:
            return self.raw_input.model_validate(data)
        except ValidationError as error:
            raise TabularInputError(
                [self._locate(e["loc"], e["msg"], positions) for e in error.errors()]
            ) from error

    def _locate(self, loc: tuple, message: str, positions: dict[str, list[int]]) -> TabularProblem:
        message = message.removeprefix("Value error, ")
        if loc and loc[0] in self.row_models:
            sheet = loc[0]
            row = positions[sheet][loc[1]] if len(loc) > 1 else None
            column = loc[2] if len(loc) > 2 else None
            return TabularProblem(sheet, row, column, message)
        scalar_positions = positions.get(self.scalar_sheet, [])
        row = scalar_positions[0] if scalar_positions else None
        return TabularProblem(self.scalar_sheet, row, loc[0] if loc else None, message)
