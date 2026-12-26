"""Conversion between tables and a model's raw (organization-facing) input.

Organizations usually hold their data as tables, not as Pydantic objects.
`TabularLayout` maps a raw input class onto named sheets (plain
`DataFrame`s, no file I/O): every `list[BaseModel]` field becomes a sheet
with one row per element, and the remaining fields become the columns of a
single-row sheet.
"""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from typing import Any, get_args, get_origin

import pandas as pd
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticUndefined

_OPERATING_HOURS = {
    "utilization_per_system": "operating_hours_per_system",
    "utilization_time_unit": "operating_hours_time_unit",
}
_PRODUCT_VARIANTS = {"subtype_name": "product_variant_name", **_OPERATING_HOURS}
_OPERATING_PROGRAM = {"flying_hours_per_day": "operating_hours_per_day"}
_DEMAND_RATE = {"arrival_rate": "demand_rate", "arrival_rate_time_unit": "demand_rate_time_unit"}
_TURNAROUND_TIME = {
    "mean_repair_time": "repair_turnaround_time",
    "mean_repair_time_unit": "repair_turnaround_time_unit",
}
_SITE_NAME = {"base_name": "site_name"}
_SITES = {**_SITE_NAME, "unit_cost": "unit_price", **_OPERATING_HOURS, **_DEMAND_RATE}
_SITE_STOCKS = {**_SITE_NAME, "stock_on_hand": "existing_quantity"}
_DEMAND_RATES = {**_SITE_NAME, **_DEMAND_RATE}
# the names that versions 0.31.0, 0.32.0 and 0.33.0 replaced, read nowhere, each with today's: only for the message
# that refuses one
RETIRED_SHEETS = {
    "flying_program": "operating_program",
    "subtypes": "product_variants",
    "arrivals": "demand_rates",
    "bases": "sites",
    "base_stocks": "site_stocks",
}
# by sheet, a renamed sheet under both of its names
RETIRED_COLUMNS: dict[str, dict[str, str]] = {
    "items": {
        "unit_cost": "unit_price",
        **_OPERATING_HOURS,
        "stock_on_hand": "existing_quantity",
        "depot_stock_on_hand": "depot_existing_quantity",
        **_DEMAND_RATE,
        **_TURNAROUND_TIME,
        "base_repair_time": "site_repair_turnaround_time",
        "base_repair_time_unit": "site_repair_turnaround_time_unit",
        "base_repair_turnaround_time": "site_repair_turnaround_time",
        "base_repair_turnaround_time_unit": "site_repair_turnaround_time_unit",
        "depot_repair_time": "depot_repair_and_transit_time",
        "depot_repair_time_unit": "depot_repair_and_transit_time_unit",
        "order_and_ship_time": "order_and_shipping_time",
        "order_and_ship_time_unit": "order_and_shipping_time_unit",
        "nrts_share": "depot_repair_share",
        "base_mean_repair_time": "site_mean_repair_time",
        "base_mean_repair_time_unit": "site_mean_repair_time_unit",
        "max_base_channels": "max_site_channels",
        "base_channel_cost": "site_channel_cost",
        "share_to_base_repair": "share_to_site_repair",
        "share_base_repair_to_depot": "share_site_repair_to_depot",
    },
    "bases": _SITES,
    "sites": _SITES,
    "srus": {
        "unit_cost": "unit_price",
        "stock_on_hand": "existing_quantity",
        **_DEMAND_RATE,
        **_TURNAROUND_TIME,
        "share_of_lru_failures": "share_of_lru_removals",
    },
    "base_stocks": _SITE_STOCKS,
    "site_stocks": _SITE_STOCKS,
    "settings": {
        "depot_unit_cost": "depot_unit_price",
        "transport_time_base_to_depot": "transit_time_site_to_depot",
        "transport_time_base_to_depot_unit": "transit_time_site_to_depot_unit",
        "transport_time_depot_to_base": "transit_time_depot_to_site",
        "transport_time_depot_to_base_unit": "transit_time_depot_to_site_unit",
        "transit_time_base_to_depot": "transit_time_site_to_depot",
        "transit_time_base_to_depot_unit": "transit_time_site_to_depot_unit",
        "transit_time_depot_to_base": "transit_time_depot_to_site",
        "transit_time_depot_to_base_unit": "transit_time_depot_to_site_unit",
        "lateral_supply_time": "lateral_transit_time",
        "lateral_supply_time_unit": "lateral_transit_time_unit",
    },
    "applications": {"subtype_name": "product_variant_name", "qpa": "quantity_per_system"},
    "subtypes": _PRODUCT_VARIANTS,
    "product_variants": _PRODUCT_VARIANTS,
    "flying_program": _OPERATING_PROGRAM,
    "operating_program": _OPERATING_PROGRAM,
    "arrivals": _DEMAND_RATES,
    "demand_rates": _DEMAND_RATES,
}
# on `items`, what replaced an LRU's repair time in the models with SRUs instead
RETIRED_WITH_SRUS = {
    "mean_repair_time": "repair_turnaround_time_sru_in_stock",
    "mean_repair_time_unit": "repair_turnaround_time_sru_in_stock_unit",
}


@dataclass(frozen=True)
class TabularProblem:
    """One reason a set of sheets could not become a raw input. `row` is the
    0-based position in the sheet's frame; `row`/`column` are None when the
    problem concerns the whole row or sheet. `kind` is the Pydantic error
    type (`missing`, `greater_than`, `missing_input_path`, ...), or
    `unknown_column` / `retired_sheet` / `row_count` / `duplicate_sheet` /
    `duplicate_column` for the checks made before validation. The message of
    a retired sheet, and of an unknown column that is a retired one, says
    the name that replaced it.

    `str()` counts data rows from 1; in a spreadsheet with a header row that
    is one less than the row number shown there."""

    sheet: str
    row: int | None
    column: str | None
    message: str
    kind: str

    def __str__(self) -> str:
        where = self.sheet
        if self.row is not None:
            where += f", row {self.row + 1}"
        if self.column is not None:
            where += f", column {self.column}"
        return f"{where}: {self.message}"


@dataclass(frozen=True)
class MissingInput:
    """Data whose absence stops the model from running: adding the columns
    of any one of `alternatives` supplies `target`. `rows` are the 0-based
    frame positions lacking it; None means the sheet has no rows at all."""

    sheet: str
    target: str
    alternatives: tuple[tuple[str, ...], ...]
    rows: tuple[int, ...] | None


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


def _normalised(frames: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], list[TabularProblem]]:
    """Sheet and column names trimmed and lower-cased, as hand-edited
    spreadsheets rarely keep them exact, and a problem for every name that
    then occurs twice (for a repeated sheet, that alone)."""
    normalised: dict[str, pd.DataFrame] = {}
    problems = []
    for name, frame in frames.items():
        sheet = str(name).strip().lower()
        if sheet in normalised:
            problems.append(TabularProblem(sheet, None, None, "more than one sheet has this name", "duplicate_sheet"))
            continue
        frame = frame.rename(columns=lambda column: str(column).strip().lower())
        repeated = frame.columns.duplicated()
        problems += [
            TabularProblem(sheet, None, column, "more than one column has this name", "duplicate_column")
            for column in frame.columns[repeated]
        ]
        normalised[sheet] = frame.loc[:, ~repeated]
    repeated_sheets = {p.sheet for p in problems if p.column is None}
    return normalised, [p for p in dict.fromkeys(problems) if p.column is None or p.sheet not in repeated_sheets]


def _unknown_column(sheet: str, column: str, read: Collection[str]) -> TabularProblem:
    """`read` are the columns that the layout has on that sheet."""
    new = RETIRED_COLUMNS.get(sheet, {}).get(column)
    with_srus = RETIRED_WITH_SRUS.get(column) if sheet == "items" else None
    if with_srus in read:
        new = with_srus
    elif with_srus and new not in read:
        new = f"{new}, or {with_srus} for an LRU with SRUs"
    message = f"unknown column: {column} is now named {new}" if new else "unknown column"
    return TabularProblem(sheet, None, column, message, "unknown_column")


def _as_text(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _records(
    frame: pd.DataFrame, model: type[BaseModel], columns: list[str]
) -> tuple[list[dict[str, Any]], list[int]]:
    """Non-blank rows as dicts of their non-blank cells in `columns`, with
    each row's position in `frame`."""
    # a spreadsheet reader types a part number such as 4711 as a number
    text_columns = {name for name in columns if model.model_fields[name].annotation is str}
    records, positions = [], []
    for position, row in enumerate(frame.to_dict("records")):
        record = {
            column: value.item() if hasattr(value, "item") else value
            for column, value in row.items()
            if column in columns and not _is_blank(value)
        }
        record.update({c: _as_text(v) for c, v in record.items() if c in text_columns})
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
            # a column can belong to several paths (number_of_systems)
            path_of: dict[str, str] = {}
            for target, paths in getattr(model, "INPUT_PATHS", {}).items():
                for column in dict.fromkeys(c for path_columns in paths.values() for c in path_columns):
                    names = [path for path, path_columns in paths.items() if column in path_columns]
                    path_of[column] = f"{target}: {', '.join(names)}"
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
        are ignored; a missing sheet counts as empty; sheet and column names
        are matched ignoring case and surrounding spaces, and two of this
        layout's that then match are a problem: nothing is read from that
        sheet and the input is not validated. A sheet of this layout under
        its retired name is a problem too, not one to ignore. Raises `TabularInputError`
        listing every problem found."""
        frames, duplicates = _normalised(frames)
        problems = self._ambiguities(duplicates)
        ambiguous = {p.sheet for p in problems}
        repeated_sheets = {p.sheet for p in problems if p.column is None}
        data: dict[str, Any] = {}
        positions: dict[str, list[int]] = {}
        validate = not problems
        problems += self._retired_sheets(frames)

        for sheet, (model, columns) in self._sheet_models().items():
            if sheet in repeated_sheets:
                continue
            frame = frames.get(sheet, pd.DataFrame())
            problems += [
                _unknown_column(sheet, column, columns) for column in frame.columns if column not in columns
            ]
            if sheet in ambiguous:
                continue
            records, positions[sheet] = _records(frame, model, columns)
            if sheet in self.row_models:
                data[sheet] = records
            elif len(records) > 1:
                problems.append(
                    TabularProblem(sheet, None, None, f"expected one row, found {len(records)}", "row_count")
                )
                validate = False
            elif records:
                data.update(records[0])

        raw = None
        if validate:
            try:
                raw = self.raw_input.model_validate(data)
            except ValidationError as error:
                problems += [self._locate(e, positions) for e in error.errors()]
        if problems:
            raise TabularInputError(problems)
        return raw

    def _retired_sheets(self, frames: dict[str, pd.DataFrame]) -> list[TabularProblem]:
        """This layout's sheets given under a retired name, with the
        retired columns on them."""
        problems = []
        sheets = self._sheet_models()
        for sheet, new in RETIRED_SHEETS.items():
            if sheet in frames and new in sheets:
                problems.append(
                    TabularProblem(sheet, None, None, f"unknown sheet: {sheet} is now named {new}", "retired_sheet")
                )
                _, read = sheets[new]
                problems += [
                    _unknown_column(sheet, c, read) for c in frames[sheet].columns if c in RETIRED_COLUMNS[sheet]
                ]
        return problems

    def _ambiguities(self, duplicates: list[TabularProblem]) -> list[TabularProblem]:
        """The repeated names that are ones this layout reads."""
        sheets = self._sheet_models()
        return [p for p in duplicates if p.sheet in sheets and p.column in (None, *sheets[p.sheet][1])]

    def _locate(self, error: Any, positions: dict[str, list[int]]) -> TabularProblem:
        loc, kind = error["loc"], error["type"]
        message = error["msg"].removeprefix("Value error, ")
        if loc and loc[0] in self.row_models:
            sheet = loc[0]
            if kind == "too_short" and len(loc) == 1:
                ctx = error["ctx"]
                message = f"expected at least {ctx['min_length']} rows, found {ctx['actual_length']}"
            if kind == "too_long" and len(loc) == 1:
                ctx = error["ctx"]
                message = f"expected at most {ctx['max_length']} rows, found {ctx['actual_length']}"
            row = positions[sheet][loc[1]] if len(loc) > 1 else None
            column = loc[2] if len(loc) > 2 else None
            return TabularProblem(sheet, row, column, message, kind)
        scalar_positions = positions.get(self.scalar_sheet, [])
        row = scalar_positions[0] if scalar_positions else None
        return TabularProblem(self.scalar_sheet, row, loc[0] if loc else None, message, kind)

    def missing_inputs(self, frames: dict[str, pd.DataFrame]) -> list[MissingInput]:
        """What the sheets lack: required columns, and for each alternative
        input path (the row model's `INPUT_PATHS`) with no complete path,
        the fewest columns that complete one, each set once
        (`_worth_offering`). A path's `<sheet>.<column>` is given when
        every row of that sheet gives the column. Says nothing about a
        sheet `from_frames` rejects for a repeated name, nor about one
        without rows that the raw input can do without."""
        frames, duplicates = _normalised(frames)
        ambiguous = {p.sheet for p in self._ambiguities(duplicates)}
        missing: dict[tuple[str, str, tuple[tuple[str, ...], ...]], list[int] | None] = {}
        read = {
            sheet: _records(frames.get(sheet, pd.DataFrame()), model, columns)
            for sheet, (model, columns) in self._sheet_models().items()
            if sheet not in ambiguous
        }
        elsewhere = {
            f"{sheet}.{column}"
            for sheet, (records, _) in read.items()
            if sheet in self.row_models and records
            for column in self.row_models[sheet].model_fields
            if all(column in record for record in records)
        }
        for sheet, (model, columns) in self._sheet_models().items():
            if sheet in ambiguous:
                continue
            required = [c for c in columns if model.model_fields[c].is_required()]
            paths = getattr(model, "INPUT_PATHS", {})
            records, positions = read[sheet]
            if not records and (required or paths) and not self._may_be_empty(sheet):
                for column in required:
                    missing[sheet, column, ((column,),)] = None
                for target, alternatives in paths.items():
                    missing[sheet, target, _worth_offering(list(alternatives.values()))] = None
            for record, position in zip(records, positions):
                given = record.keys() | elsewhere
                for column in required:
                    if column not in record:
                        missing.setdefault((sheet, column, ((column,),)), []).append(position)
                for target, alternatives in paths.items():
                    if not any(all(c in given for c in path) for path in alternatives.values()):
                        still_needed = _worth_offering(
                            [tuple(c for c in path if c not in given) for path in alternatives.values()]
                        )
                        missing.setdefault((sheet, target, still_needed), []).append(position)
        return [
            MissingInput(sheet, target, alternatives, None if rows is None else tuple(rows))
            for (sheet, target, alternatives), rows in missing.items()
        ]

    def _may_be_empty(self, sheet: str) -> bool:
        """Whether `sheet` lists rows that the raw input can do without."""
        return sheet in self.row_models and not self.raw_input.model_fields[sheet].is_required()


def _worth_offering(still_needed: list[tuple[str, ...]]) -> tuple[tuple[str, ...], ...]:
    """The ways to complete an input path, without those that hold all of
    another way (that way alone completes a path) and without repeats (two
    paths may need the same columns, e.g. the operating hours)."""
    offered: list[tuple[str, ...]] = []
    for needed in still_needed:
        if any(set(fewer) < set(needed) for fewer in still_needed):
            continue
        if not any(set(needed) == set(kept) for kept in offered):
            offered.append(needed)
    return tuple(offered)
