from pathlib import Path

import openpyxl
import pandas as pd
import pytest

from logistics_optim.registry import list_models

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
SPECS = {spec.name: spec for spec in list_models()}


def _sheets(path: Path) -> dict[str, list[list[object]]]:
    """Every sheet's cells as typed: no type guessing, so the text "0012"
    stays text."""
    book = openpyxl.load_workbook(path, read_only=True)
    try:
        return {sheet.title: [list(row) for row in sheet.iter_rows(values_only=True)] for sheet in book.worksheets}
    finally:
        book.close()


def _cells(frame) -> list[list[object]]:
    rows = [list(frame.columns)] + [list(row) for row in frame.itertuples(index=False)]
    return [[None if pd.isna(value) else value for value in row] for row in rows]


def test_every_workbook_belongs_to_a_model():
    assert {path.stem for path in EXAMPLES_DIR.glob("*.xlsx")} == set(SPECS)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_committed_workbook_is_the_models_example(name):
    """Fails when an example or a raw schema changed without
    `uv run python scripts/write_examples.py`."""
    spec = SPECS[name]
    committed = _sheets(EXAMPLES_DIR / f"{name}.xlsx")
    expected = spec.example_frames()

    assert list(committed) == list(expected)
    for sheet, frame in expected.items():
        assert committed[sheet] == _cells(frame), sheet
    assert spec.tabular.from_frames({sheet: expected[sheet] for sheet in expected if sheet != "guide"}) == spec.example


@pytest.mark.parametrize("name", sorted(SPECS))
def test_lowest_target_of_the_example_needs_stock_of_every_item(name):
    spec = SPECS[name]
    params = spec.resolve(spec.example)
    table = spec.core_table(params)

    lowest = spec.availability_baskets(table, spec.example.number_of_systems, [0.8]).iloc[0]

    stock = lowest.filter(like="stock_level")
    assert len(stock) > 0 and (stock > 0).all()
