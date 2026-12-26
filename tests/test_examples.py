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
        sheets = {}
        for sheet in book.worksheets:
            rows = [list(row) for row in sheet.iter_rows()]
            assert not [cell.coordinate for row in rows for cell in row if cell.data_type == "f"], sheet.title
            sheets[sheet.title] = [[cell.value for cell in row] for row in rows]
        return sheets
    finally:
        book.close()


def _typed(rows: list[list[object]]) -> list[list[tuple[str, object]]]:
    # `==` alone takes True for 1; an int and a float of the same value are one number in a cell
    return [[("bool" if isinstance(v, bool) else "text" if isinstance(v, str) else "other", v) for v in row] for row in rows]


def _cells(frame: pd.DataFrame) -> list[list[object]]:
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
        assert _typed(committed[sheet]) == _typed(_cells(frame)), sheet
    read_back = {
        sheet: pd.DataFrame(rows[1:], columns=rows[0], dtype=object) for sheet, rows in committed.items() if sheet != "guide"
    }
    assert spec.tabular.from_frames(read_back) == spec.example


@pytest.mark.parametrize("name", sorted(SPECS))
def test_lowest_target_of_the_example_needs_stock_of_every_item(name):
    spec = SPECS[name]
    params = spec.resolve(spec.example)
    table = spec.core_table(params)

    lowest = spec.availability_baskets(table, [0.8]).iloc[0]

    stock = lowest.filter(like="stock_level")
    if name == "depot_single_site_multi_lru_operating_program":
        # the depot's columns are a part of an item's stock there, and may be 0
        stock = stock[[f"stock_level_{item.item_name}" for item in params.items]]
    assert len(stock) > 0 and (stock > 0).all()
