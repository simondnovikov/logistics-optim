from pathlib import Path

import pandas as pd
import pytest

from logistics_optim.registry import list_models

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
SPECS = {spec.name: spec for spec in list_models()}


@pytest.mark.parametrize("name", sorted(SPECS))
def test_committed_workbook_is_the_models_example(name):
    """Fails when an example or a raw schema changed without
    `uv run python scripts/write_examples.py`."""
    spec = SPECS[name]
    committed = pd.read_excel(EXAMPLES_DIR / f"{name}.xlsx", sheet_name=None)
    expected = spec.example_frames()

    assert list(committed) == list(expected)
    for sheet, frame in expected.items():
        # a blank cell reads back as NaN whatever was written: None or NaN
        pd.testing.assert_frame_equal(committed[sheet], frame.fillna(float("nan")), check_dtype=False)
    data_sheets = {sheet: frame for sheet, frame in committed.items() if sheet != "guide"}
    assert spec.tabular.from_frames(data_sheets) == spec.example


@pytest.mark.parametrize("name", sorted(SPECS))
def test_lowest_target_of_the_example_needs_stock_of_every_item(name):
    spec = SPECS[name]
    params = spec.resolve(spec.example)
    table = spec.core_table(params)

    lowest = spec.availability_baskets(table, spec.example.number_of_systems, [0.8]).iloc[0]

    stock = lowest.filter(like="stock_level")
    assert len(stock) > 0 and (stock > 0).all()
