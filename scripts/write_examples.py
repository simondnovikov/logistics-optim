"""Write `examples/<model>.xlsx` for every model from its `SPEC.example`.

Run after changing a model's example or raw schema:
    uv run python scripts/write_examples.py
"""

import io
import re
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.utils import get_column_letter

from logistics_optim.registry import list_models

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"
# fixed, so that regenerating an unchanged example leaves the file unchanged
_STAMP = datetime(2026, 1, 1, tzinfo=UTC)


def _write_with_fixed_times(buffer: io.BytesIO, path: Path) -> None:
    # openpyxl stamps the zip entries and the document's `modified` with the time of saving
    with zipfile.ZipFile(buffer) as source, zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as target:
        for entry in source.infolist():
            fixed = zipfile.ZipInfo(entry.filename, date_time=_STAMP.timetuple()[:6])
            fixed.compress_type = zipfile.ZIP_DEFLATED
            content = source.read(entry)
            if entry.filename == "docProps/core.xml":
                content = re.sub(
                    rb"(<dcterms:modified[^>]*>)[^<]*", rb"\g<1>" + _STAMP.strftime("%Y-%m-%dT%H:%M:%SZ").encode(), content
                )
            target.writestr(fixed, content)


def main() -> None:
    EXAMPLES_DIR.mkdir(exist_ok=True)
    names = set()
    for spec in list_models():
        book = openpyxl.Workbook()
        book.remove(book.active)
        for sheet_name, frame in spec.example_frames().items():
            sheet = book.create_sheet(sheet_name)
            sheet.append(list(frame.columns))
            for row in frame.itertuples(index=False):
                # text stays text: a part number "0012" is not the number 12
                sheet.append([None if pd.isna(value) else value for value in row])
            for cell in (cell for row in sheet.iter_rows() for cell in row):
                if cell.data_type == "f":
                    cell.data_type = "s"  # text starting with "=" is text, not a formula
            for index, column in enumerate(frame.columns, start=1):
                width = max([len(str(column)), *(len(str(value)) for value in frame[column] if value is not None)])
                sheet.column_dimensions[get_column_letter(index)].width = min(width + 2, 90)
            sheet.freeze_panes = "A2"
        book.properties.created = book.properties.modified = _STAMP
        buffer = io.BytesIO()
        book.save(buffer)
        _write_with_fixed_times(buffer, EXAMPLES_DIR / f"{spec.name}.xlsx")
        names.add(f"{spec.name}.xlsx")
    for stale in EXAMPLES_DIR.glob("*.xlsx"):
        if stale.name not in names:
            stale.unlink()


if __name__ == "__main__":
    main()
