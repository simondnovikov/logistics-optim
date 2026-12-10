"""Write `examples/<model>.xlsx` for every model from its `SPEC.example`.

Run after changing a model's example or raw schema:
    uv run python scripts/write_examples.py
"""

from pathlib import Path

import pandas as pd

from logistics_optim.registry import list_models

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def main() -> None:
    EXAMPLES_DIR.mkdir(exist_ok=True)
    for spec in list_models():
        with pd.ExcelWriter(EXAMPLES_DIR / f"{spec.name}.xlsx") as writer:
            for sheet, frame in spec.example_frames().items():
                frame.to_excel(writer, sheet_name=sheet, index=False)


if __name__ == "__main__":
    main()
