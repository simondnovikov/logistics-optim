"""Shared helper for the mandatory end-to-end test in each model's test file.

Every `models/<model>/` test module ends with a test that runs the full raw
input -> resolve -> compute -> outputs pipeline and writes the input and
outputs to tests/e2e_output/<model_name>/ for hand inspection. This module
holds the shared write-to-disk logic so each model's test only supplies its
own data/table/figures.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

E2E_OUTPUT_ROOT = Path(__file__).parent / "e2e_output"


def write_end_to_end_outputs(
    model_name: str,
    *,
    raw_input: pd.DataFrame,
    sheets: dict[str, pd.DataFrame],
    figures: dict[str, Figure],
) -> Path:
    """Write input.csv, outputs.xlsx (one sheet per `sheets` entry), and one
    PNG per `figures` entry into tests/e2e_output/<model_name>/, recreating
    that directory on each run. Returns the output directory."""
    output_dir = E2E_OUTPUT_ROOT / model_name
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True)

    raw_input.to_csv(output_dir / "input.csv", index=False)

    with pd.ExcelWriter(output_dir / "outputs.xlsx") as writer:
        for sheet_name, df in sheets.items():
            df.to_excel(writer, sheet_name=sheet_name)

    for name, fig in figures.items():
        fig.savefig(output_dir / f"{name}.png", dpi=150, bbox_inches="tight")

    return output_dir
