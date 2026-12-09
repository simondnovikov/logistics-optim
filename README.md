# logistics-optim

Analytic logistics optimization models.

Each model lives under `src/logistics_optim/models/<model_name>/` and follows
the same pattern:

- **Inputs** are validated with a [Pydantic](https://docs.pydantic.dev/) model.
- **Computation** operates on and returns [pandas](https://pandas.pydata.org/)
  `DataFrame`/`Series` objects.
- **Charts** are generated with [matplotlib](https://matplotlib.org/).

## Finding and running a model

`logistics_optim.registry` lists the models, so calling code does not need to
know their names:

```python
from logistics_optim.registry import get_model, list_models

for spec in list_models():
    print(spec.name, "-", spec.title)

spec = get_model("single_base_multi_lru")
params = spec.resolve(raw)                 # raw is a spec.raw_input instance
table = spec.core_table(params)            # has cumulative_cost, expected_backorders
baskets = spec.availability_baskets(table, 40, [0.80, 0.90, 0.95])
figures = {name: plot(table) for name, plot in spec.plots.items()}
```

A `ModelSpec` only points at the model's own classes and functions; each
model's README documents them.

## Raw input as tables

`spec.tabular` converts between a model's raw input and plain `DataFrame`s,
one per sheet (no file I/O — read and write the frames however you like):

- `template_frames()` — an empty frame per sheet with every accepted column.
- `column_docs()` — one row per column: required, default, description, and
  which alternative input path it belongs to.
- `to_frames(raw)` / `from_frames(frames)` — the conversion itself.

A `list` field of the raw input becomes a sheet with one row per element
(Model 2: `items`); the remaining fields are the columns of a single-row
sheet (Model 1: `item`, Model 2: `settings`). Blank cells and missing columns
fall back to the schema defaults. `from_frames` raises `TabularInputError`,
whose `problems` name the sheet, row and column of everything it rejected,
including columns it does not recognise.

## Versioning

Releases are git tags `vX.Y.Z` on `main`, matching `version` in
`pyproject.toml`. The minor version goes up when a model or public function is
added, the patch version for fixes. The package is not on PyPI; install a
tagged version straight from git:

```bash
uv add "logistics-optim @ git+https://github.com/simondnovikov/logistics-optim@<tag>"
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```
