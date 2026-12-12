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
rows = spec.table_rows(params)             # size of the table, before computing it;
                                           # raised_precision=True for a run at raised precision
work = spec.work(params)                   # at most how many steps computing it takes, before doing so;
                                           # raised_precision=True likewise
before = spec.precompute(raw, params)      # how it will be computed; ValueError if it cannot be
table = spec.core_table(params)            # has cumulative_cost, expected_backorders
after = spec.postcheck(params, table)      # what the table shows that its reader has to know
baskets = spec.availability_baskets(table, 40, [0.80, 0.90, 0.95])
figures = {name: plot(table) for name, plot in spec.plots.items()}
```

A `ModelSpec` only points at the model's own classes and functions; each
model's README documents them.

`work(params, raised_precision=False)` is a quick upper bound on how many
elementary steps computing the core table takes, in one unit for every
model: a row of Model 1's recursion in double precision. Each model counts
what its computation can at most do and weighs each count by a constant
measured on one machine. Models 1 to 4 and 8 count from the input alone, in
closed form. Model 5 may compute the first two of its three steps, as its
`table_rows` does, and only where a bound on them is at most 2,000,000
units, about 5 seconds at 2.5 microseconds a unit (as long as those two steps
of the run, which can be most of it); it then raises where `table_rows`
raises. There (`tests/test_work.py` checks it, with random inputs and
inputs built to be slow) runs took up to about 4 microseconds per unit,
and up to about 4.6 in a separate measurement of Model 5 with many cheap
bases on a loaded machine, a unit taking about 2.5; the test allows 7; so a caller can bound
the run time of any model by bounding `work`. How far above a run the
bound is depends on the model: about 1 to 2 times for Models 1 and 3, up
to about 6 times for Model 2, up to about 15 times for Model 4, about 2 to
18 times for Model 8 (the most at raised precision), and for
Model 5 about 1.2 to 4 times (0.55 in that separate measurement) where its `work` computes those two steps
(usually taking under a quarter of the run, at worst about all of it),
and up to about 140 times where it does not. It is `inf` for an input too
large to count in a float, never NaN.

Every model records what it decides and finds, as `logistics_optim.checks.Check`s
(stage, item, finding, decision, level):

- `precompute(raw, params)` inspects the input before anything is computed
  and decides how to compute it, for example in more digits where double
  precision would fail. An input the model cannot be computed for at all
  makes it, and `core_table`, raise `ValueError` before computing anything.
- `postcheck(params, table)` inspects the computed table for values outside
  their valid range. A finding is a warning that says what would remove it;
  `suggests_raised_precision` marks the ones that computing the same model
  with `raised_precision=True` (accepted by `core_table`, `precompute` and
  `postcheck`) removes.

Whoever shows a table should show the `warning`-level checks with it.
`checks_frame(checks)` turns the record into a `DataFrame`.

## Filling in a workbook by hand

`examples/` holds one filled-in workbook per model
(`examples/<model_name>.xlsx`): the model's sheets with a valid input, and
a `guide` sheet describing every column (required, default, description,
input path). Copy one and replace the values. The same input is
`spec.example`, and `spec.example_frames()` gives the workbook's sheets as
`DataFrame`s. After changing an example or a raw schema, regenerate them
with `uv run python scripts/write_examples.py`; a test fails until they
match.

## Raw input as tables

`spec.tabular` converts between a model's raw input and plain `DataFrame`s,
one per sheet (no file I/O — read and write the frames however you like):

- `template_frames()` — an empty frame per sheet with every accepted column.
- `column_docs()` — one row per column: required, default, description, and
  which alternative input path it belongs to.
- `to_frames(raw)` / `from_frames(frames)` — the conversion itself.

A `list` field of the raw input becomes a sheet with one row per element
(Model 2: `items`; Model 3: `items`, `bases`; Model 4: `items`, `srus`;
Model 5: `items`, `bases`, `srus`; Model 8: `items`, `subtypes`,
`applications`); the remaining fields are the columns of
a single-row sheet (Model 1: `items`, Models 2 to 5 and 8: `settings`). A sheet that lists the same
kind of thing has the same name in every model, so one set of tables can be
offered to all of them. Blank cells and missing columns fall back to the
schema defaults; sheet and column names are matched ignoring case and
surrounding spaces, and two of a model's sheets or columns whose names then
match are rejected, not chosen between; a text column such as `item_name` accepts a cell typed as
a number. `from_frames` raises `TabularInputError`, whose `problems` name the
sheet, row, column and kind of everything it rejected, including columns it
does not recognise. `row` is the 0-based position in the frame, and
`str(problem)` counts rows from 1 — in a spreadsheet with a header row, add
one more to get the row number shown there.

Where a quantity can be supplied in more than one way, the raw input class
lists the ways in `INPUT_PATHS` and validates with
`logistics_optim.input_paths.check_input_paths`: at least one way must be
complete, and the fields of an incomplete one are ignored. When several are
complete, the first in `INPUT_PATHS` order is used, and the model's
precompute records which one, with a warning for each other complete way
that gives a value more than 1% away.

## Which models can run on my data

```python
from logistics_optim.eligibility import check_eligibility

for result in check_eligibility(frames):       # frames: {sheet name: DataFrame}
    print(result.model.name, result.can_run)
    for gap in result.missing:                  # data that would have to be added
        print(gap.sheet, gap.rows, gap.target, gap.alternatives)
    for problem in result.problems:             # invalid values, wrong row count, ...
        print(problem)
```

One set of tables can hold every model's data. A column that another
registered model reads on the same sheet is ignored for a model that does
not (a `settings` sheet holding Model 3's transport times can still run
Model 2); a column that no model reads is reported as `unknown_column`, as
it is most likely a typo. To read such tables for one model, use
`read_frames(spec, frames)` from `logistics_optim.eligibility` rather than
`spec.tabular.from_frames(frames)`, which rejects every column the model
does not read: a model that `check_eligibility` says can run is one whose
`read_frames` succeeds. `own_columns(spec, frames)` gives the tables it
reads.

Each `missing` entry names what is absent and every alternative way to supply
it: for an arrival rate with only a utilization given, `alternatives` is
`(("arrival_rate",), ("mtbr_hours", "number_of_systems"), ("mtbr_calendar_time",
"number_of_systems"), ("removals_per_1000_hours", "number_of_systems"))` —
add the columns of any one of them. A way that would also complete another
path is not offered, since giving two complete paths is refused.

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
