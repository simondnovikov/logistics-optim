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
table = spec.core_table(params)            # has cumulative_cost, expected_backorders and,
                                           # when params.number_of_systems is given, availability
after = spec.postcheck(params, table)      # what the table shows that its reader has to know
baskets = spec.availability_baskets(table, [0.80, 0.90, 0.95])
figures = {name: plot(table) for name, plot in spec.plots.items()}
```

A `ModelSpec` only points at the model's own classes and functions; each
model's README documents them.

`work(params, raised_precision=False)` is a quick upper bound on how many
elementary steps computing the core table takes, in one unit for every
model: a row of Model 1's recursion in double precision. Each model counts
what its computation can at most do and weighs each count by a constant
measured on one machine. Models 1 to 4 and 6 to 8 count from the input alone,
in closed form. Model 5 may compute the first two of its three steps, as its
`table_rows` does, and only where a bound on them is at most 2,000,000
units, about 5 seconds at 2.5 microseconds a unit (as long as those two steps
of the run, which can be most of it); it then raises where `table_rows`
raises. There (`tests/test_work.py` checks it, with random inputs and
inputs built to be slow) runs took up to about 4 microseconds per unit,
and up to about 4.6 in a separate measurement of Model 5 with many cheap
bases on a loaded machine, a unit taking about 2.5; the test allows 7; so a caller can bound
the run time of any model by bounding `work`. How far above a run the
bound is depends on the model: about 1 to 2 times for Models 1, 3 and 6, up
to about 6 times for Model 2, up to about 15 times for Model 4, about 1
to 4.5 times for Model 7 (0.65 for large fleets with many base channels and few spares), about 1 to
23 times for Model 8 (the most at raised precision), and for
Model 5 about 1.2 to 4 times (0.55 in that separate measurement) where its `work` computes those two steps
(usually taking under a quarter of the run, at worst about all of it),
and up to about 140 times where it does not. It is `inf` for an input too
large to count in a float, never NaN.

Model 8's `work` bounds its `precompute` and `postcheck` as well as its
core table: they compute the items' tables again, run Model 1's
`postcheck` on each and compute every application's use factor and
slots, and the three together took up to about 2.3 microseconds a unit,
inputs of thousands of applications at few stock levels included. It
counts at raised precision whenever the run is computed there, asked or
not (`runs_in_decimal`), and there each term's Decimal logarithms (the
availability is carried in logarithms), up to about 280 microseconds a
term. The other models' checks are not counted.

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

## Availability

A model's availability is the expected fraction of systems that are up:
not waiting for any part. Every model's core table has it as an
`availability` column, computed by the model's own formula, when the
input gives `number_of_systems`. Without a fleet size there is no
availability, and the column is left out rather than filled with NaN, so
that a NaN in it always means what Model 2's does (below).
`availability_baskets(table, targets)` reads the column: for each target,
the first row, in order of cost, whose availability is at least the
target, with that availability as `achieved_availability`. It raises
`ValueError` for a table without the column, or when no row reaches a
target. The row it finds is the cheapest among the table's rows, which
are what the model's own algorithm computed: in Model 2 those are the
steps of an allocation by total expected backorders, not every stock.

- **Models 1, 3, 4, 5 and 6** have one LRU installed once on every system, so
  every backorder is an empty slot on a system of its own, and the column
  is `1 - expected_backorders / number_of_systems`
  (`logistics_optim.availability.single_lru_availability`). In Models 3,
  5 and 6 `expected_backorders` is the bases' backorders added up (in
  Model 6 under lateral supply) and
  `number_of_systems` the whole fleet; in Models 4 and 5 an SRU or depot
  backorder delays resupply and holds down no system of its own.
  - The formula counts every backorder as a system down, so it is the
    share of systems up only when the backorders B never exceed the
    systems N. The pipelines (Poisson or negative binomial) have no limit
    on the units in them, so B can exceed N at every stock level, and the
    column is below the share of systems up in the same pipeline,
    `1 - E[min(B, N)] / N`, on every row. The gap shrinks as N grows
    relative to the pipeline. Model 1 at `lambda * T = 3`, N = 2: -0.50
    against 0.124 with no stock, 0.376 against 0.535 at s = 2; a 70%
    target is found at s = 4, where the share of systems up reaches it at
    s = 3. At `lambda * T = 20`, N = 40 the gap is about 1e-6 with no
    stock.
  - In Models 3, 5 and 6 the limit is per base: a base's backorders hold down
    only that base's systems, so the gap is set by each base's fleet. A base of 2 systems with a pipeline of mean
    3 and no stock, in a fleet of 100 whose other bases have none, gives
    0.970 against 0.982. The bases' own fleet sizes are not kept after
    `resolve()`, so the table cannot show where this happens.
  - The values are kept as the model gives them. Where the column is below
    zero, `postcheck` adds a `warning`; elsewhere the gap is not warned
    about.
- **Model 2** has several LRUs on every system, and two backorders on the
  same system hold down one system, so `1 - expected_backorders /
  number_of_systems` would understate the systems up. Its availability is
  the Aircraft Availability Model's (O'Malley, T. J., *The Aircraft
  Availability Model: Conceptual Framework and Mathematics*, LMI, 1983,
  DTIC ADA132927, equations (2.1) and (2.5); Sherbrooke's form):
  `prod_j (1 - EBO_j(s_j) / (N * Z_j)) ** Z_j` over the items j, with
  `N = number_of_systems` and `Z_j = 1`, one unit of every item on every
  system (`logistics_optim.availability.aircraft_availability`, which
  takes other `Z_j` too). The product is carried as a sum of logarithms,
  `sum_j Z_j * ln(1 - EBO_j / (N * Z_j))` (`log_aircraft_availability`),
  exponentiated once per row.
  - It assumes each item's backorders are spread at random over the
    systems, independently of the other items' (the items' pipelines are
    independent), and that no part is moved from one system to another
    (no cannibalization).
  - The formula comes from O'Malley, not from the source of Model 2. That
    source's allocation minimizes the total expected backorders and is
    unchanged; the column only measures its steps. A target's basket is
    therefore the first step of that allocation reaching it, and an
    allocation by this availability itself (as in the Aircraft
    Availability Model) can reach the same target for less.
  - Where some item's expected backorders exceed `number_of_systems`, the
    formula's factor `1 - EBO_j / N`, the probability that a system has
    that item, would be negative, and a product of two negative factors
    positive. The availability is NaN there, and `postcheck` warns about
    those steps.
- **Model 7** needs `number_of_systems` to compute anything, so its table
  always has the column. It is `1 - expected_backorders / number_of_systems`
  too, and there it is exactly the expected share of systems operating:
  the fleet is finite, so the backorders never exceed the systems.
- **Model 8** is the Aircraft Availability Model itself: its availability
  is the same product, carried in logarithms
  (`logistics_optim.availability.log_component_availability`,
  of which `log_aircraft_availability` is the case of every item on every
  system), over subtypes, quantities per aircraft and application shares,
  and its shopping list buys by that availability per dollar, so a
  target's basket is the cheapest of the list's steps reaching it. Its
  fleet is the subtypes' aircraft, always given, so its table always has
  the column. Where an item's backorders at its stock on hand exceed its
  installed units, the model is refused rather than given NaN.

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
(Model 2: `items`; Models 3 and 6: `items`, `bases`; Model 4: `items`, `srus`;
Model 5: `items`, `bases`, `srus`; Model 8: `items`, `subtypes`,
`applications`); the remaining fields are the columns of
a single-row sheet (Models 1 and 7: `items`, Models 2 to 6 and 8: `settings`). A sheet that lists the same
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
