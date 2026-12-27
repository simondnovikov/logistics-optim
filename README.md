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

spec = get_model("single_site_multi_lru")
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

The `items` sheet of every model but Model 7 has a column
`start_at_pipeline_mean`, off when blank. On for an item, the table starts
from a stock of it, at every place that holds it, of the mean number of units
in that place's pipeline, rounded down, instead of from the existing quantity or
none. That stock is bought, and solutions with less are not in the table.
Where the first row already meets an availability target, less stock may meet
it too, so a caller looking up targets computes the table again without the
option:

```python
from logistics_optim.pipeline_start import restart_below_start

targets = [0.80, 0.90, 0.95]
if (restart := restart_below_start(params, table, targets)) is not None:
    params_without, warning = restart      # params with the option off on every item
    try:
        again = spec.precompute(raw, params_without)
        table = spec.core_table(params_without)
    except ValueError:
        pass                               # refused without that stock: keep the table there is
    else:
        params, before = params_without, [*again, warning]
        after = spec.postcheck(params, table)
baskets = spec.availability_baskets(table, targets)
```

Model 8 can refuse the input without the option although it computed the one
with it: with less stock an item can have more backorders than the aircraft
have slots. The caller then keeps the table it has.

It returns `None` where nothing was bought for the start, since the table
without the option is the same, where no target is met by the first row, and
for Model 7. A target met only further down can still cost less without the
option, wherever the cheapest solution that reaches it holds less than the
start at some place. That can happen in any model of several places or items,
and does on some of the package's own examples, most of all where the first
row falls just short of a target. Nothing reports it for a given table: to
know that a basket is the cheapest the model finds, look it up in the table
without the option.

Model 7 does not have the option: it computes every design of its box whatever
the start, and a start at more spares would leave out the designs with fewer
spares and more channels.

A `ModelSpec` only points at the model's own classes and functions; each
model's README documents them.

`work(params, *, raised_precision=False)` is a quick upper bound on how many
elementary steps computing the core table takes, in one unit for every
model: a row of Model 1's recursion in double precision. Each model counts
what its computation can at most do and weighs each count by a constant
measured on one machine. Models 1 to 4 and 6 to 10 count from the input alone,
in closed form. Model 5 may compute the first two of its three steps, as its
`table_rows` does, and only where a bound on them is at most 2,000,000
units, about 5 seconds at 2.5 microseconds a unit (as long as those two steps
of the run, which can be most of it); it then raises where `table_rows`
raises. Model 11 runs Model 5's `work` and `table_rows` for each of its
families, so its `work` does the same for each (about 0.05 seconds on its
example in version 0.28.4, under half the run with its checks). There (`tests/test_work.py` checks it, with random inputs and
inputs built to be slow) runs took up to about 4 microseconds per unit, a
unit taking about 2.5; the test allows 7; so a caller can bound
the run time of any model by bounding `work`. How far above a run the
bound is depends on the model. Measured for version 0.28.4 (Model 1
for 0.28.2, Model 10 for 0.30.1, where Models 3 and 6 were measured again and
stay within their ranges) on the timing
inputs of `tests/test_work.py`, the bound at 2.5 microseconds a unit over
the run (which took at most about that a unit on the machine used), it is about
1.3 to 120 times for Model 1 (the most for tables in doubles, counted at
half a unit a stock level whatever it costs: rows far past the mean, which
are zeros, a fleet that reaches a huge mean; about 1.3 to 2 in decimals),
about 1 to 21 times for Model 2, about 4 to 55 times for Model 3 (the
most with many sites), about 5 to 10 times for Model 4, and 61 on an input
whose steps run far past the SRUs' pipelines, where the bound counts a step
for every spare the cap buys; for Model 5 about 5 to 86 times (the most
with many sites, whose rows share most of the availability's joins, where
the bound counts every row's in full) where its
`work` computes those two steps (4% to 54% of the run), and about 1,200 and
2,400 times on the two inputs where it does not (it then counts every
point Step 2 could reach, of which few are efficient); about 4 to 140 times for Model 6
(the most with many sites, and as much where its loop over the depot stocks
stops early, since the bound counts every one), and, their checks included,
about 5 to 110 times for Model 10 (up to 85 on its example, and the most where
that starts at the pipelines' means, again as the loops stop early) and 8 to
110 times for Model 11 (the most on ten families; since version 0.30.2, which
leaves out depot stocks that can give no row, its runs are 11 to 14% shorter,
measured on its example with the sites split into 40 to 160, and the bound is
as it was). With hundreds to a million
spares already owned at a place, measured for version 0.29.0, it is within the same
range for Model 2, about 1.4 to 2 times
for Model 10 and 2 to 15 times for Model 11 at raised precision, and in
doubles about 16 to 180 and 26 to 230 times: the rows below the existing quantity
are counted in full, and most are zeros, far past the pipelines. Measured for
version 0.26.0, on a machine where a unit took
about 1 to 1.5 microseconds (so these ratios are about twice what they
would be at 2.5 microseconds a unit), it is about 2.3 to 6.2 times for
Model 7 (at raised precision without spares, averages of 10 runs for
version 0.29.0, at 2.5 microseconds a unit: about 0.59 to 0.80 with as many
site channels as systems, 100 to 400 of each, and about 0.79 to 0.91 at
1,000 systems with 100 to 150 site channels), about 1.5 to 16 times for
Model 8 (the most with few slots empty on many product variants at raised precision)
and about 2 to 12 times for Model 9.
It is `inf` for an input too
large to count in a float, never NaN.

Model 8's `work` bounds its `precompute` and `postcheck` as well as its
core table: they compute the items' tables again, run Model 1's
`postcheck` on each and compute every application's use factor and
slots, and the three together took up to about 3.2 microseconds a unit
(at raised precision on 1,000 applications at 1 level),
inputs of thousands of applications at few stock levels included. It
counts at raised precision whenever the run is computed there, asked or
not (`runs_in_decimal`), and there each term's Decimal logarithms (the
availability is carried in logarithms), up to about 280 microseconds a
term. The `work` of Models 10 and 11 bounds their checks too, since their
`postcheck` computes every LRU's curve again. The other models' checks are
not counted.

Every model records what it decides and finds, as `logistics_optim.checks.Check`s
(stage, item, finding, decision, level):

- `precompute(raw, params)` inspects the input before anything is computed
  and decides how to compute it, for example in more digits where a number
  is beyond the range of a double. An input the model cannot be computed for at all
  makes it, and `core_table`, raise `ValueError` before computing anything.
- `postcheck(params, table)` inspects the computed table for values outside
  their valid range. A finding is a warning that says what would remove it;
  `suggests_raised_precision` marks the ones that computing the same model
  with `raised_precision=True` (accepted by `core_table`, `precompute` and
  `postcheck`) removes.

Whoever shows a table should show the `warning`-level checks with it.
`checks_frame(checks)` turns the record into a `DataFrame`.

## What the models share

A model that extends another calls the other's functions rather than
repeating them (Model 3 runs Model 2's allocation over Model 1's tables,
Model 10 runs Model 3 for each LRU and Model 11 Model 5 for each LRU with
its SRUs), and its README says which. What several models need alike, and none owns, is
in the package itself:

- `logistics_optim.precision` — the decimal arithmetic of raised precision,
  which pipelines cannot be computed, and the checks that record the
  arithmetic (`check_pipelines_computable`, `pipeline_precision_checks`,
  `rounding_checks`), and a sum rounded once (`rounded_sum`);
- `logistics_optim.availability` — the availability formulas and their
  checks (below);
- `logistics_optim.poisson` and `logistics_optim.negative_binomial` — a
  pipeline's probabilities as logarithms, in doubles (`log_poisson`,
  `log_negative_binomial`, and `log_poissons`, `log_negative_binomials` for
  several pipelines at the same levels) and in decimals (`decimal_log_poisson`,
  `decimal_log_negative_binomial`), and continued past a table
  (`poisson_probabilities_beyond`, `decimal_probabilities_beyond`). The
  negative binomial is given by its mean and its excess, the
  variance-to-mean ratio less 1, and an excess of 0 is the Poisson;
- `logistics_optim.tails` — a pipeline's backorder probability, expected
  backorders and their variance at every stock level from their
  definitions, summed from its probabilities, in doubles
  (`poisson_backorder_moments`, `negative_binomial_backorder_moments`,
  `backorder_moments` for any distribution), the first two of many
  pipelines computed together, each with the values it has alone
  (`pipeline_backorders`, and `grouped_backorders` for a loop's pipelines,
  a bounded number of rows at a time), the share of systems up from
  them (`share_up`) and the logarithm of P(X <= s) (`log_at_most`);
- `logistics_optim.pipeline_start` — starting a table at the pipelines'
  means, `start_at_pipeline_mean`: the stocks to start from, within the
  input's limits (`ItemStart`, `starting_stocks`, a `PipelineStart`; or
  `no_start`; and `items_start` for many items at one site, as in Models 2
  and 8), the checks that record them (`start_checks`), their cost in
  the table (`pay_for_start`, `after_start` for a model of one item, and
  `items_after_start` for the input after `items_start`),
  the input with the option off (`without_start`), and the input to compute
  again when the first row meets a target (`restart_below_start`, above);
- `logistics_optim.input_paths` — alternative ways of giving one quantity;
- `logistics_optim.names` — names that must differ, or that the results
  reserve, a word in any case (`in_any_case`), prices against the cost cap,
  and the cost cap's default (`default_cost_cap`), refused where it is not a
  finite number;
- `logistics_optim.units` — time units to days.

## Availability

A model's availability is the expected fraction of systems that are up:
not waiting for any part. Every model's core table has it as an
`availability` column, computed by the model's own formula, when the
input gives `number_of_systems` (Models 7 and 9 require it). Without a fleet size there is no
availability, and the column is left out rather than filled with NaN, so
that a NaN in it always means what Model 2's does (below).
`availability_baskets(table, targets)` reads the column: for each target,
the first row, in order of cost, whose availability is at least the
target, with that availability as `achieved_availability`. It raises
`ValueError` for a table without the column, or when no row reaches a
target. The row it finds is the cheapest among the table's rows, which
are what the model's own algorithm computed: in Model 2 those are the
steps of an allocation by total expected backorders, not every stock.

- **Models 1, 3, 4 and 5** have one LRU installed once on every system (at
  a `quantity_per_system` of 1; for more, see below), so
  every backorder is an empty slot on a system of its own, and at most the
  N = `number_of_systems` systems are down. The column is the expected
  share of systems up, `1 - E[min(B, N)] / N`, for the backorders B of the
  pipeline distribution the model already computes
  (`logistics_optim.availability.share_up_availability`). In Models 3 and
  5 B is the sites' backorders added up and N the whole fleet; in Models 4
  and 5 an SRU or depot backorder delays resupply and holds down no system
  of its own. The column is in [0, 1] on every row and never below
  `1 - expected_backorders / number_of_systems`, which counts every
  backorder as a system down; `expected_backorders` itself is unchanged.
  - Models 1 and 4 have one pipeline per row:
    `E[min(B(s), N)] = EBO(s) - EBO(s + N)`. In doubles
    (`logistics_optim.tails.share_up`) the levels N above the table's rows
    are summed from their own definitions, whatever lies between, so
    neither time nor memory grows with N. At raised precision the table's
    recursion is continued N stock levels past its last row, keeping only
    the values read (`expected_backorders_beyond`,
    `systems_down_from_backorders`), so its time grows with N and its memory
    does not.
  - Models 3 and 5 have one pipeline per site and one fleet. With several
    sites the total's distribution is the convolution of the sites' backorder distributions
    (`logistics_optim.availability.fleet_systems`; at raised precision
    `decimal_fleet_systems_down`): each site's from the distribution the model
    takes for its pipeline at the row's depot stock (Poisson, or negative
    binomial under Model 3's VARI-METRIC). The approximation gives each
    site's distribution and says nothing of their joint one; the share of
    systems up needs the joint one, and the source does not define it.
    Taking the sites as independent is this package's own assumption, not
    the approximation's. Through the depot's backorders the sites'
    backorders rise together. For two sites whose joint distribution is
    positively quadrant dependent, joining the same marginals
    independently understates the total's spread, and with it
    `E[(B - N)+]`, so the column understates the share of systems up
    compared with those marginals joined as they really are; three sites
    or more need a stronger notion of dependence for the same conclusion.
    In an exact two-site check (a Poisson depot pipeline, its backorders
    split binomially between the sites, independent Poisson transit;
    25,740 of the model's efficient-curve rows with at most 12 spares,
    over fleets of 1, 2, 3, 6 and 12) the exact marginals joined
    independently never gave a higher share than the exact joint.
    The direction is relative to the model's own marginals only, which are
    approximate in their mean and in their shape, so the column is not a
    bound on the true share and can lie on either side of it. One example
    from that check, under VARI-METRIC: demand rates 0.05 and 3, a repair
    time of 1, site-to-depot time 1, depot-to-site time 0, a fleet of 3,
    stock 5 at the depot, 0 and 1 at the sites: the column is 0.744, the
    exact share 0.718. On those rows the column ran from about 0.19 below
    the exact share to about 0.03 above it under VARI-METRIC, and from
    about 0.17 below to 0.08 above under METRIC. All four extremes are at
    no depot-to-site time, and all but VARI-METRIC's upper one (the example
    above, at a fleet of 3) at a fleet of 1. The
    convolution is cut at N - 1, which leaves those entries exact. In
    doubles the systems down, `sum_k k P(B = k) + N P(B >= N)`, and the
    share up, `sum_k (1 - k / N) P(B = k)`, are each a sum of positive terms
    from the pipelines' definitions, and the smaller of the two gives the
    column, so it is always in [0, 1]. The sites' tables are computed again
    for each depot stock in the result and up to N levels past their last
    row, keeping values, not table rows. With one site this is `EBO(s) -
    EBO(s + N)`, as in Models 1 and 4, and nothing grows with N in doubles
    (Model 3 with one site and a fleet of 4 million: 0.3 s). With several, each site's probabilities are kept for k up to
    its largest stock + N - 1 for the convolution, a value per level, and
    each join of two sites, or groups of them, is up to N x N products. In
    doubles the sites are joined in pairs, the pairs in pairs, and so on,
    and a row of the result takes from the row before it, at the same depot
    stock (in Model 5 the same expected backorders at the depot), every join
    the two have alike: a row that differs from it at one site takes about
    log2 of the number of sites, and one that differs at every site one join
    fewer than the sites, which is what `work` counts for each row and what
    each row takes at raised precision. The products bound N through `work`
    long before the values held matter (no more than two rows' joins are
    held at once); at raised precision every product is a `Decimal`'s, which is
    much slower than in doubles (Model 3's example with a fleet of 400:
    0.2 s in doubles, 7 s at raised precision).
  - A backorder at one site may hold down a system based elsewhere in this
    count: the sites' own fleet sizes are not kept after `resolve()`. With
    a fleet per site the systems down would be the sites' own
    `min(B_j, N_j)` added up, at most this total's `min(B, N)`, so the share
    of systems up per site would be at least this column.
  - `postcheck` warns where the column is outside [0, 1] or below
    `1 - expected_backorders / number_of_systems` by more than 64 units in
    the last place of 1: rounding residue, as for the model's other
    columns.
- **Model 6** has only the expected backorders under lateral supply, an
  interpolation between two bounds, and no distribution of them, so its
  column is `1 - expected_backorders / number_of_systems`
  (`logistics_optim.availability.single_lru_availability`), counting every
  backorder as a system down.
  - That is the share of systems up only when the backorders B never
    exceed the systems N. Both bounds' pipelines have no limit on the
    units in them, so B can exceed N at every stock level, and the column
    is below the share of systems up, `1 - E[min(B, N)] / N`, on every row,
    by less as N grows relative to the pipeline (in Model 1 at
    `lambda * T = 3`, N = 2: -0.50 against 0.124 with no stock). The
    source interpolates expected backorders only; carrying its
    interpolation over to the systems down would be a formula of this
    package's, not the source's.
  - Where the column is below zero, `postcheck` adds a `warning`
    (`below_zero_checks`); elsewhere the gap is not warned about.
- **Model 2** has several LRUs on every system, and two backorders on the
  same system hold down one system, so `1 - expected_backorders /
  number_of_systems` would understate the systems up. Its availability is
  the Aircraft Availability Model's (O'Malley, T. J., *The Aircraft
  Availability Model: Conceptual Framework and Mathematics*, LMI, 1983,
  DTIC ADA132927, equations (2.1) and (2.5); Sherbrooke's form):
  `prod_j (1 - EBO_j(s_j) / (N * Z_j)) ** Z_j` over the items j, with
  `N = number_of_systems` and `Z_j = 1`, one unit of every item on every
  system whatever the items' `quantity_per_system` (see below;
  `logistics_optim.availability.aircraft_availability` takes other `Z_j`
  too). The product is carried as a sum of logarithms,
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
- **Model 10** has several LRUs on every system, as Model 2, each at a depot
  and several sites, as Model 3. Its availability is Model 2's product, each
  LRU's expected backorders being those of its sites added up and N the
  whole fleet. It spreads an LRU's backorders over every system of the fleet,
  not over those of the site that waits, and is blank, with Model 2's
  warning, where an LRU's expected backorders exceed the fleet. With one LRU
  it would not be Model 3's column, which counts the systems down from the
  backorders' distribution. The allocation does not use it, as in Model 2.
- **Model 11** is Model 10 with each LRU's SRUs, as in Model 5: its
  availability is the same product, each LRU's expected backorders being
  those of its sites added up, with its SRUs' backorders in them only
  through the delay they add at the depot, and N the whole fleet. It is
  blank, with Model 2's warning, where an LRU's expected backorders exceed
  the fleet, and with one LRU it would not be Model 5's column.
- **Model 7** needs `number_of_systems` to compute anything, so its table
  always has the column. It is `1 - expected_backorders / number_of_systems`,
  as in Model 6, and there it is exactly the expected share of systems operating:
  the fleet is finite, so the backorders never exceed the systems.
- **A `quantity_per_system` above 1** (Models 1 to 7, 10 and 11, on `items`:
  units of the LRU on each system). Their rate columns give the item's removals
  as the workshop receives them, all installed units together, so the
  quantity enters no rate. Models 1 to 6, 10 and 11 take the units as one
  pooled item and keep their formulas above, which take every missing unit of
  an item to hold down a system of its own, so their column is not the share of
  systems with all their units installed; `precompute` warns
  (`logistics_optim.availability.pooled_units_checks`). Model 7 needs no
  warning: a system that is down does not fail, so it is never missing two
  units, and its column stays exact. Models 8 and 9 read their `mtbr_hours` and
  `removals_per_1000_hours` (Model 8 also `mtbr_calendar_time`) per installed
  unit, as their sources define them, so where a part has more than one unit
  per system (`quantity_per_system` above 1) the same column means a different
  rate to them.
- **Model 8** is the Aircraft Availability Model itself: its availability
  is the same product as Model 2's, carried in logarithms
  (`logistics_optim.availability.log_component_availability`,
  of which `log_aircraft_availability` is the case of every item on every
  system), over product variants, quantities per aircraft and application shares,
  and its shopping list buys by that availability per dollar, so a
  target's basket is the cheapest of the list's steps reaching it. Its
  fleet is the product variants' aircraft, always given, so its table always has
  the column. Where an item's backorders at the stock it starts from exceed its
  installed units, the model is refused rather than given NaN.
- **Model 9** has several LRUs on every system and, as its source
  (Slay et al. 1996) assumes, full cannibalization: parts are moved so
  that the systems down are the most that any one item holds down, an
  item with Z_j units per system holding down `ceil(B_j / Z_j)`. Its
  availability is the source's, `1 - ENMCS / number_of_systems` on the
  evaluation day, where ENMCS, the expected number of systems down, sums
  the probability of more than D systems down over D = 0 to N, that
  probability being one minus the product over the items of
  Pr(B_j <= D Z_j) (Section 4.1, equations 4-2 to 4-8, and eq. 4-13).
  `number_of_systems` is required, so the column is always there.
  - The items' pipelines are taken as independent, as in Model 2, but
    with cannibalization; without it the same backorders hold down more
    systems.
  - The sum counts the probability of more than N systems down, so where
    the items' backorders are likely to exceed what N systems hold,
    ENMCS exceeds N and the column falls below 0 (down to `-1 /
    number_of_systems`); `postcheck` warns there.
  - The shopping list's steps are the source's greedy heuristic on this
    measure (Section 4.2.2), so a target's basket is the first step
    reaching it; a step can lower availability, which `postcheck` also
    warns about.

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

A `list` field of the raw input becomes a sheet with one row per element (Model
2: `items`; Models 3 and 6: `items`, `sites`; Model 10: `items`, `sites`,
`demand_rates`, `site_stocks`; Model 11: `items`, `sites`, `demand_rates`,
`site_stocks`, `srus`; Model 4: `items`, `srus`; Model 5: `items`, `sites`,
`srus`; Model 8: `items`, `product_variants`, `applications`; Model 9: `items`,
`operating_program`); the remaining fields are the columns of a single-row
sheet (Models 1 and 7: `items`, Models 2 to 6 and 8 to 11: `settings`). A sheet
that lists the same kind of thing has the same name in every model, so one set
of tables can be offered to all of them. Blank cells and missing columns fall
back to the schema defaults; sheet and column names are matched ignoring case
and surrounding spaces, and two of a model's sheets or columns whose names then
match are rejected, not chosen between; a text column such as `item_name`
accepts a cell typed as a number. `from_frames` raises `TabularInputError`,
whose `problems` name the sheet, row, column and kind of everything it
rejected, including columns it does not recognise, and the new name of a sheet
or column that was renamed (below, "Versioning"). `row` is the 0-based
position in the frame, and `str(problem)` counts rows from 1 — in a spreadsheet
with a header row, add one more to get the row number shown there.

Where a quantity can be supplied in more than one way, the raw input class
lists the ways in `INPUT_PATHS` and validates with
`logistics_optim.input_paths.check_input_paths`: at least one way must be
complete, and the fields of an incomplete one are ignored. When several are
complete, the first in `INPUT_PATHS` order is used, and the model's
precompute records which one, with a warning for each other complete way
that gives a value more than 1% away or that cannot be computed.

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
not (a `settings` sheet holding Model 3's transit times can still run
Model 2); a column that no model reads is reported as `unknown_column`, as
it is most likely a typo. To read such tables for one model, use
`read_frames(spec, frames)` from `logistics_optim.eligibility` rather than
`spec.tabular.from_frames(frames)`, which rejects every column the model
does not read: a model that `check_eligibility` says can run is one whose
`read_frames` succeeds. `own_columns(spec, frames)` gives the tables it
reads.

An LRU's repair time is two columns of `items`, since it covers something else
in a model with SRUs: Models 4, 5 and 11 read
`repair_turnaround_time_sru_in_stock`, without the wait for a spare SRU, which
they add, and Models 1, 2, 3, 6, 8 and 10 `repair_turnaround_time`. Tables for
models of both kinds have both columns. In Models 1, 2 and 8 the second runs
from the removal of a unit to its return to the shelf; in Models 3, 6 and 10,
which add the transit, from its arrival at the depot's workshop.

Each `missing` entry names what is absent and every alternative way to supply
it: for a demand rate with only the operating hours given, `alternatives` is
`(("demand_rate",), ("mtbr_hours", "number_of_systems"), ("mtbr_calendar_time",
"number_of_systems"), ("removals_per_1000_hours", "number_of_systems"))` —
add the columns of any one of them. A way that contains all the columns
of another is not offered, since the shorter one alone completes a path.

## Versioning

Releases are git tags `vX.Y.Z` on `main`, matching `version` in
`pyproject.toml`. The minor version goes up when a model or public function is
added or a name changes, the patch version for fixes. The package is not on PyPI; install a
tagged version straight from git:

```bash
uv add "logistics-optim @ git+https://github.com/simondnovikov/logistics-optim@<tag>"
```

**Version 0.33.0 renamed** *base* to *site*, everywhere: the sheets, columns,
packages, classes, functions and variables, and the results. The model of a
time-varying program also has *operating* for *flying* in its name and speaks of
*routine* and *peak* operation. No value changed.

| Where | Old name | New name |
|---|---|---|
| the sheets | `bases`, `base_stocks` | `sites`, `site_stocks` |
| `sites`, `demand_rates`, `site_stocks` | `base_name` | `site_name` |
| `settings` | `transit_time_base_to_depot`, `transit_time_base_to_depot_unit` | `transit_time_site_to_depot`, `transit_time_site_to_depot_unit` |
| `settings` | `transit_time_depot_to_base`, `transit_time_depot_to_base_unit` | `transit_time_depot_to_site`, `transit_time_depot_to_site_unit` |
| `items` of Model 9 | `base_repair_turnaround_time`, `base_repair_turnaround_time_unit` | `site_repair_turnaround_time`, `site_repair_turnaround_time_unit` |
| `items` of Model 7 | `base_mean_repair_time`, `base_mean_repair_time_unit` | `site_mean_repair_time`, `site_mean_repair_time_unit` |
| `items` of Model 7 | `max_base_channels`, `base_channel_cost` | `max_site_channels`, `site_channel_cost` |
| `items` of Model 7 | `share_to_base_repair`, `share_base_repair_to_depot` | `share_to_site_repair`, `share_site_repair_to_depot` |
| Model 7's results | `base_channels` | `site_channels` |
| Model 5's results | `base_distribution` | `site_distribution` |

The packages under `logistics_optim.models`, which are the models' names in the
registry and those of their example workbooks:

| Model | Old name | New name |
|---|---|---|
| 1 | `single_base_single_lru` | `single_site_single_lru` |
| 2 | `single_base_multi_lru` | `single_site_multi_lru` |
| 3 | `depot_multi_base_single_lru` | `depot_multi_site_single_lru` |
| 4 | `single_base_single_lru_multi_sru` | `single_site_single_lru_multi_sru` |
| 5 | `depot_multi_base_single_lru_multi_sru` | `depot_multi_site_single_lru_multi_sru` |
| 6 | `depot_multi_base_single_lru_lateral` | `depot_multi_site_single_lru_lateral` |
| 8 | `single_base_multi_lru_aircraft_availability` | `single_site_multi_lru_aircraft_availability` |
| 9 | `depot_single_base_multi_lru_flying_program` | `depot_single_site_multi_lru_operating_program` |
| 10 | `depot_multi_base_multi_lru` | `depot_multi_site_multi_lru` |
| 11 | `depot_multi_base_multi_lru_multi_sru` | `depot_multi_site_multi_lru_multi_sru` |

In Python also:

| Where | Old name | New name |
|---|---|---|
| the inputs of Models 1, 2 and 4 | `SingleBase...Input`, `SingleBase...RawInput` | `SingleSite...Input`, `SingleSite...RawInput` |
| the inputs of Models 3, 5, 6, 10 and 11 | `DepotMultiBase...Input`, `DepotMultiBase...RawInput` | `DepotMultiSite...Input`, `DepotMultiSite...RawInput` |
| the inputs of Model 9 | `DepotSingleBaseMultiLRUFlyingProgram...` | `DepotSingleSiteMultiLRUOperatingProgram...` |
| Models 3 and 5; Models 3, 5 and 10 | `Base`; `BaseRawInput` | `Site`; `SiteRawInput` |
| Model 10 | `BaseStock`, `BaseStockRawInput` | `SiteStock`, `SiteStockRawInput` |
| Model 10 | `stock_at_bases()`, `check_base_stocks()`, `base_stocks_by_item()`, `base_stock_errors()` | `stock_at_sites()`, `check_site_stocks()`, `site_stocks_by_item()`, `site_stock_errors()` |
| Model 3 | `base_pipelines()`, `base_pipeline_bounds()`, `distinct_bases()`, `least_base_backorders()` | `site_pipelines()`, `site_pipeline_bounds()`, `distinct_sites()`, `least_site_backorders()` |
| Models 3 and 5; Model 9 | `base_tables()`; `base_table()` | `site_tables()`; `site_table()` |
| Model 5 | `base_curve()`, `base_distribution()`, `base_spares_within()` | `site_curve()`, `site_distribution()`, `site_spares_within()` |
| Model 6 | `average_base_demand()` | `average_site_demand()` |
| the columns of Model 3's allocation; of Model 9's `item_table()` | `base_purchased`; `base_stock_level` | `site_purchased`; `site_stock_level` |
| the keys of Model 9's `pipeline_means()` | `base_repair` | `site_repair` |
| constants | `BASE_...`, `..._BASE_...`, `NUMBER_OF_BASES` | `SITE_...`, `..._SITE_...`, `NUMBER_OF_SITES` |
| arguments and fields | `bases`, `base_stock`, `base_stocks`, ... | `sites`, `site_stock`, `site_stocks`, ... |
| error kinds | `repeated_base_name`, `reserved_base_name`, `sru_named_as_base` | `repeated_site_name`, `reserved_site_name`, `sru_named_as_site` |
| error kinds | `repeated_base_stock`, `unknown_base_stocks_name` | `repeated_site_stock`, `unknown_site_stocks_name` |

Model 8's example has the same numbers under other names: its items
`seat_sequencer` and `ecm_pod` are `cargo_door_actuator` and `satcom_terminal`,
and its product variants `single_seat` and `two_seat` are `passenger` and
`freighter`.

**Version 0.32.0 renamed** these sheets and columns, and the fields, functions
and variables called after them. No value changed. A new name with *base* in it has
changed again since: version 0.33.0 (above) has *site* there.

| Where | Old name | New name |
|---|---|---|
| `items` of Models 1, 2, 3, 6, 8 and 10; `srus` | `mean_repair_time`, `mean_repair_time_unit` | `repair_turnaround_time`, `repair_turnaround_time_unit` |
| `items` of Models 4, 5 and 11 | `mean_repair_time`, `mean_repair_time_unit` | `repair_turnaround_time_sru_in_stock`, `repair_turnaround_time_sru_in_stock_unit` |
| `items` of Model 9 | `base_repair_time`, `base_repair_time_unit` | `base_repair_turnaround_time`, `base_repair_turnaround_time_unit` |
| `items` of Model 9 | `depot_repair_time`, `depot_repair_time_unit` | `depot_repair_and_transit_time`, `depot_repair_and_transit_time_unit` |
| `items` of Model 9 | `order_and_ship_time`, `order_and_ship_time_unit` | `order_and_shipping_time`, `order_and_shipping_time_unit` |
| `items` of Model 9 | `nrts_share` | `depot_repair_share` |
| `settings` | `transport_time_base_to_depot`, `transport_time_base_to_depot_unit` | `transit_time_base_to_depot`, `transit_time_base_to_depot_unit` |
| `settings` | `transport_time_depot_to_base`, `transport_time_depot_to_base_unit` | `transit_time_depot_to_base`, `transit_time_depot_to_base_unit` |
| `settings` | `lateral_supply_time`, `lateral_supply_time_unit` | `lateral_transit_time`, `lateral_transit_time_unit` |
| `items`, `bases`, `srus`, `demand_rates` | `arrival_rate`, `arrival_rate_time_unit` | `demand_rate`, `demand_rate_time_unit` |
| the sheet | `arrivals` | `demand_rates` |
| `srus` | `share_of_lru_failures` | `share_of_lru_removals` |

`mean_repair_time` has two new names because it had two meanings: in a model
with SRUs an LRU's repair time leaves out the wait for a spare SRU, which the
model adds, and in the others it leaves out no wait at the workshop.
`base_mean_repair_time` and `depot_mean_repair_time` of Model 7 keep their
names: they are one unit's time in one repair channel.

In Python also:

| Where | Old name | New name |
|---|---|---|
| Model 10's `raw_schema` | `ArrivalRawInput`, `Arrivals` | `DemandRateRawInput`, `DemandRates` |
| Models 10 and 11 | `arrivals_by_item()`, `arrival_errors()`, `arrival_rate_at()`, `lru_arrival_rates()` | `demand_rates_by_item()`, `demand_rate_errors()`, `demand_rate_at()`, `lru_demand_rates()` |
| `input_paths` | `arrival_rate_path_checks()` | `demand_rate_path_checks()` |
| Models 1 and 8 | `arrival_rate_from_path()` | `demand_rate_from_path()` |
| Model 1 | `arrival_rate_columns()`, `ARRIVAL_RATE_FIELDS` | `demand_rate_columns()`, `DEMAND_RATE_FIELDS` |
| Model 3 | `depot_arrival_rate()` | `depot_demand_rate()` |
| Models 4 and 5 | `lru_arrival_rate()` | `lru_demand_rate()` |
| Model 4 | `sru_arrival_rates()`, `gives_arrival_rate()`, `arrival_rate_per_day()` | `sru_demand_rates()`, `gives_demand_rate()`, `demand_rate_per_day()` |
| Model 6 | `order_and_ship_time()`, `ORDER_AND_SHIP_TIME` | `order_and_shipping_time()`, `ORDER_AND_SHIPPING_TIME` |
| Model 6 | `depot_repair_time()`, `DEPOT_REPAIR_TIME` | `depot_repair_and_transit_time()`, `DEPOT_REPAIR_AND_TRANSIT_TIME` |
| Model 6 | `LATERAL_SUPPLY_TIME` | `LATERAL_TRANSIT_TIME` |
| Model 7's final input; its function | `failure_rate`; `failure_rate()` | `demand_rate_per_system`; `demand_rate_per_system()` |
| Model 9's final input; its function | `failures_per_operating_hour`; `failures_from_path()` | `removals_per_operating_hour`; `removals_from_path()` |
| the keys of Model 9's `pipeline_means()` | `order_and_ship` | `order_and_shipping` |
| error kinds | `unknown_arrivals_name`, `repeated_arrival` | `unknown_demand_rates_name`, `repeated_demand_rate` |
| error kinds | `uncovered_arrival_rate`, `missing_lru_arrival_rate` | `uncovered_demand_rate`, `missing_lru_demand_rate` |

**Version 0.31.0 renamed** these sheets and columns, and the fields, functions
and variables called after them. No value changed. A sheet with *base* in its name
has changed since: version 0.33.0 (above) has *site* there.

| Where | Old name | New name |
|---|---|---|
| `items`, `srus`, `bases`; results | `unit_cost` | `unit_price` |
| `settings` | `depot_unit_cost` | `depot_unit_price` |
| `items`, `bases`, `product_variants` | `utilization_per_system` | `operating_hours_per_system` |
| `items`, `bases`, `product_variants` | `utilization_time_unit` | `operating_hours_time_unit` |
| the sheet | `flying_program` | `operating_program` |
| `operating_program` | `flying_hours_per_day` | `operating_hours_per_day` |
| the sheet | `subtypes` | `product_variants` |
| `product_variants`, `applications` | `subtype_name` | `product_variant_name` |
| `applications` | `qpa` | `quantity_per_system` |
| `items`, `srus`, `base_stocks` | `stock_on_hand` | `existing_quantity` |
| `items` | `depot_stock_on_hand` | `depot_existing_quantity` |
| results | `shortage_prob` | `backorder_prob` |
| results | `no_shortage_prob` | `no_backorder_prob` |
| Model 9's results | `depot_stock_<item>` | `stock_level_<item>_depot` |

In Python, `Subtype`, `FlyingPeriod` and their raw inputs are `ProductVariant`
and `OperatingPeriod`, `flying_hours()` is `operating_hours()`, and
`failures_per_flying_hour`, `demand_per_flying_hour` and `per_flying_hour()` end
in `operating_hour`. The error kind `partial_utilization` is
`partial_operating_hours`, and `repeated_subtype_name` is
`repeated_product_variant_name`.

A workbook with an old name is refused, by `from_frames` and `read_frames`, and
the message says today's (for `mean_repair_time` on `items` that of the
model, and both for Models 7 and 9, which read neither): an old column is an
`unknown_column`, an old sheet of the model a `retired_sheet`. A raw or final
input built in Python is not checked for them: it ignores an old keyword, as it
does any unknown one, and a field with a default then has its default.

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

The whole suite takes several minutes. Before a pull request merges, `uv run
python scripts/model_tests.py` syncs, lints and runs, in parallel on 6
workers, only the tests that its changes since `origin/main` can reach: the
test files that changed or that import a changed file, directly or through
other files. A model built on another imports it, so a change to a model runs
its tests and those of the models built on it. The test files that go over
every registered model (`tests/test_registry.py`, `tests/test_work.py`, ...)
are run too; when nothing changed but files of models and test files, they run
only the cases of those models, which is what `pytest --models=<name>,<name>`
does. A change of nothing but the version runs nothing by itself, and a change
the script cannot place (a dependency in the lock, an example workbook) runs
everything. `--list` says what would be run, and `--all` runs everything.

No Python file has over 500 lines of code (blank lines, comments and
docstrings are not counted) or 50 functions (methods and nested ones are). The
script holds the files that changed to these limits, after the lint and before
any test, and runs no test when one is over. A model's test file that would be
is cut by subject: `tests/test_<model_name>.py` keeps the end-to-end test as
its last, `tests/test_<model_name>_<subject>.py` have the rest, and what
several of them use is in `tests/<model_name>_cases.py`.

The tests that assert a measured time would fail for what other workers do, so
the script runs them after the others, by themselves, in one process. They
have the marker `timed`, and a new test of a measured time needs it too:

```bash
uv run pytest -m timed
```

When a module that is no model's changed, the timed cases of a model run only
if the model imports it, or if their test file, or a test file that it
imports, changed. `uv run pytest` runs every test in one process, the timed
ones among them, and takes longer.
