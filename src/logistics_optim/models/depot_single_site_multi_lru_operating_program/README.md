# Model 9: readiness on day T under a time-varying operating program

Several types of repairable item ("LRUs") held at a depot and at one site
whose systems operate a program of daily hours that change from day to day, as
at a peak. Spares are cannibalized: a backorder grounds a system only
when no other grounded system can give up the part. The result is a
shopping list: spares bought one at a time, each with the expected
backorders and the availability at the end of one chosen day, the
evaluation day. Source: Slay et al., *Optimizing Spares Support: The
Aircraft Sustainability Model* (1996), Chapters 2-4 and Appendix B; the
pipeline means are checked against Hillestad and Carrillo, *Models and
Techniques for Recoverable Item Stockage when Demand and the Repair Process
are Nonstationary* (1980). This file documents the code in this directory:
how to use the schemas and what each function computes.

## Final input (`schema.py`)

`DepotSingleSiteMultiLRUOperatingProgramInput`, every time in whole days.
Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `items` | list of at least one `LRUItem`, names unique | The items (below). |
| `operating_program` | list of at least one `OperatingPeriod` | From `from_day` (int, at least 0) until the next period's first day, the whole fleet operates `operating_hours_per_day` hours (float, at least 0) every day. The first period starts on day 0 and also covers every day before it (the steady state before the program changes); the last goes on for ever. Days are in increasing order. |
| `evaluation_day` | int, at least 0 | The day T at whose end everything is computed; day 0 is the steady state. |
| `number_of_systems` | int, above 0 | The fleet size. Required: availability with cannibalization, and the shopping list, need it. |
| `cost_cap` | float, above 0 | The list stops at the first spare taking its cost to this. |
| `approximation` | `vari-metric` (default) or `metric` | The distribution taken for the number of units in the site's pipeline (see `site_table`). |

`LRUItem`:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text | Label of the item. |
| `unit_price` | float, above 0 | The same at the depot and the site. |
| `removals_per_operating_hour` | float, above 0 | Expected removals of one installed unit per operating hour, not of one system: a system's are `quantity_per_system` times as many. |
| `quantity_per_system` | int, at least 1, default 1 | Units installed on each system. |
| `depot_repair_share` | float, 0 to 1 | Share of removed units that the site cannot repair and sends to the depot, from 0 to 1. |
| `site_repair_turnaround_time` | int, at least 0 | Time from the removal of a unit that the site repairs to its return to the site's shelf, every wait in between included: the model adds none; a whole number of days, 0 allowed. |
| `order_and_shipping_time` | int, at least 0 | Time from the site's order, placed when a unit is removed, to the arrival of a unit that the depot has in stock; the model adds the wait while the depot has none; a whole number of days, 0 allowed. |
| `depot_repair_and_transit_time` | int, at least 0 | Time from the removal of a unit that the depot repairs to the depot's shelf, its way to the depot included; the way back is `order_and_shipping_time`, and the model adds the site's wait while the depot has none; a whole number of days, 0 allowed. |
| `max_stock_level` | int, at least 0 | The highest total stock, depot and site together, the item is tabulated up to. |
| `start_at_pipeline_mean` | bool, default `False` | Whether this item starts at the mean of each of its pipelines, rounded down, instead of at no stock (see the range below). |

## Raw input (`raw_schema.py`)

`DepotSingleSiteMultiLRUOperatingProgramRawInput` and `resolve()`. As tables
it is three sheets:

- `items` — one `ItemRawInput` row per item: `item_name`, `unit_price`,
  `quantity_per_system`, `depot_repair_share`, the three times each with its
  own `_unit` column (`day` by default), and optionally `max_stock_level`. The
  removals per operating hour come from either of two paths (`INPUT_PATHS`,
  below), every removal that sends a unit to the workshop counted, scheduled
  ones included, since each needs a spare (a mean time between failures, MTBF,
  is another figure), with column names Models 1 to 7, 10 and 11 also use.
  Here both are per installed unit, not per system: an item installed twice on
  each system is removed twice as often per system operating hour. Models 1 to
  7, 10 and 11 read the same columns per system, all installed units together,
  so at a `quantity_per_system` above 1 the same value means a different rate
  there. `path_checks()` records which was used and warns when the other is
  complete and more than 1% away. A time that is not a whole number of days
  once converted (36 hours) is refused, since the model counts days, and the
  message asks for it rounded to whole days; so is a time too large to convert
  to days (`too_many_days`). `days(name)` gives one of the times in days. An
  item may not be named as another with `_depot` at its end: its stock would
  have the column of the other's stock at the depot (`shared_stock_column`;
  the final input refuses it too).
- `operating_program` — one `OperatingPeriodRawInput` row per period:
  `from_day` and `operating_hours_per_day`. Rows may come in any order; one
  must start on day 0, and no two on the same day. One row per day is a
  period per day.
- `settings` — one row: `evaluation_day`, `number_of_systems`, `cost_cap`
  and `approximation` (read in any letter case).

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the item (required); must differ between rows (`repeated_item_name`). | — |
| `items` | `unit_price` | Price of one spare, the same at the depot and the site (required). | price |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) of one installed unit (not of one system), in operating hours. | operating hours |
| `items` | `removals_per_1000_hours` | Removals of one installed unit per 1,000 operating hours: `1000 / mtbr_hours`. | per 1,000 operating hours |
| `items` | `quantity_per_system` | Units installed on each system; 1 when blank. | units |
| `items` | `depot_repair_share` | Share of removed units that the site cannot repair and sends to the depot, from 0 to 1 (required). | fraction |
| `items` | `site_repair_turnaround_time` | Time from the removal of a unit that the site repairs to its return to the site's shelf, every wait in between included: the model adds none (required). | `site_repair_turnaround_time_unit` |
| `items` | `site_repair_turnaround_time_unit` | Its time unit. | time unit |
| `items` | `order_and_shipping_time` | Time from the site's order, placed when a unit is removed, to the arrival of a unit that the depot has in stock; the model adds the wait while the depot has none (required). | `order_and_shipping_time_unit` |
| `items` | `order_and_shipping_time_unit` | Its time unit. | time unit |
| `items` | `depot_repair_and_transit_time` | Time from the removal of a unit that the depot repairs to the depot's shelf, its way to the depot included; the way back is `order_and_shipping_time`, and the model adds the site's wait while the depot has none (required). | `depot_repair_and_transit_time_unit` |
| `items` | `depot_repair_and_transit_time_unit` | Its time unit. | time unit |
| `items` | `max_stock_level` | Highest total stock (depot and site) to tabulate; when blank, see `resolve()`. | stock level |
| `items` | `start_at_pipeline_mean` | TRUE to start this item at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `operating_program` | `from_day` | First day of the period; the period from day 0 also covers every day before it (required). | day |
| `operating_program` | `operating_hours_per_day` | The whole fleet's operating hours on each day from `from_day` until the next period (required). | operating hours a day |
| `settings` | `evaluation_day` | The day at whose end backorders and availability are computed (day 0: routine operation; required). | day |
| `settings` | `number_of_systems` | Fleet size: the systems operating the program (required). | systems |
| `settings` | `cost_cap` | The shopping list stops at the first spare taking its cost to this; when blank, see `resolve()`. | cost |
| `settings` | `approximation` | `vari-metric` (default) or `metric`. | — |

`ItemRawInput.INPUT_PATHS`:

| Target field | Path | Columns | Removals per operating hour |
|---|---|---|---|
| `removals_per_operating_hour` | `mtbr` | `mtbr_hours` | operating hours between removals of one installed unit, the rate being its inverse |
| `removals_per_operating_hour` | `removal_rate` | `removals_per_1000_hours` | divided by 1,000 |

### `resolve(raw)`

`resolve()` takes the removals per operating hour from the first complete
path, the times in days and the periods in order of day. An item without
`max_stock_level` gets Model 1's `default_max_stock_level` of its largest
pipeline mean on the evaluation day (`largest_pipeline_mean`); without
`cost_cap`, the cap is every item's `max_stock_level` bought (the cheapest
`unit_price` where that is 0), so the list runs until every item is bought out
(`logistics_optim.names.default_cost_cap`). A default that is not a finite
number, an item's own cost or their total, is refused with a `ValueError`
naming the item, or saying that the total is not finite, and suggesting
`cost_cap` or a lower `max_stock_level`.

## Computation (`compute.py`)

The operating hours and the pipelines (`ProgramHours` to
`item_pipeline_means`) are in `pipelines.py`, the depot, site and item tables,
`log_confidence_columns` and `expected_systems_down` in `tables.py`, and the
shopping list in `compute.py`, from which all of them can be imported.

Pipelines on the evaluation day T, for one item, demand on day k being
removals per operating hour x operating hours of day k x quantity per system:

- `ProgramHours(program)` — the fleet's operating hours on any run of days
  of one program: called with `first` and `last`, the hours of those days,
  both included, days before 0 at the day-0 period's rate. It keeps exact
  running totals (integers in units of 2^-1074, of which every double is
  a whole multiple), built once over the periods, so each call is a
  binary search and the result is the exact sum rounded once to a double
  (inf beyond its range); `units(first, last)` is the exact integer.

### `operating_hours(program, first, last)`

Builds a `ProgramHours` for a single call.

### `pipeline_means(item, hours, day)`

The mean (equal to the variance) number of units in site repair (the site's
repairs of the last BRT days), in order and shipping (the depot's demands of
the last OST days), and in depot repair on day T - OST (the depot's demands of
the DRT days ending there), from the program's `ProgramHours`. Each mean is
formed exactly, from the exact hours and the inputs' exact values, and rounded
once, so it is a double wherever its value is one, even where the hours alone
are not (a tiny removal rate over a huge program); a pipeline no removed unit
goes into (a `depot_repair_share` of 0 or 1) is 0.

### `largest_pipeline_mean(item, hours, day)`

Adds them up: the site's pipeline with no stock at the depot.

### `item_pipeline_means(params, *, raised_precision=False)`

Every item's on the evaluation day, by name, from one `ProgramHours`;
`item_tables` and `precompute` compute them once. `ValueError` for an item
`check_computable` refuses.

### `depot_table(params, item, *, raised_precision=False)`

Model 1's `backorder_table` for the depot repair pipeline on day T - OST,
for every depot stock up to `max_stock_level`: its `expected_backorders`
and `backorder_variance` are the mean and variance of the depot's
backorders that delay the site on day T. All zero when nothing is in depot
repair.

### `site_table(params, item, depot_stock, depot_ebo, depot_vbo, max_stock_level, *, raised_precision=False)`

The site's backorder table at one depot stock: the site's pipeline has mean
site repair + order and shipping + the depot's expected backorders, and
variance site repair + order and shipping + the depot's backorder variance, and
is taken:

- as Poisson under `metric`, and under `vari-metric` when the depot
  holds no stock: Model 1's `backorder_table`;
- as negative binomial under `vari-metric` when the depot holds stock:
  Model 3's `negative_binomial_table`;
- as Poisson again where the depot's backorder variance does not come out
  above its mean although it holds stock: equal as doubles, where the
  depot's stock is so deep that both are at or below the smallest doubles, or
  its pipeline is a tiny fraction of a unit (Model 3's README). The
  backorders that could change are far below any that matter, and
  `postcheck` records nothing. Where the variance is below its mean by
  more than rounding, or below zero, the same fallback is taken, and
  `postcheck` warns at the rows that hold such a split;
- as empty (Model 3's `empty_pipeline_table`) where the mean is not
  positive.

Its `p` column is the pipeline's distribution; the probability of at most
k backorders at site stock s is that of at most s + k units in the
pipeline.

### `item_table(params, item, *, raised_precision=False)`

The item for every total stock 0..`max_stock_level` (index `stock_level`),
at the split between the depot and the site with the fewest expected
backorders at the site, found by trying every split (of equal ones, the
least depot stock). Columns: `item`, `unit_price`, `depot_stock_level`,
`site_stock_level`, `expected_backorders`, `pipeline_mean` and
`pipeline_variance` (the site's), `depot_expected_backorders` and
`depot_backorder_variance`, and `log_confidence_0` ..
`log_confidence_<number_of_systems>`: the natural logarithm of the
probability that the item's backorders hold at most D systems down, at most
D x `quantity_per_system` backorders (`-inf` where that probability is 0).
They are logarithms because the items' probabilities are only ever
multiplied together; they are exponentiated only in the shopping list, in
its weights, its `expected_systems_down` and its `marginal_value`.

In doubles every row of the site's tables is summed from its definition
(`logistics_optim.tails`), and the logarithm of each confidence is taken
from the smaller of it and its complement (`log_at_most`), so that it
keeps its relative precision next to a confidence of 1 (a logarithm of
`-1e-40`, say), and from the logarithms of the probabilities where the
confidence itself is below the range of a double. At raised precision every
column but `item`, `unit_price` and the two stock levels holds `Decimal`s,
the logarithms included: each is the logarithm of a probability summed in
50 digits, 0 where that rounds to 1.

### `log_confidence_columns(number_of_systems)`

Names those columns, for `number_of_systems` n.

### `item_tables(params, *, raised_precision=False)`

`item_table` for every item, by name. Items with the same pipelines,
`quantity_per_system` and `max_stock_level` share one table, computed once,
each with its own name and price.

### `shopping_list(item_tables, number_of_systems, cost_cap, *, least_stocks=None)`

The core algorithm, the source's greedy heuristic for the expected number
of systems down. It takes per-item tables in `item_table`'s shape (in
doubles or `Decimal`s), not the schema, so it runs on tables computed any
other way (simulated ones). From no spares, or `least_stocks`, a stock by
item name (0 for an item it leaves out), whose cost it does not count, it buys one spare at a time, of
the item with the largest benefit per unit price; the benefit of item j is
the sum over D = 0..N of the current probability of at most D systems down
times the change in item j's `log_confidence_<D>` from its next spare. The
probabilities are recomputed after every spare; of equal ratios, the first
item is bought. Before the benefits of a step are formed, every probability
weighting them is divided by the step's largest (the probability of at most
N systems down): that leaves the ranking of the items unchanged, and keeps
the weights representable where the probabilities themselves are below the
smallest double (a fleet whose items' pipelines each hold down more than
all of it). One row per step (index `step`; step 0 buys nothing):

- `item_purchased` and `marginal_value` (its benefit per unit price:
  the scaled benefit times the common factor over the unit price,
  formed as a sum of logarithms, the factor's being the largest
  weight's, and exponentiated last, so it is a double wherever its
  value is one; 0 only where it is smaller in magnitude than the
  smallest positive double, `inf` where it is beyond the largest);
- `scaled_marginal_value` — the same with the divided weights, which
  the items are ranked by; 0 or below where no item's benefit is
  positive, and the first item listed among those ranked highest is
  bought; `inf` where a unit
  price is so small that the ratio is beyond the largest double, the
  first such item listed bought and a warning suggesting a larger
  unit of cost and cost cap;
- `cumulative_cost`;
- `expected_backorders` — the items' expected backorders at the site,
  added up;
- `availability` — 1 - `expected_systems_down` / `number_of_systems`;
- `expected_systems_down` — the expected number of systems down: the
  sum over D = 0..N of one minus the product of the items'
  probabilities, exp of the sum of their `log_confidence_<D>`;
- per item, `stock_level_<item>` (its total stock) and
  `stock_level_<item>_depot` (how many of those are at the depot; the rest
  are at the site).

It stops after the spare whose cost reaches `cost_cap`, or when every item
has reached the last row of its table (raise its `max_stock_level` for
more).

### `expected_systems_down(log_at_most)`

That sum from the summed `log_confidence_<D>` of the items (ln of the
probability of at most D systems down, for each D), as `-expm1` of each so
that values near full availability keep their digits.

### `analytic_shopping_list(params, *, raised_precision=False)`

`shopping_list(item_tables(params), ...)`, with `start_at_pipeline_mean` from
the pipelines' means, whose cost is added; this is `SPEC.core_table`.

### `basket_for_availability_targets(table, availability_targets)`

Model 1's lookup on the `availability` column: for each target, the first
(cheapest) step whose `availability` reaches it, with
`achieved_availability` and `step`. `ValueError` when no step reaches a
target.

## Range, precision and checks

`raised_precision_needed` and `check_computable` are in `pipelines.py`,
`precompute` and `postcheck` in `checks.py`, `table_rows` and `work` in
`bounds.py`; `compute.py` imports them all.

With `start_at_pipeline_mean` on, an item starts at the mean number of its
units in site repair, in order and shipping and in depot repair on the
evaluation day, the three pipeline means of `precompute`'s record added up,
rounded down. That is its total stock, which its table splits between the
depot and the site. The items with the option off start at none.

That stock is bought: `cumulative_cost` counts it in every row, and so do the
limits on the cost. From there each step is the heuristic's, with the item
tables' values at those stocks. Solutions with less stock at any place are not
listed, and one of them may meet a target for less: where the first row
already meets one, `logistics_optim.pipeline_start.restart_below_start` gives
the input to compute the table again from without the option. Nothing checks a
target met only further down.

An item whose start is above its `max_stock_level` starts as with the option
off. Where the others' starts together cost `cost_cap` or more, every item
starts as with its option off. `precompute` records a `warning` naming each
limit that a start is beyond, and, where some item does start at its means, an
`info` check with the number of spares bought for the start and their cost.
`table_rows` and `work` count from the start.

- In doubles every row of every table is summed from its definition
  (`logistics_optim.tails`), which keeps its relative precision at any pipeline
  mean and any stock, but for the depot's variance less its mean where the
  depot's pipeline is far below a unit, as in Model 3, and so do the logarithms
  of the confidences: on the example, down to a benefit of `1e-33` per unit
  price, every value is within about `3e-14` of its own size.
- With `raised_precision=True` every item's tables are computed by the
  recursions in 50-digit decimal arithmetic (`DECIMAL_DIGITS`), the
  logarithms of its confidences included, and
  the shopping list keeps the logarithms in decimal: their sum over the
  items, each step's largest sum
  and the differences from it, and the logarithm of `marginal_value`. Each
  is rounded to a double only at the exp that needs its plain value. Each
  item's change in its logarithms from one spare to the next is formed in
  decimal and rounded once, so that two close logarithms keep their
  common digits; the benefits, weighted sums of those changes, are then
  formed in doubles, as are the expected backorders. Given tables of both
  kinds, `shopping_list` converts the doubles exactly.
  The site's pipeline mean is passed to Model 1's `backorder_table`
  as a double, so it carries a relative error of about `1e-16` either way.
- A pipeline mean (or the sum of an item's three) beyond the range of a
  double is refused, and at raised precision one above `1e49`
  (`logistics_optim.precision.DECIMALS_RESOLVE_UP_TO`), where 50 digits do
  not resolve the recursions' subtractions: `check_computable` raises
  `ValueError` naming the item,
  before anything is computed. Operating hours beyond a double do
  not refuse an item whose means are within it (each mean is formed
  exactly and rounded once). `item_table` (for its item), `item_tables`,
  `analytic_shopping_list` and `precompute` refuse the same way.
- The expected number of systems down sums the probability of more than D
  systems down up to D = N, so where the items' backorders are likely to
  exceed what N systems hold it counts more than N, and `availability`
  falls below 0 (down to -1/N).

### `raised_precision_needed(params, item, *, raised_precision=False)`

Whether `item`'s tables are computed in decimal arithmetic: only when
`raised_precision` asks for it.

### `check_computable(params, *, raised_precision=False)`

Raises the `ValueError` above, naming the item.

### `precompute(raw, params, *, raised_precision=False)`

Records, per item, the removal-rate path checks (when `raw` has them), the
three pipeline means on the evaluation day, and an `info` check saying its
tables are computed in doubles, with its largest mean, or, when asked, in
decimal; then the checks of the start at the pipelines' means and an `info`
check naming the approximation.

### `postcheck(params, table, *, raised_precision=False)`

Gives a `warning` for each of:

- `expected_backorders` below zero or going up from one step to the next,
  `availability` above 1, or `availability` going down by at most
  `ROUNDING_FALL` (`1e-12`) at a step: rounding residue, which raised
  precision removes when the table was computed in doubles;
- under `vari-metric`, one per item, the rows where the item's split
  holds depot stock and the site's pipeline mean is positive, but the
  depot's backorder variance is below its mean by more than rounding
  (Model 3's `variance_below_mean`) or below zero, which the source rules
  out: the site's pipeline was taken as Poisson there, as `site_table`
  does wherever the variance is not above the mean. The depot tables are
  computed again for it. In doubles no such row was found: Model 1's depot
  tables at 400 random means from `1e-300` to `1000`, every stock up to at
  least 450 units and 60 standard deviations above the mean, had none. At
  raised precision the recursions leave them at deep depot stock, and the
  decision says that the table computed without raised precision resolves
  those depot stocks; in doubles it says that raised precision would not
  remove it, and it never suggests raised precision. Where the variance
  equals its mean up to rounding, as doubles do at a very deep depot stock
  or for a tiny depot pipeline, nothing is recorded, as in Model 3: the
  excess over the Poisson is then zero to the arithmetic's resolution, so
  the Poisson is the negative binomial to that resolution;
- `availability` below 0, where the source's sum counts more than N
  systems down;
- `availability` going down by more than `ROUNDING_FALL` at a step: the
  list ranks spares by a first-order estimate of their benefit, and each
  item's spares are split to minimize its expected backorders rather than
  its systems down, so a spare can lower availability. A row before such a
  step reaches its availability for less;
- steps where `scaled_marginal_value` is not positive while availability
  is below 1: no spare raises availability by the source's estimate, and
  the item bought is the first listed among those ranked highest. The items left change no
  confidence that counts (theirs are already 1 while items at their
  `max_stock_level` hold the systems down), their next spare's split
  lowers a confidence, or the probability of at most N systems down is 0
  in the arithmetic. In doubles it suggests raised precision.
- at raised precision only, steps where `scaled_marginal_value` is
  positive but too small for 50-digit arithmetic to rank the items by,
  while availability is below 1: where more than one item is still below
  its `max_stock_level`, rounding can decide which one is bought, and rows
  after such a step can reach a target for more than it needs. The limit
  (`CHANGE_ERROR`) is chosen from measurements, not proven, so a step can
  be missed. It grows with the stock levels, the fleet and the quantities
  per system, and is compared with the benefit at the unit price of the
  cheapest item below its `max_stock_level`, since such an item's
  unresolved benefit can outrank a dear one's resolved benefit.
  Computing without raised precision resolves these benefits.
- steps where `scaled_marginal_value` is `inf`: a unit price so small
  that the ratio is beyond the largest double, where the first such item
  listed is bought. It suggests giving `unit_price` and `cost_cap` in a
  larger unit.

When it finds none of these, availability below 0 aside, it starts with
`logistics_optim.availability.in_range_check`'s `info` check. It adds an
`info` check for steps where no item's benefit is positive but
availability is already within `ROUNDING_FALL` of 1, one, at raised
precision, for steps whose positive benefit is too small to rank the items
by with availability that close to 1, and one where
`marginal_value` is smaller in magnitude than the smallest positive
double and stored as 0 although `scaled_marginal_value` is not 0.

### `table_rows(params, *, raised_precision=False)`

Model 2's `allocation_rows`: one row per spare, at most every item's
`max_stock_level` and what the cost cap allows, above the stock it starts from.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps `analytic_shopping_list` takes, in
Model 1's unit, known without running it. Each item builds a site table for
every depot stock 0..s_max (`SITE_TABLE_WORK`, 450 units, each), of s_max -
s_0 + N x `quantity_per_system` + 1 rows (Model 1's `SUMMED_ROW_WORK`,
twice, for the row and its logarithm, and `LEVEL_BEYOND_WORK` for each
stock level read beyond them, or `DECIMAL_TABLE_ROW_WORK` in decimal), tries every split (`SPLIT_WORK`, 0.5) and fills N +
1 logarithms of confidences per total stock (`CONFIDENCE_WORK`, 1, plus
`DECIMAL_LOG_WORK`, 30, in decimal: a 50-digit logarithm takes 4 to 80
microseconds, by its argument); each step of the list costs `STEP_WORK`
(60) plus `BENEFIT_WORK` (0.02) per item and value of D, and in decimal
`DECIMAL_STEP_WORK` (60) plus `DECIMAL_BENEFIT_WORK` (0.2)
per item and value of D more, for at most Model 2's `allocation_steps`
steps; the operating program's running totals cost `PERIOD_WORK` (2) per
period, once; and each item costs `ITEM_WORK` (2,000), also one that shares
another's table, and the run `RUN_WORK` (2,000) besides. At `tests/test_work.py`'s 2.5 microseconds a unit, the bound
came to about 2 to 12 times the measured runs of its 18 shapes: 2 to 3 at
raised precision, 3 to 6 for the example and for single items, and up to
10 for hundreds of items or periods and 12 for 40 items at 200 systems
under `metric`. The work grows with the square of the items' `max_stock_level`,
with their number times the fleet size, and with the number of periods.

## Plots, example, registry

`plots.py`:

### `plot_availability_curve(table)`

Cost against availability on the evaluation day.

### `plot_efficient_curve(table)`

Model 1's, re-exported: cost against expected backorders.

### `plot_stock_levels_by_item(table)`

Model 2's, given each item's total stock alone, without the depot's part of it:
total stock against cost.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (four items, two
  installed twice per system; a fleet of 24 going from 48 operating hours a
  day to a peak of 192 on day 1 and settling at 120 on day 8; evaluated on
  day 10; the 80% target needs spares of every item), the one in
  `examples/depot_single_site_multi_lru_operating_program.xlsx`; it is
  `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_shopping_list`), with the `items`,
  `operating_program` and `settings` sheets above.

Not covered here: resupply times that change between routine and peak operation,
suspended resupply, condemnations, SRUs, several sites, an application percentage below
1, items that are not cannibalized, demand driven by flights rather than
operating hours, several evaluation days at once, a factor on the operating
hours or depot repair share that changes with the day, and choosing spares to
reach a confidence of at most D systems down rather than an expected number
(the source's Section 4.2.1).
