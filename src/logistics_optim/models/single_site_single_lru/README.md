# Model 1: single site, single LRU

One site, one workshop, one type of repairable item ("LRU" — line
replaceable unit). This file documents the code in this directory — how to
use the schemas and what each function computes.

## Final input (`schema.py`)

`SingleSiteSingleLRUInput`. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `demand_rate` | float, above 0 | `lambda`, removals per time unit. |
| `repair_turnaround_time` | float, above 0 | `T`, in the time unit of `demand_rate`. Mean time from the removal of a unit to its return to the shelf, every wait in between included: the model adds none. |
| `unit_price` | float, above 0 | `c`, the price of one spare. |
| `max_stock_level` | int, at least 0 | How far to tabulate the stock level `s`. |
| `item_name` | text, default `item` | Label for the LRU in tables and plots. |
| `number_of_systems` | int above 0, optional | Fleet size — not used by the other columns, only for the `availability` column and its target lookups below. |
| `start_at_pipeline_mean` | bool, default `False` | Whether the table starts at the mean of each of its pipelines, rounded down, instead of at no stock (see the range below). |

## Raw input (`raw_schema.py`)

`SingleSiteSingleLRURawInput` + `resolve()`: lets an organization supply
the demand rate in any of four ways (`INPUT_PATHS`), with per-field time
units normalized via `logistics_optim.units`. As tables, the raw input is
one sheet, `items`, with a single row. A time unit is one of `hour`,
`day`, `week`, `month`, `year`, `day` when blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `demand_rate` | Removals of the item, if already known. | per `demand_rate_time_unit` |
| `items` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `items` | `operating_hours_per_system` | Operating hours per system. | hours per `operating_hours_time_unit` |
| `items` | `operating_hours_time_unit` | Time unit of `operating_hours_per_system`. | time unit |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) on one system, in operating hours (not calendar time). | operating hours |
| `items` | `mtbr_calendar_time` | Mean time between removals (MTBR) on one system, in calendar time. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals per 1,000 operating hours: `1000 / mtbr_hours`. | per 1,000 operating hours |
| `items` | `quantity_per_system` | Units of the item installed on each system; 1 when blank. It enters no rate, only the `precompute` warning that the availability takes the units as one (see the range). | units |
| `items` | `number_of_systems` | Fleet size the item is installed across; needed by every path but `direct`. | systems |
| `items` | `repair_turnaround_time` | Mean time from the removal of a unit to its return to the shelf, every wait in between included: the model adds none (required). | `repair_turnaround_time_unit` |
| `items` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `items` | `unit_price` | Price of one spare (required). | price |
| `items` | `item_name` | Label used in output tables and plots; `item` when blank. | — |
| `items` | `max_stock_level` | Tabulation horizon; when blank, `resolve()` picks it from the resolved demand rate and repair time. | stock level |
| `items` | `start_at_pipeline_mean` | TRUE to start the table at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |

`SingleSiteSingleLRURawInput.INPUT_PATHS` lists the alternative column
sets that can supply `demand_rate`:

| Target field | Path | Columns | Demand rate |
|---|---|---|---|
| `demand_rate` | `direct` | `demand_rate` | as given |
| `demand_rate` | `derived` | `operating_hours_per_system`, `mtbr_hours`, `number_of_systems` | `number_of_systems * operating_hours_per_system / mtbr_hours` (fleet operating hours per unit time, divided by operating hours between removals) |
| `demand_rate` | `calendar` | `mtbr_calendar_time`, `number_of_systems` | `number_of_systems / mtbr_calendar_time`, for an MTBR stated in calendar time per system ("one removal every 50 days per aircraft") |
| `demand_rate` | `removal_rate` | `operating_hours_per_system`, `removals_per_1000_hours`, `number_of_systems` | `number_of_systems * operating_hours_per_system * removals_per_1000_hours / 1000`, the reciprocal of `mtbr_hours` scaled to 1,000 operating hours |

Every path gives the item's removals as the workshop receives them, all
installed units together: `quantity_per_system` does not enter the rate. Every
removal that sends a unit to the workshop counts, scheduled ones included,
since each needs a spare; a mean time between failures (MTBF) is another
figure. Models 8 and 9 read their `mtbr_hours` and `removals_per_1000_hours`
(Model 8 also `mtbr_calendar_time`) per installed unit, as their sources
define them, so where a part has more than one unit per system
(`quantity_per_system` above 1) the same column means a different rate to
them.

`calendar` is not `mtbr_hours` in another unit: `mtbr_hours` counts
operating hours only, so converting 50 days to 1,200 hours and giving it
as `mtbr_hours` would be wrong.

`demand_rate_from_path(raw, path)` computes the rate, per day, from one
complete path. `demand_rate_columns(row, name)` gives another model's row with
the same demand-rate columns (`DEMAND_RATE_FIELDS`; Models 3 to 7) as this raw
input, for that function and for `path_checks()`. `raw.path_checks()` records
which paths were complete and which was used (`info`), plus a `warning` for
each other path whose demand rate is more than
`logistics_optim.input_paths.PATHS_AGREE_WITHIN` (1%) of the used value away
from it, or cannot be computed at all.

### `resolve(raw)`

Takes the raw input and returns `SingleSiteSingleLRUInput`. When a row
completes several paths, `resolve()` uses the first in that order. The
demand rate and the repair time are converted to per day and days; when
`max_stock_level` is blank it is `default_max_stock_level` of their
product. `ValueError` when that product is not a finite number.

## Computation (`compute.py`)

### `backorder_table(params, *, raised_precision=False, decimal_values=False)`

Builds a table of backorder metrics (`p`, `backorder_prob`,
`no_backorder_prob`, `expected_backorders`, `backorder_variance`, cost) for
`s = 0..max_stock_level`, one row per stock level (from the start of
`start_at_pipeline_mean`, where it is on: see the range below). Because each row `s`
differs from row `s-1` by exactly one purchased unit, this table also *is*
the purchase order/cumulative-cost table.

`backorder_prob` is the probability that more than `s` units are in repair
at a random moment, so that at least one system is waiting;
`no_backorder_prob` is one minus it, the probability that no system is
waiting (sometimes called the ready rate). It is not the fill rate, the
share of demands that find a spare on the shelf, which needs at most
`s - 1` units in repair: `1 - backorder_prob` of row `s - 1`, and 0 with no
stock. At `lambda * T = 20` and `s = 20` the two are 0.559 and 0.470.

With `number_of_systems` it also has `availability`, right after
`expected_backorders`: the expected share of systems up. Each system has
one unit of the LRU installed (at a `quantity_per_system` of 1; for more,
see the range below), so a backorder is an empty slot on a system of its
own and at most the N systems are down; the expected systems down are
`EBO(s) - EBO(s + N)`, and the column is `1 - (EBO(s) - EBO(s + N)) / N`.
In doubles the EBO N levels above each row is computed as the rows are,
from its definition, for the `max_stock_level + 1` levels it is needed at
and no others, so that neither time nor memory grows with N; below the
mean, where both terms are about `product - s`, the same share is summed
from the left tail instead, `(A(s + N) - A(s)) / N` with `A(s) = E[(s -
X)+]`, so that it is never outside [0, 1]
(`logistics_optim.tails.share_up`). In decimals the recursion is
continued N stock levels past `max_stock_level`, keeping only the EBO it
needs (`logistics_optim.poisson.poisson_probabilities_beyond`,
`logistics_optim.availability.expected_backorders_beyond`,
`systems_down_from_backorders`, `share_up_availability`). The column is
above `1 - expected_backorders / number_of_systems` where the pipeline can
hold more units than there are systems (at `lambda * T = 3`, N = 2: 0.124
against -0.50 at s = 0, 0.535 against 0.376 at s = 2); at `lambda * T =
20`, N = 40 the two differ by about 1e-6 with no stock. The table has no
more rows for it. Without `number_of_systems` the column is left
out. Its range and precision, and `raised_precision` and
`decimal_values`, are under "Range, precision and checks" below.

### `backorder_tables(inputs, *, raised_precision=False, decimal_values=False)`

`backorder_table` of each input, in order, each distinct pipeline computed
once: inputs with the same `pipeline_key`, the product `demand_rate *
repair_turnaround_time`, `max_stock_level` and `number_of_systems`, have the
same numbers, and an input whose key came before gets a table of those numbers
with its own `item`, `unit_price` and `cumulative_cost`. Models 2 and 8 build
their item tables with it; a fleet's items often share their pipelines (2,000
items over 14 pipelines, 0.23 seconds for their tables in version 0.28.2,
where computing each takes 0.74: `max_stock_level` 60, no fleet,
`repair_turnaround_time` 10 and a `demand_rate` of 1, 2, ..., 14 in turn).
`tables_work(inputs, *, raised_precision=False)` is its `work`: each distinct
pipeline's once, and `TABLE_COPY_WORK` (100) plus `COPY_ROW_WORK` (0.1) a row
for each copy.

### `optimal_stock_level(table, backorder_cost)`

The cost-minimizing stock level for a given cost-per-spare vs.
cost-per-shortage tradeoff.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

With `target_ebo`, the cheapest row meeting that expected-backorders
target (within `budget`, if given); with only `budget`, the best row it
pays for. `ValueError` when neither is given or no row qualifies.

### `basket_for_availability_targets(table, availability_targets)`

The same idea in fleet-availability terms, for several targets at once
(e.g. 80/90/95%): for each, the first row whose `availability` is at least
the target, with that value as `achieved_availability`: here the cheapest
stock level that reaches it. It works on any table with an `availability`
column in order of cost, which is how the other models reuse it; there it
is the cheapest of the rows their algorithm computed (Model 2: the first
step of its allocation). `ValueError` for a table without `availability`
or a target no row reaches.

## Range, precision and checks

With `start_at_pipeline_mean` on, the table starts at the mean number of units
in repair, the demand rate times the repair time, rounded down.

That stock is bought: `cumulative_cost` counts it in every row. The rows from
there on are those of the table without the option, the index, the stock
level, included. Solutions with less stock at any place are not listed, and
one of them may meet a target for less: where the first row already meets one,
`logistics_optim.pipeline_start.restart_below_start` gives the input to
compute the table again from without the option. Nothing checks a target met
only further down.

Where the start is above `max_stock_level`, the table starts at 0 as with the
option off. `precompute` then records a `warning` naming the limit, and
otherwise an `info` check with the number of spares bought for the start and
their cost. `table_rows` and `work` count from the start.

With a `quantity_per_system` above 1 the installed units are one pooled
item: the demand rate, as given, is that of all of them, and a backorder
is a unit missing from any system. `availability` is still `1 - E[min(B,
N)] / N`, which takes every missing unit to hold down a system of its own.
It is therefore not the share of systems with all their units installed:
two units missing from the same system hold down one system, not two. This
is a mild limitation: the table is computed, and `precompute` records a
`warning` for each item with a quantity above 1 when the input gives
`number_of_systems` (without it there is no availability column). With a
`quantity_per_system` of 1, the default, nothing changes.

`backorder_table` carries `P(X = s)` as its logarithm, from `log P(X = 0)
= -demand_rate * repair_turnaround_time`, and exponentiates it once per row for
the `p` column (`log_probabilities`, `logistics_optim.poisson`). In doubles
the logarithm is that of the Poisson probability itself, `s log(product) -
product - log(s!)`, evaluated by Loader's saddle-point form, within a few
units in the last place of its own size at any product, so `p` keeps its
relative precision; in decimals it is the logarithm of the source's
recursion, `log P(X = s + 1) = log P(X = s) + log(product) - log(s +
1)`. A probability below the double range is `0.0` in `p`.

- In doubles, at any finite product, `backorder_prob`, `expected_backorders`
  and `backorder_variance` are computed row by row from their definitions
  rather than by the source's recursions, (1.6) `R(s) = P(X > s) = sum_{k >
  s} P(X = k)` and (1.9) `EBO(s) = sum_{k > s} (k - s) P(X = k)`, and
  `VBO(s) = Var[(X - s)+]` (`logistics_optim.tails`, which gives the sums):
  sums of the probabilities themselves, each from Loader's form above.
  Each row's sums run over whichever side of the mean has the small terms,
  so that nothing is subtracted from a larger value: above the mean (and at
  every row of a product below 1, where `1 - P(X <= 0)` would cancel)
  `R(s)` and then `EBO(s) = sum_{j >= s} R(j)` and its square's, summed
  backward from where what is left of the tail no longer changes a row;
  below it the same moments through `P(X <= s)` and `A(s) = E[(s - X)+] =
  sum_{j < s} P(X <= j)`, summed forward from where `P(X <= s)` is zero in
  doubles, `EBO(s) = product - s + A(s)` (from (1.1) and (1.2)), and
  `no_backorder_prob` is `P(X <= s)` itself. The developer allowed computing
  from the definitions, and the form below the mean (#89). Against values
  summed in 40 to 70 digits, every row of these three is within about
  `3e-14` of its own
  size up to the default `max_stock_level` at products from 0.001 to
  100,000, however small the value, and within about `1.3e-13` thirty
  standard deviations out: the error of a probability grows with the size
  of its logarithm, about 450 there, and `p` itself far below the mean
  reaches `1e-13` the same way; `backorder_prob` within about `1e-14` at products of 1e6
  to 1e8, nine standard deviations out. No row is negative, `no_backorder_prob` is never
  above 1, and `availability` is within about `1e-14` of its value. The
  source's recursions, which subtract, left an absolute error instead, so
  that rows far past the mean had no correct digit and some were negative
  (relative errors of 1e8 to 1e12 at the default horizon). SciPy's
  incomplete gamma function, tried for `R`, was no better up to a product
  of about 2e5 and wrong beyond it from about 4.5 standard deviations above
  the mean (by 7.5e-6 at 1e6, 36% at 1e8).
- In version 0.28.2 a product of 10,000 tabulates in 1.3 milliseconds,
  100,000 in 6, and 1,000,000 (a million rows) in 56; a fleet of 20,000 at
  10,000 adds little (1.5 milliseconds in all). Besides its rows, a table
  evaluates the probabilities from about 39 standard deviations below the
  mean, where the left sums start, and a few levels past its last row, at
  most up to where they are zero in doubles, about as far above
  (`logistics_optim.tails.poisson_levels_read`); `CHUNK` (65,536) at a
  time, so that memory grows with its rows alone. A table whose rows or
  fleet reach a large mean does all of that: at a product of 1e12 with
  11 rows and a fleet of 1e12, about 9 seconds.
- At a product of 2^53 (about `9.0e15`) and beyond, a double holds the
  expected backorders, about the product, only to the nearest whole number
  or coarser, so the rows of a table there differ by less than that
  resolution; each is still the double nearest its value, and with
  `number_of_systems` the availability of every row a table that fits in
  memory reaches is 0, as it is.
- With `raised_precision=True` the source's recursions run in
  `DECIMAL_DIGITS` (50) decimal digits and the results are rounded to
  doubles (`decimal_values=True` keeps the `Decimal`s). It is slower,
  about 33 microseconds a stock level (a second per 30,000), most of it
  the exponential of each row's logarithm, which takes about twice as long
  at logarithms near `-1e17` as near `-5`; and so is each of the N levels
  the recursion is continued for `availability` (a fleet of 20,000: 0.65
  seconds). Its rounding error is absolute, some thirty orders of
  magnitude below that of the recursions in doubles: up to the default
  `max_stock_level` (ten standard deviations above the product) every
  entry is the correctly rounded double, a few units in the last place
  closer than doubles' definitions. Beyond it, entries lose digits: about
  eight are left at `1e-35`, twelve standard deviations above a product of
  1,784, and from about `1e-43` none, and they can be slightly negative;
  doubles keep their relative precision there.
- With `raised_precision=True`, a product above `1e49`
  (`DECIMALS_RESOLVE_UP_TO`, 10 to the power of one less than the digits)
  is refused with `ValueError` before anything is tabulated: there 50
  digits cannot subtract a backorder probability of 1 from expected
  backorders that large. In doubles any finite product is computed.
- The table needs several hundred bytes per stock level while it is built.
  A `max_stock_level` beyond the machine's address space fails at once
  with `MemoryError`; one that merely exceeds its memory does not, so check
  `table_rows` first. The `max_stock_level` that `resolve()` picks when
  none is given grows with the product (`product + 10 * sqrt(product) +
  10`), so a large product means a large table without anyone having asked
  for one.

### `check_computable(params, *, raised_precision=False)`

`ValueError` naming the item when the product is not a finite number, or
with `raised_precision` when it is above `1e49`; nothing else.
`backorder_table` and `precompute` call it first.

### `raised_precision_needed(params, *, raised_precision=False)`

Whether `backorder_table` runs in decimal arithmetic: only when
`raised_precision` asks for it. Doubles resolve every product.

### `precompute(raw, params, *, raised_precision=False, decimal_values=False)`

The raw input's `path_checks()` when `raw` has them, then the `quantity_per_system` warning of the range above (`logistics_optim.availability.pooled_units_checks`), the checks of the start at the
pipeline's mean, then one `info`
`Check`: which arithmetic the table is computed in, doubles naming the
product and that every row is computed from its definitions, or decimals
when raised precision was asked for. A decimal decision says the results
are rounded to doubles, or with `decimal_values` (the caller keeps
`backorder_table`'s `Decimal` values, as Model 2 does at raised precision)
that they are kept in decimal.

### `default_max_stock_level(lam_t)`

The horizon `resolve()` picks when none is given, from the product
`lam_t`.

### `postcheck(params, table, *, raised_precision=False)`

One `warning` per column with values outside its valid range (`p`,
`backorder_prob`, `no_backorder_prob`, `availability` in [0, 1];
`expected_backorders`, `backorder_variance` at least 0), and one where
`availability` is below `1 - expected_backorders / number_of_systems` by
more than rounding (`logistics_optim.availability.availability_findings`),
suggesting raised precision when the table was computed in doubles; one
`info` check when every value is in range. Doubles leave no such values on
the inputs measured (3,000 random products, horizons and fleets); a
finding in doubles past `default_max_stock_level` says raised precision
removes it only up to there. In decimals the rows far beyond the mean
lose their digits (above), and the finding says that doubles resolve
them.

### `table_rows(params, *, raised_precision=False)`

The number of rows `backorder_table` will have (`max_stock_level + 1`,
less the stock levels below its first), without computing it.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps `backorder_table` takes at that
precision, known without running it; its unit, one row of the recursion in
double precision, is every model's. In doubles it is `TABLE_WORK` (250)
for building the table and `SUMMED_ROW_WORK` (0.5) for each stock level
whose probability it evaluates
(`logistics_optim.tails.poisson_levels_read`: its rows and the levels
around them), and with `number_of_systems` N as much again for the levels
N above its rows, and `AVAILABILITY_ROW_WORK` (0.5) for each row's
availability. In decimals it is `TABLE_WORK`, and `DECIMAL_TABLE_ROW_WORK` (27) a row, where each row's
probability is exponentiated from its logarithm; with N,
`CONTINUED_ROW_WORK` (27) for each of the N stock levels the recursion is
continued, and `AVAILABILITY_ROW_WORK` (2) for each row's availability.
Every model's `work` counts what its computation can at most do, from
closed forms on the input alone (Model 5 may also compute its Steps 1 and
2, see its README), and weighs each count by a constant measured on one
machine, where a unit took about 2.5 microseconds; so it is an upper bound
on the run time up to those constants, not an estimate of it. A count
beyond a float is `inf` (`as_work`), and every model's `work` gives `inf`
rather than NaN (`finite_or_inf`). `table_work(rows, mean,
*, in_decimal)` is the work of one table without a fleet, for the models
that build on this one; those that count a table's rows and the stock
levels it reads beyond them apart (`logistics_optim.tails.levels_beyond`)
take `LEVEL_BEYOND_WORK` (0.15) for each of the latter.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Cost vs. expected backorders, the classic METRIC tradeoff curve.

### `plot_metrics_vs_stock(table)`

`p`, `backorder_prob`, `expected_backorders`, `backorder_variance` vs. `s`,
log-scaled since all four decay towards zero.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (40 systems, λT = 20),
  the one in `examples/single_site_single_lru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `backorder_table`; `table_rows`, `precompute` and
  `postcheck` are the functions above), with the `items` sheet above.
