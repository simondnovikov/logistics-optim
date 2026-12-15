# Model 1: single base, single LRU

One base, one workshop, one type of repairable item ("LRU" — line
replaceable unit). This file documents the code in this directory — how to
use the schemas and what each function computes.

## Final input (`schema.py`)

`SingleBaseSingleLRUInput`. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `arrival_rate` | float, above 0 | `lambda`, defects per time unit. |
| `mean_repair_time` | float, above 0 | `T`, in the time unit of `arrival_rate`. |
| `unit_cost` | float, above 0 | `c`, the cost of one spare. |
| `max_stock_level` | int, at least 0 | How far to tabulate the stock level `s`. |
| `item_name` | text, default `item` | Label for the LRU in tables and plots. |
| `number_of_systems` | int above 0, optional | Fleet size — not used by the recursion itself, only for the `availability` column and its target lookups below. |

## Raw input (`raw_schema.py`)

`SingleBaseSingleLRURawInput` + `resolve()`: lets an organization supply
the arrival rate in any of four ways (`INPUT_PATHS`), with per-field time
units normalized via `logistics_optim.units`. As tables, the raw input is
one sheet, `items`, with a single row. A time unit is one of `hour`,
`day`, `week`, `month`, `year`, `day` when blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `arrival_rate` | Defect arrivals, if already known. | per `arrival_rate_time_unit` |
| `items` | `arrival_rate_time_unit` | Time unit of `arrival_rate`. | time unit |
| `items` | `utilization_per_system` | Operating/flight hours per system. | hours per `utilization_time_unit` |
| `items` | `utilization_time_unit` | Time unit of `utilization_per_system`. | time unit |
| `items` | `mtbr_hours` | Mean time between removals of one installed unit, in operating hours (not calendar time). | operating hours |
| `items` | `mtbr_calendar_time` | Mean calendar time between removals of the item on one system, all its units together (not multiplied). | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals of one installed unit per 1,000 operating hours: `1000 / mtbr_hours`. | per 1,000 operating hours |
| `items` | `quantity_per_system` | Units installed on each system; 1 when blank. Multiplies the rate of the `derived` and `removal_rate` paths. | units |
| `items` | `number_of_systems` | Fleet size the item is installed across; needed by every path but `direct`. | systems |
| `items` | `mean_repair_time` | Expected repair time per unit (required). | `mean_repair_time_unit` |
| `items` | `mean_repair_time_unit` | Time unit of `mean_repair_time`. | time unit |
| `items` | `unit_cost` | Cost per spare unit (required). | cost |
| `items` | `item_name` | Label used in output tables and plots; `item` when blank. | — |
| `items` | `max_stock_level` | Tabulation horizon; when blank, `resolve()` picks it from the resolved arrival rate and repair time. | stock level |

`SingleBaseSingleLRURawInput.INPUT_PATHS` lists the alternative column
sets that can supply `arrival_rate`:

| Target field | Path | Columns | Arrival rate |
|---|---|---|---|
| `arrival_rate` | `direct` | `arrival_rate` | as given |
| `arrival_rate` | `derived` | `utilization_per_system`, `mtbr_hours`, `number_of_systems` | `quantity_per_system * number_of_systems * utilization_per_system / mtbr_hours` (the installed units' operating hours per unit time, divided by operating hours between removals) |
| `arrival_rate` | `calendar` | `mtbr_calendar_time`, `number_of_systems` | `number_of_systems / mtbr_calendar_time`, for an MTBR stated in calendar time per system ("one removal every 50 days per aircraft"), not multiplied by `quantity_per_system` |
| `arrival_rate` | `removal_rate` | `utilization_per_system`, `removals_per_1000_hours`, `number_of_systems` | `quantity_per_system * number_of_systems * utilization_per_system * removals_per_1000_hours / 1000`, the reciprocal of `mtbr_hours` scaled to 1,000 operating hours |

`derived` and `removal_rate` are rates of one installed unit, so
`quantity_per_system` multiplies them; with a `quantity_per_system` of 1
they are a system's. `direct` is the item's rate over the whole fleet and
`calendar` a system's, every installed unit included, so neither is
multiplied. When several paths are complete, `path_checks()` compares
their rates after that multiplication, so a calendar MTBR that was
worked out for one unit, not one system, is warned about. Model 8 reads
`mtbr_calendar_time` per installed unit, so in one set of tables with a
quantity above 1 the column means one thing to Model 8 and another to
Models 1 to 7.

`calendar` is not `mtbr_hours` in another unit: `mtbr_hours` counts
operating hours only, so converting 50 days to 1,200 hours and giving it
as `mtbr_hours` would be wrong.

`arrival_rate_from_path(raw, path)` computes the rate, per day, from one
complete path. `arrival_rate_columns(row, name, **columns)` gives another
model's row with the same arrival-rate columns (`ARRIVAL_RATE_FIELDS`,
`quantity_per_system` among them; Models 3 to 7) as this raw input, for
that function and for `path_checks()`; `columns` supplies those the row
does not hold, as a base's `quantity_per_system`, which is its item's.
`MTBR_HOURS_DESCRIPTION`, `MTBR_CALENDAR_TIME_DESCRIPTION` and
`REMOVALS_PER_1000_HOURS_DESCRIPTION` are the three per-unit columns'
descriptions, the same in every model that has them. `raw.path_checks()` records
which paths were complete and which was used (`info`), plus a `warning`
for each other path whose arrival rate is more than
`logistics_optim.input_paths.PATHS_AGREE_WITHIN`
(1%) of the used value away from it, or cannot be computed at all.

### `resolve(raw)`

Takes the raw input and returns `SingleBaseSingleLRUInput`. When a row
completes several paths, `resolve()` uses the first in that order. The
arrival rate and the repair time are converted to per day and days; when
`max_stock_level` is blank it is `default_max_stock_level` of their
product. `ValueError` when that product is not a finite number.

## Computation (`compute.py`)

### `backorder_table(params, *, raised_precision=False, decimal_values=False)`

Builds a table of backorder metrics (`p`, `shortage_prob`, `fill_rate`,
`expected_backorders`, `backorder_variance`, cost) for `s =
0..max_stock_level`, one row per stock level. Because each row `s` differs
from row `s-1` by exactly one purchased unit, this table also *is* the
purchase order/cumulative-cost table. With `number_of_systems` it also has
`availability`, right after `expected_backorders`: the expected share of
systems up. Each system has one unit of the LRU installed (at a
`quantity_per_system` of 1; for more, see the range below), so a backorder
is an empty slot on a system of its own and at most the N systems are
down; the expected systems down are `EBO(s) - EBO(s + N)`, for which the
recursion is continued N stock levels past `max_stock_level`, keeping only
the `max_stock_level + 1` values of EBO it needs, so that memory does not
grow with N (`poisson_step`, `logistics_optim.availability.expected_backorders_beyond`,
`systems_down_from_backorders`), and the column is `1 - (EBO(s) - EBO(s +
N)) / N` (`logistics_optim.availability.share_up_availability`), in the
recursion's arithmetic. It is in [0, 1] and above `1 - expected_backorders
/ number_of_systems` where the pipeline can hold more units than there are
systems (at `lambda * T = 3`, N = 2: 0.124 against -0.50 at s = 0, 0.535
against 0.376 at s = 2); at `lambda * T = 20`, N = 40 the two differ by
about 1e-6 with no stock. The table still has `max_stock_level + 1` rows.
Without `number_of_systems` the column is left out. Its range and
precision, and `raised_precision` and `decimal_values`, are under "Range,
precision and checks" below.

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

With a `quantity_per_system` above 1 the installed units are one pooled
item: the arrival rate is that of all of them, and a backorder is a unit
missing from any system. `availability` is still `1 - E[min(B, N)] / N`,
which takes every missing unit to hold down a system of its own. It is
therefore not the share of systems with all their units installed: two
units missing from the same system hold down one system, not two. This is
a mild limitation: the table is computed, and `precompute` records a
`warning` for each item with a quantity above 1 when the input gives
`number_of_systems` (without it there is no availability column). With a
`quantity_per_system` of 1, the default, nothing changes.

The recursion of `backorder_table` starts from `exp(-arrival_rate *
mean_repair_time)`.

- Up to a product of `RAISED_PRECISION_ABOVE` (500) the recursion runs in
  doubles; its starting value stays a normal double up to about 708, and
  the switch is made with a margin below that. The repeated subtractions
  leave an absolute rounding error that grows with the product and with
  `max_stock_level`: at a product of 700 and the default `max_stock_level`
  about `1e-12` in `expected_backorders` and `3e-10` in
  `backorder_variance`, at a product of 20 about `1e-15` in
  `shortage_prob`. Entries smaller than the error carry no meaningful
  digits, and at the default `max_stock_level` the last rows of
  `shortage_prob` and `backorder_variance` are often slightly negative, even
  at a product of 2 (and `fill_rate` slightly above 1 at larger products,
  such as 20); `postcheck` reports them.
- Above 500, or with `raised_precision=True` at any product, the same
  recursion runs in `DECIMAL_DIGITS` (50) decimal digits and its results
  are rounded to doubles (`decimal_values=True` keeps the `Decimal`s); `p`
  is then `0.0` wherever the true value is below the double range. This is
  slower (about a second per 150,000 stock levels) and `precompute` records
  it. The rounding error is of the same kind, some thirty orders of
  magnitude smaller: up to the default `max_stock_level` (ten standard
  deviations above the product) every entry is the correctly rounded
  double. An explicit longer table reaches entries below about `1e-43`,
  from roughly fourteen standard deviations up, which again carry no
  meaningful digits and can be slightly negative.
- Beyond a product of about `2.3e18` the starting value is not
  representable in that arithmetic either, and `ValueError` is raised
  before anything is tabulated.
- The table needs several hundred bytes per stock level while it is built.
  A `max_stock_level` beyond the machine's address space fails at once
  with `MemoryError`; one that merely exceeds its memory does not, so check
  `table_rows` first. The `max_stock_level` that `resolve()` picks when
  none is given grows with the product (`product + 10 * sqrt(product) +
  10`), so a large product means a large table without anyone having asked
  for one.

### `check_computable(params)`

Raises the `ValueError` above, and does nothing else. `backorder_table`
and `precompute` call it first.

### `raised_precision_needed(params, *, raised_precision=False)`

Whether `backorder_table` runs in decimal arithmetic.

### `precompute(raw, params, *, raised_precision=False, decimal_values=False)`

The raw input's `path_checks()` when `raw` has them, then the `quantity_per_system` warning of the range above (`logistics_optim.availability.pooled_units_checks`), then one `Check`:
which arithmetic the recursion runs in and why. It is a `warning` whenever
the product is above 500, whether or not raised precision was asked for,
and `info` otherwise. A decimal decision says the results are rounded to
doubles, or with `decimal_values` (the caller keeps `backorder_table`'s
`Decimal` values, as Model 2 does at raised precision) that they are kept
in decimal.

### `default_max_stock_level(lam_t)`

The horizon `resolve()` picks when none is given, from the product
`lam_t`.

### `postcheck(params, table, *, raised_precision=False)`

One `warning` per column with values outside its valid range (`p`,
`shortage_prob`, `fill_rate`, `availability` in [0, 1];
`expected_backorders`, `backorder_variance` at least 0), and one where
`availability` is below `1 - expected_backorders / number_of_systems` by
more than rounding (`logistics_optim.availability.availability_findings`),
suggesting raised precision when the table was computed in doubles; one
`info` check when every value is in range. In doubles the rows far beyond
the mean that leave rounding residue in the other columns can also leave
`availability` a few units in the last place above 1 (the example: 14 of
its 76 rows, by at most `7e-16`), or below that bound where the
recursion's residue N levels further is negative. Raised precision is said
to remove such values only up to `default_max_stock_level`, which is as
far as it does.

### `table_rows(params, *, raised_precision=False)`

The number of rows `backorder_table` will have (`max_stock_level + 1`),
without computing it.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps `backorder_table` takes at that
precision, known without running it; its unit, one row of the recursion in
double precision, is every model's. It is `table_work(rows,
in_decimal=...)`: `TABLE_WORK` (250) for building the table, and per row
1, or `DECIMAL_ROW_WORK` (5) in decimal arithmetic; with
`number_of_systems` N, `CONTINUED_ROW_WORK` (0.25, or 1 in decimals) for
each of the N stock levels the recursion is continued, and
`AVAILABILITY_ROW_WORK` (0.5, or 2) for each row's availability. Every
model's `work` counts what its computation can at most do, from closed
forms on the input alone (Model 5 may also compute its Steps 1 and 2, see
its README), and weighs each count by a constant measured on one machine,
where a unit took about 2.5 microseconds; so it is an upper bound on the
run time up to those constants, not an estimate of it. A count beyond a
float is `inf` (`as_work`), and every model's `work` gives `inf` rather
than NaN (`finite_or_inf`).

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Cost vs. expected backorders, the classic METRIC tradeoff curve.

### `plot_metrics_vs_stock(table)`

`p`, `shortage_prob`, `expected_backorders`, `backorder_variance` vs. `s`,
log-scaled since all four decay towards zero.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (40 systems, λT = 20),
  the one in `examples/single_base_single_lru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `backorder_table`; `table_rows`, `precompute` and
  `postcheck` are the functions above), with the `items` sheet above.
