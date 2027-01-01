# Model 4: one site, one LRU, several SRU

One type of repairable item ("LRU") at one site, of which every removed unit
needs exactly one of its shop-replaceable units ("SRUs") replaced. The site's
workshop repairs a removed LRU by fitting a spare of that SRU, and repairs the
SRU itself. Spares are bought of the LRU and of each SRU. The result is the
efficient curve: the solutions the source's heuristic computes, each a stock
of the LRU and of every SRU, and which of them are efficient. This file
documents the code in this directory — how to use the schemas and what each
function computes.

## Final input (`schema.py`)

`SingleSiteSingleLRUMultiSRUInput`, every time in the time unit of the
SRUs' demand rates. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text, default `item` | Label for the LRU. |
| `unit_price` | float, above 0 | Price of one spare LRU. |
| `repair_turnaround_time_sru_in_stock` | float, at least 0 | Mean time to repair a removed LRU, from its removal to its return to the shelf, when a spare of the SRU it needs is in stock; may be 0. The model adds the wait for a spare SRU, so a measured turnaround time, which has it, would count it twice. |
| `srus` | list of at least one `SRU` | `sru_name`, `demand_rate` of its removals, its `repair_turnaround_time` (above 0), from its removal from the LRU to its return to the workshop's shelf, and `unit_price` of one spare. Names are unique and differ from `item_name`, since each names a stock column of the result. The LRU's demand rate is not a field: it is the SRUs' added up. |
| `cost_cap` | float, above 0 | Only solutions costing at most this are computed. |
| `approximation` | `vari-metric` (default) or `metric` | The distribution taken for the number of LRUs in repair (see `lru_table`). |
| `number_of_systems` | int above 0, optional | Fleet size, used only for the `availability` column and its target lookups. |
| `start_at_pipeline_mean` | bool, default `False` | Whether the table starts at the mean of each of its pipelines, rounded down, instead of at no stock (see the range below). |

## Raw input (`raw_schema.py`)

`SingleSiteSingleLRUMultiSRURawInput` and `resolve()`. As tables it is
three sheets:

- `items` — exactly one `ItemRawInput` row, the LRU:
    - `item_name`, `unit_price`, `repair_turnaround_time_sru_in_stock` and
      `repair_turnaround_time_sru_in_stock_unit`. The first two are columns
      that Models 1 to 3 have on their `items` sheet; the repair time is
      another one than their `repair_turnaround_time`, since it leaves out the
      wait for a spare SRU, and may be 0.
    - Optionally its demand rate, in any of Model 1's four ways, with
      Model 1's column names, units and meaning. It is needed only when an
      SRU gives its share of the LRU's removals. `gives_demand_rate()`
      says whether one way is complete, `as_model_1()` turns the row into
      Model 1's raw input (with placeholder repair time and price), and
      `demand_rate_per_day()` is Model 1's `demand_rate_from_path` on its
      first complete way.
    - `number_of_systems` is the fleet the LRU is installed across, and
      `quantity_per_system` the LRU's units on each system.
    - `start_at_pipeline_mean` holds for the LRU and its SRUs.
- `srus` — one `SRURawInput` row per SRU: `sru_name`, `unit_price`,
  `repair_turnaround_time` and its unit, and the SRU's demand rate in one of
  two ways (`INPUT_PATHS`, below).
- `settings` — one row: `cost_cap`; `approximation`, read in any letter
  case; `number_of_systems`.

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU; `item` when blank. | — |
| `items` | `unit_price` | Price of one spare LRU (required). | price |
| `items` | `repair_turnaround_time_sru_in_stock` | Mean time to repair a removed LRU, from its removal to its return to the shelf, when a spare of the SRU it needs is in stock; may be 0. The model adds the wait for a spare SRU, so a measured turnaround time, which has it, would count it twice (required). | `repair_turnaround_time_sru_in_stock_unit` |
| `items` | `repair_turnaround_time_sru_in_stock_unit` | Time unit of `repair_turnaround_time_sru_in_stock`. | time unit |
| `items` | `demand_rate` | Removals of the LRU; needed only for SRUs given by `share_of_lru_removals`. | per `demand_rate_time_unit` |
| `items` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `items` | `operating_hours_per_system` | Operating hours per system. | hours per `operating_hours_time_unit` |
| `items` | `operating_hours_time_unit` | Time unit of `operating_hours_per_system`. | time unit |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) of the LRU on one system, in operating hours. | operating hours |
| `items` | `mtbr_calendar_time` | Mean time between removals (MTBR) of the LRU on one system, in calendar time. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals of the LRU per 1,000 operating hours. | per 1,000 operating hours |
| `items` | `quantity_per_system` | Units of the LRU installed on each system; 1 when blank. It enters no rate, only the `precompute` warning that the availability takes the units as one (see the range). | units |
| `items` | `start_at_pipeline_mean` | TRUE to start the table at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `items` | `number_of_systems` | Fleet size the LRU is installed across. | systems |
| `srus` | `sru_name` | Label of the SRU (required). | — |
| `srus` | `unit_price` | Price of one spare of this SRU (required). | price |
| `srus` | `repair_turnaround_time` | Mean time from the removal of this SRU from the LRU to its return to the shelf of the same workshop, every wait in between included: the model adds none (required). | `repair_turnaround_time_unit` |
| `srus` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `srus` | `demand_rate` | Removals of this SRU from the LRU, if known. | per `demand_rate_time_unit` |
| `srus` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `srus` | `share_of_lru_removals` | Fraction of the LRU's removals in which this SRU is the one to replace (above 0, at most 1). | fraction |
| `settings` | `cost_cap` | `C^max`; when blank, see `resolve()`. | cost |
| `settings` | `approximation` | `vari-metric` (default) or `metric`. | — |
| `settings` | `number_of_systems` | Fleet size, for availability targets; when blank, the `items` sheet's. | systems |

`SRURawInput.INPUT_PATHS`:

| Target field | Path | Columns | Demand rate |
|---|---|---|---|
| `demand_rate` of the SRU | `direct` | `demand_rate` | as given |
| `demand_rate` of the SRU | `share` | `share_of_lru_removals` | the fraction of the LRU's removals in which this SRU is the one to replace, times the LRU's demand rate from the `items` sheet |

The LRU's own demand rate on `items`, when given, is by Model 1's four paths
(Model 1's `INPUT_PATHS`). Every path gives the LRU's removals as the workshop
receives them, all installed units together: `quantity_per_system` does not
enter the rate. Every removal that sends a unit to the workshop counts,
scheduled ones included, since each needs a spare; a mean time between
failures (MTBF) is another figure. Models 8 and 9 read their `mtbr_hours` and
`removals_per_1000_hours` (Model 8 also `mtbr_calendar_time`) per installed
unit, as their sources define them, so where a part has more than one unit per
system (`quantity_per_system` above 1) the same column means a different rate
to them.

Validation refuses repeated SRU names, an SRU named like the LRU, and an
SRU whose rate comes from its share when the `items` sheet gives the LRU no
demand rate (`missing_lru_demand_rate`, reported on the `srus` sheet).
`SRURawInput.path_checks(lru_rate)` records which way gave an SRU's rate,
and warns when its other way is complete and more than 1% away, or cannot
be computed.

### `sru_demand_rates(raw)`

Gives every SRU's rate per day.

### `resolve(raw)`

`resolve()` converts every time to days and every rate to per day. When
`cost_cap` is omitted it is the cost of Model 1's `default_max_stock_level`
of spare LRUs for the LRU's pipeline with no SRU stock. When
`number_of_systems` is omitted on `settings`, it is the `items` sheet's.

## Computation (`compute.py`)

The cost cap is applied with a tolerance: a solution costing no more than
a billionth of a spare of the cheapest kind (`COST_CAP_TOLERANCE`, Model
3's) over `cost_cap` is within it.

The efficient curve is the source's heuristic, and the SRU stocks it
computes are only those of the efficient SRU solutions, whatever the LRU
stock. It can miss efficient solutions in two ways:

- With unequal SRU prices, Model 2's marginal allocation gives only the
  points of the SRUs' own convex hull, and the best whole-unit SRU stock
  for a budget is often not one of them. Most misses found by enumerating
  every stock of small cases are of this kind.
- Under VARI-METRIC, the best SRU stock can depend on the LRU stock, which
  the source assumes it does not. Under METRIC that assumption holds: the
  best SRU stock for a given SRU cost is the same whatever the LRU stock.

A point the curve marks efficient can then lie above the boundary of all
solutions. The tests keep one such case.

The tests also compare the curve with another heuristic, a single greedy
pass, which is not part of the package: from no stock, it buys one spare at a
time, of the LRU or of an SRU, each time the one that lowers the LRU's
expected backorders most per unit of cost given the stocks so far. Near the
cost cap it has two endings. With *stop* it ends when the spare it chooses
would cross the cap, as the SRU sequence here does. With *skip* it goes on
with the best spare that the cap still pays for. Both heuristics are held to
every stock within the cap. Each row is of 300 random cases.

What the pass finds that the curve lacks:

| Distribution, SRU prices | Ending | Pass leaves the SRU sequence | Pass below the curve | Median, largest drop | Pass undominated | Missed vertices that the pass finds |
|---|---|---|---|---|---|---|
| `metric`, equal | stop | 0 | 0 | — | 0 | 0 of 0 |
| `metric`, equal | skip | 0 | 0 | — | 0 | 0 of 0 |
| `metric`, unequal | stop | 7 | 6 | 0.8%, 39.6% | 7 | 6 of 101 |
| `metric`, unequal | skip | 68 | 49 | 4.7%, 42.4% | 57 | 40 of 101 |
| `vari-metric`, equal | stop | 16 | 15 | 4.4%, 16.7% | 15 | 17 of 48 |
| `vari-metric`, equal | skip | 23 | 22 | 3.1%, 16.7% | 22 | 23 of 48 |
| `vari-metric`, unequal | stop | 26 | 26 | 4.1%, 68.9% | 26 | 37 of 137 |
| `vari-metric`, unequal | skip | 85 | 68 | 5.2%, 68.9% | 77 | 70 of 137 |

- The pass leaves the SRU sequence when it reaches an SRU stock that is not
  in `sru_solutions`.
- It is below the curve when one of its solutions has fewer expected
  backorders than the curve's boundary at the same cost, which is level past
  the curve's last efficient point. The drop is relative to that boundary,
  the largest of each case.
- It is undominated when no row of `analytic_efficient_curve` has as few
  expected backorders as one of its solutions for as little cost.
- A vertex is one of the boundary of every stock within the cap. A set of
  solutions misses it when the set's own boundary lies above it there. The
  last column is of the vertices that the curve misses.

Cases in which a set of solutions misses a vertex:

| Distribution, SRU prices | Ending | The curve | The pass alone | The curve and the pass | The pass's SRU stocks in place of the sequence | The pass's SRU stocks and the sequence |
|---|---|---|---|---|---|---|
| `metric`, equal | stop | 0 | 195 | 0 | 72 | 0 |
| `metric`, equal | skip | 0 | 174 | 0 | 29 | 0 |
| `metric`, unequal | stop | 84 | 228 | 81 | 131 | 80 |
| `metric`, unequal | skip | 84 | 200 | 56 | 77 | 55 |
| `vari-metric`, equal | stop | 30 | 186 | 19 | 69 | 14 |
| `vari-metric`, equal | skip | 30 | 168 | 14 | 24 | 9 |
| `vari-metric`, unequal | stop | 102 | 219 | 85 | 110 | 79 |
| `vari-metric`, unequal | skip | 102 | 191 | 58 | 58 | 52 |

- In the last two columns each SRU stock that the pass reaches is taken with
  every LRU stock that the cap leaves for it, as the curve does with each
  step of its sequence.
- All but the drops and the vertices are numbers of cases. A relative
  difference of up to a billionth counts as none.
- The cases have 2 or 3 SRUs, with prices of 1 to 4, demand rates of 0.1 to 1
  and repair times of 0.5 to 4. The LRU's price is 2 to 6 and its own repair
  time 0 to 2, and the cap is 8 to 24. Other ranges give other counts.

So the pass finds solutions that the curve lacks, in far more cases with
unequal SRU prices when it spends what is left under the cap (*skip*). Alone
it misses a vertex in more cases than the curve does, in every row. Its SRU
stocks in place of the sequence do so too with *stop*. With *skip* they miss
one in fewer cases than the curve, but for METRIC with equal prices, where the
curve misses none.

Under METRIC with equal SRU prices the pass buys the SRUs in the order of
`sru_solutions`, in every case. With unequal prices it need not: the best SRU
stock for a given SRU cost does not depend on the LRU stock, but the ranking
of the next spares per unit of cost can. The LRU's expected backorders fall
less than in proportion to the SRUs', so one dear spare that lowers the SRUs'
backorders a lot can rank first for the SRUs alone and behind a cheaper spare
once LRUs are in stock. The tests keep one such case, in which the cap plays
no part.

### `max_sru_stock(params)`

For each SRU, the most spares of it alone within the cap.

### `lru_spares_within(params, sru_cost)`

The most spare LRUs the cap still pays for after `sru_cost` spent on SRUs;
negative when that alone is over the cap.

### `lru_stock_column(params)`

The name of the LRU's stock column.

### `lru_demand_rate(params)`

The SRUs' demand rates added up.

### `sru_tables(params, *, raised_precision=False, least_stocks=None)`

Model 1's `backorder_table` for each SRU's pipeline, for every stock up to
one past `max_sru_stock`: the allocation can then take the step that
crosses the cap, which ends the source's sequence, instead of skipping an
SRU whose table ran out. Its `expected_backorders` and
`backorder_variance` are the SRU's backorders' mean and variance. SRUs with
the same pipeline and stock range share one table (Model 1's
`backorder_tables`).

### `sru_solutions(params, *, raised_precision=False, least_stocks=None)`

The efficient SRU solutions: Model 2's `efficient_solutions` on
`sru_tables`, for every step whose SRU cost is within the cap. One row per
step (index `sru_step`, step 0 buying nothing), with columns:

- one `stock_level_<sru_name>` per SRU;
- `sru_purchased` and `marginal_value`, Model 2's `item_purchased` and
  quotient;
- `cumulative_cost`, the SRU stock's cost;
- `expected_backorders` and `backorder_variance`, the SRUs' added up, read
  from the tables.

With `least_stocks`, a stock by SRU name (0 for one left out), step 0 is
those stocks at a cost of 0, no solution holds less of an SRU, and
`cumulative_cost`, `cost_cap` and `max_sru_stock` count what is above them.
`sru_tables`, `sru_steps` and `step_1_work` take the same argument, which
Model 5 passes on; this model's own input has no such column, and its LRU
stock always starts at 0.

### `sru_steps(params, tables, *, least_stocks=None)`

`sru_solutions` from given `sru_tables`, before its sums are rounded to
doubles: at raised precision they keep the tables' `Decimal` values. Model
5 calls it for its depot.

### `lru_table(params, sru_ebo, sru_vbo, max_stock_level, *, sru_stocked, raised_precision=False)`

The LRU's backorder table for every LRU stock up to `max_stock_level`,
given the SRUs' summed expected backorders and variance, and the name of
the distribution taken for the number of LRUs in repair. That number's
mean and variance come from the LRU's own repair pipeline and the SRUs'
summed backorders. The distribution:

- Poisson under `metric`, and under `vari-metric` when no SRU is stocked:
  Model 1's `backorder_table` with the LRU's demand rate and the mean
  divided by it as the time.
- Negative binomial (Model 3's `negative_binomial_table`) under
  `vari-metric` when an SRU is stocked.
- Poisson again, the negative binomial's limit, where the SRUs' backorder
  variance does not come out above their mean although an SRU is stocked.
  The source's analysis has it above, but as doubles the two are equal where
  the SRU stocks are so deep that both are at or below the smallest doubles
  (a stock of 176 at a mean of 1, 372 at 20), or where the SRUs' pipelines
  are a tiny fraction of a unit. The excess is then 0 to a double, and the
  backorders it could change are far below any that matter. The
  variance-to-mean ratio less 1 is formed from the SRUs' values alone, so
  that a great many LRUs in repair do not round it away.
- Empty (Model 3's `empty_pipeline_table`) where the mean divided by the
  demand rate is not positive as a double: only with no LRU repair time
  and the SRUs' backorders at or below zero in the arithmetic used
  (`postcheck` reports it).

### `restricted_curves(params, *, raised_precision=False, least_stocks=None)`

For each SRU solution in turn, a table over every LRU stock the cap leaves
for it, from 0 up (a generator), or from `least_stocks`, by the LRU's and
SRUs' names, counting the cost of what is above them. Columns:

- `stock_level_<item_name>` and one `stock_level_<sru_name>` per SRU;
- `sru_step`, the SRU solution's step;
- `cumulative_cost`, and `expected_backorders`, the LRU's;
- `sru_expected_backorders` and `sru_backorder_variance`, the SRU
  solution's sums;
- `lru_distribution`: `poisson`, `negative binomial` or `empty`;
- with `number_of_systems`, `availability` after `expected_backorders`:
  the expected share of systems up. A system carries one LRU, so every LRU
  backorder is an empty slot on a system of its own, and at most the N
  systems are down; an SRU backorder delays the repair of an LRU and holds
  down no system itself. The expected systems down are `EBO_0(s_0) -
  EBO_0(s_0 + N)`, in whichever distribution `lru_table` took (Model 1's
  `backorder_table` for a Poisson pipeline). In doubles the levels N above
  the table's are summed from their own definitions
  (`logistics_optim.tails.share_up`), so the cost does not grow with N; at
  raised precision the table's recursions are continued N stock levels
  past it, keeping only the values they need
  (`logistics_optim.availability.expected_backorders_beyond`,
  `systems_down_from_backorders`). The column is `1 - ` that `/ N`, in
  [0, 1], and above `1 -
  expected_backorders / number_of_systems` where the pipeline can hold
  more LRUs than there are systems.

### `efficient_curve(restricted)`

The core algorithm's last step. It takes the restricted curves, not the
schema, so it runs on tables computed any other way. It keeps every point,
sorted by cost and, among equal costs, by expected backorders (index
`solution`), and adds `efficient`: whether the point lies on the
southwestern boundary of the convex hull of all of them, a vertex or on an
edge (Model 3's `southwest_boundary`).

### `analytic_efficient_curve(params, *, raised_precision=False)`

`efficient_curve(restricted_curves(params))`; this is `SPEC.core_table`.
It has every computed solution, not only the efficient ones, and with
`number_of_systems` the restricted curves' `availability`.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Re-exported unchanged from Model 1.

### `basket_for_availability_targets(table, availability_targets)`

Model 1's function of the same name on the full table's `availability`,
with its `stock_level` column renamed to `solution`: for each target, the
cheapest computed solution that meets it, which need not be efficient.

## Range, precision and checks

With `start_at_pipeline_mean` on, each SRU starts at the mean number of its
units in repair, its demand rate times its repair time, and the LRU at the
mean number in repair when no SRU is waited for, its demand rate times its
own repair time, each rounded down.

That stock is bought: `cumulative_cost` counts it in every row, and so do the
limits on the cost. The solutions are the source's heuristic's from there on.
Solutions with less stock at any place are not listed, and one of them may
meet a target for less: where the first row already meets one,
`logistics_optim.pipeline_start.restart_below_start` gives the input to
compute the table again from without the option. Nothing checks a target met
only further down.

Where the start costs `cost_cap` or more, the table starts as with the option
off. `precompute` then records a `warning` naming the limit, and otherwise an
`info` check with the number of spares bought for the start and their cost.
`table_rows` and `work` count from the start.

With a `quantity_per_system` above 1 the installed LRUs are one pooled
item: the LRU's demand rate, as given, is that of all of them, and an LRU
backorder is a unit missing from any system. `availability` is still the
expected share of systems up with every LRU backorder an empty slot on a
system of its own. It is therefore not the share of systems with all their
units installed: two units missing from the same system hold down one
system, not two. This is a mild limitation: the table is computed, and
`precompute` records a `warning` for each item with a quantity above 1
when the input gives `number_of_systems` (without it there is no
availability column). With a `quantity_per_system` of 1, the default,
nothing changes.

Deep in the SRU sequence, where two SRUs' next steps lower the expected
backorders per unit of cost by the same amount up to a unit in the last
place, rounding decides which SRU is bought next. The values and the
efficient flags are not affected; only the stock vectors of points that are
not efficient can differ from an exact computation.

### `pipeline_means(params)`

Gives the largest mean each pipeline has: the LRU's with no SRU stock, and
each SRU's.

- In doubles every row of every table is summed from its definition
  (`logistics_optim.tails`), which keeps its relative precision at any mean
  and any stock, but for the SRUs' variance less their mean, as Model 3's
  for its depot: on the example every row is within about `1e-14` of its
  own size, and with the default `cost_cap`, whose SRU stocks go far
  beyond their pipelines, no value is negative.
- With `raised_precision=True` the computation runs in 50-digit decimal
  arithmetic (`DECIMAL_DIGITS`): the SRU and LRU tables follow by the
  source's recursions and keep their `Decimal` values, as do the SRUs'
  sums, and the results are rounded to doubles. The LRU's pipeline time is
  passed to Model 1's `backorder_table` as a double, so it carries a
  relative error of about `1e-16` either way. Far beyond a pipeline's mean
  the recursions lose their digits, as Model 1's do, where doubles keep
  theirs: with the example's input and the default `cost_cap` about half
  of the rows then have `sru_expected_backorders` slightly below zero
  (`-1e-46` at most), the order in which SRUs that deep are bought is
  residue, and the table has 29,267 rows over 886 SRU stocks, against
  19,602 over 464 in doubles. `postcheck` warns, and says that doubles
  resolve them.
- A mean that is not a finite double is refused, and at raised precision
  one above `1e49` (`logistics_optim.precision.DECIMALS_RESOLVE_UP_TO`),
  where 50 digits do not resolve the recursions' subtractions:
  `check_computable` raises `ValueError` naming the LRU or the SRU, before
  anything is computed.
- The table has a row per SRU solution and LRU stock, so its size grows
  with the square of `cost_cap`: the example's 802 rows take about 0.2
  seconds in version 0.28.4.
- The default `cost_cap` (when the raw input leaves it blank) can give
  tens of thousands of rows when the SRUs are much cheaper than the LRU,
  the usual case: on the example's input it gives about 20,000. A caller
  with a bound on the rows should give `cost_cap`, and can check
  `table_rows` first.

### `raised_precision_needed(params, *, raised_precision=False)`

Whether the computation runs in decimal arithmetic: only when
`raised_precision` asks for it.

### `check_computable(params, *, raised_precision=False)`

Raises the `ValueError` above. `analytic_efficient_curve`,
`restricted_curves`, `sru_solutions` and `precompute` call it.

### `precompute(raw, params, *, raised_precision=False)`

Records, when `raw` has them, Model 1's input path checks for the LRU's
demand rate (when it gives one) and each SRU's path checks, and a
`warning` when the SRUs' rates add up to more than 1% away from the LRU's
own: the SRUs' sum is used. Then the `quantity_per_system` warning of the range above (`logistics_optim.availability.pooled_units_checks`), the checks of the start at the pipelines' means, one `info` check saying the computation
runs in doubles, with the largest pipeline mean, or, when asked, in
decimal; and an `info` check naming the approximation.

### `postcheck(params, table, *, raised_precision=False)`

Gives a `warning` for each of:

- `expected_backorders`, `sru_expected_backorders` or
  `sru_backorder_variance` below zero;
- `expected_backorders` going up with the LRU stock on one SRU solution's
  curve;
- under `vari-metric`, rows where an SRU is stocked but
  `sru_backorder_variance` is below `sru_expected_backorders` by more than
  rounding, which the source rules out (Model 3's `variance_below_mean`);
- `availability` outside [0, 1], or below `1 - expected_backorders /
  number_of_systems` by more than rounding
  (`logistics_optim.availability.availability_findings`).

It suggests raised precision when the table was computed in doubles, and
gives one `info` check when it finds nothing. It also records the rows where
the LRU's pipeline was taken as empty: `info` in doubles, where its mean is
below the smallest positive double, and a `warning` at raised precision,
whose recursions lose it sooner.

### `table_rows(params, *, raised_precision=False)`

An upper bound on the rows of `analytic_efficient_curve`, computed without
it and without a loop over the cap: the k-th SRU solution costs at least k
of the cheapest SRU, which bounds the LRU stocks left for it. On the
example it is about 3 times the actual number.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps `analytic_efficient_curve` takes at
that precision, in Model 1's unit, known without running it:

- `RUN_WORK` (3,000);
- `step_1_work(params, *, in_decimal, least_stocks=None)`: Model 1's table for each SRU
  (`sru_levels` gives the prices and the levels the tables hold), and
  Model 2's allocation over them for at most Model 2's `allocation_steps`
  steps, each also summing every SRU's EBO_i and VBO_i (`STEP_SRU_WORK`,
  15 per SRU);
- for each SRU solution, `CURVE_WORK` (400) and `CURVE_SRU_WORK` (40) per
  SRU, and the LRU's table: with B of the cap left, at most B / c_0 + 2
  rows (Model 1's `SUMMED_ROW_WORK`, or `DECIMAL_TABLE_ROW_WORK` in
  decimals), each a point of the efficient curve (`POINT_WORK`, 3, and
  `POINT_SRU_WORK`, 0.5 per SRU column), and in doubles the stock levels
  beyond its rows it reads (`logistics_optim.tails.levels_beyond`, with
  `lru_pipeline_bounds`, the LRU's least mean and largest
  variance-to-mean ratio at any SRU stock the cap pays for). With
  `number_of_systems` N each curve costs `AVAILABILITY_CURVE_WORK`
  (100) more, each row Model 1's `AVAILABILITY_ROW_WORK`, and in doubles
  the levels N above the rows as much again, or in decimals the recursion
  continued N stock levels (Model 1's `CONTINUED_ROW_WORK` each). Model 2's
  `sum_over_states` bounds the sum over the solutions.
- With mixed SRU prices the bound can be several times the run: Step 1
  buys the SRUs that cut backorders most per unit of cost first, where the
  bound takes the cheapest first.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Each SRU solution's curve as a thin line, the efficient points joined as
the efficient curve.

### `plot_stock_levels_by_item(table)`

Model 2's function of that name over the efficient rows: the LRU's and
each SRU's stock along the curve.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (an engine on a civil fleet
  of 24 aircraft with three SRUs, the 80% target needing spare engines and
  spares of every SRU), the one in
  `examples/single_site_single_lru_multi_sru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_curve`), with the `items`, `srus`
  and `settings` sheets above.

Several LRU types, and a depot with several sites, are not covered here.
