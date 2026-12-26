# Model 2: one site, several LRU

`n` independent repairable line-replaceable units (LRUs) at one site,
allocated spares via the Marginal Allocation Algorithm. This file documents
the code in this directory — how to use the schemas and what each function
computes.

## Final input (`schema.py`)

`SingleSiteMultiLRUInput`. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `items` | list of at least 2 `LRUItem`, unique `item_name`s | The LRUs, one `LRUItem` each (below). |
| `cost_cap` | float, above 0 | `C^max`, stops the allocation algorithm; it counts what is bought, not the existing quantity. |
| `number_of_systems` | int above 0, optional | Shared: the systems, which the `availability` column takes to carry one unit of every item whatever the raw input's `quantity_per_system` (see the range below); the allocation does not use it, only that column and its target lookups. |

`LRUItem`, one LRU's parameters — the same fields as Model 1's final
schema, minus `number_of_systems` (that's shared, not per-item), and the
existing quantity:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text | Label for this LRU in tables and plots. |
| `demand_rate` | float, above 0 | `lambda_j`, removals per time unit. |
| `repair_turnaround_time` | float, above 0 | `T_j`, in the time unit of `demand_rate`. Mean time from the removal of a unit to its return to the shelf, every wait in between included: the model adds none. |
| `unit_price` | float, above 0 | `c_j`, the price of one spare. |
| `max_stock_level` | int, at least 0 | How far to tabulate this item. |
| `existing_quantity` | int, at least 0, default 0, at most `max_stock_level` | The spares already owned, where the table starts. |
| `start_at_pipeline_mean` | bool, default `False` | Whether this item starts at the mean of each of its pipelines, rounded down, instead of at the existing quantity (see the range below). |

## Raw input (`raw_schema.py`)

`SingleSiteMultiLRURawInput` + `resolve()`: `items` is a list of `ItemRawInput`
(one per LRU), Model 1's own `SingleSiteSingleLRURawInput` with
`existing_quantity` after its columns — reuses its demand-rate derivation and
unit conversion unchanged, once per item. As tables, the raw input is two
sheets: `items`, one row per LRU with Model 1's columns and
`existing_quantity`, and `settings`, a single optional row holding `cost_cap`
and `number_of_systems`. A time unit is one of `hour`, `day`, `week`, `month`,
`year`, `day` when blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU; must differ between rows (`repeated_item_name`). | — |
| `items` | `demand_rate` | Removals of the item, if already known. | per `demand_rate_time_unit` |
| `items` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `items` | `operating_hours_per_system` | Operating hours per system. | hours per `operating_hours_time_unit` |
| `items` | `operating_hours_time_unit` | Time unit of `operating_hours_per_system`. | time unit |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) on one system, in operating hours. | operating hours |
| `items` | `mtbr_calendar_time` | Mean time between removals (MTBR) on one system, in calendar time. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals per 1,000 operating hours. | per 1,000 operating hours |
| `items` | `quantity_per_system` | Units of the item installed on each system; 1 when blank. It enters no rate, only the `precompute` warning that the availability takes the units as one (see the range). | units |
| `items` | `number_of_systems` | Fleet size the item is installed across, for its demand-rate paths. | systems |
| `items` | `repair_turnaround_time` | Mean time from the removal of a unit to its return to the shelf, every wait in between included: the model adds none (required). | `repair_turnaround_time_unit` |
| `items` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `items` | `unit_price` | Price of one spare (required). | price |
| `items` | `max_stock_level` | The item's tabulation horizon; Model 1's default, or `existing_quantity` if that is more, when blank. One below `existing_quantity` is refused (`stock_above_horizon`). | stock level |
| `items` | `existing_quantity` | Spares already owned; the table starts from them and buys more; 0 when blank. | units |
| `items` | `start_at_pipeline_mean` | TRUE to start this item at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `settings` | `cost_cap` | `C^max`, for what is bought; auto-computed if omitted (see `resolve()`). | cost |
| `settings` | `number_of_systems` | Shared fleet size, for the availability column and targets. | systems |

Each row of `items` gives its demand rate by one of Model 1's input paths
(Model 1's `INPUT_PATHS`, with its column names, units and meaning):

| Target field | Path | Columns |
|---|---|---|
| `demand_rate` of the item | `direct` | `demand_rate` |
| `demand_rate` of the item | `derived` | `operating_hours_per_system`, `mtbr_hours`, `number_of_systems` |
| `demand_rate` of the item | `calendar` | `mtbr_calendar_time`, `number_of_systems` |
| `demand_rate` of the item | `removal_rate` | `operating_hours_per_system`, `removals_per_1000_hours`, `number_of_systems` |

Every path gives the item's removals as the workshop receives them, all
installed units together: `quantity_per_system` does not enter the rate. Every
removal that sends a unit to the workshop counts, scheduled ones included,
since each needs a spare; a mean time between failures (MTBF) is another
figure. Models 8 and 9 read their `mtbr_hours` and `removals_per_1000_hours`
(Model 8 also `mtbr_calendar_time`) per installed unit, as their sources
define them, so where a part has more than one unit per system
(`quantity_per_system` above 1) the same column means a different rate to
them.

### `resolve(raw)`

Resolves each item with Model 1's `resolve()` (a validation error is reported at
that item, as one of the raw input would be; a `ValueError`, such as a
pipeline that is not finite, names the item) and returns
`SingleSiteMultiLRUInput`. An omitted `max_stock_level` is Model 1's
default or the item's `existing_quantity`, the larger. An omitted `cost_cap` is
the cost of buying every item from its `existing_quantity` up to its
`max_stock_level` (`logistics_optim.names.default_cost_cap`), or the
cheapest `unit_price` where that is 0: with every item at its
`max_stock_level` (every one 0 and nothing already owned included) the table is
step 0 alone. A default that is not a finite
number, an item's own cost or their total, is refused with a `ValueError`
naming the item, or saying that the total is not finite, and suggesting
`cost_cap` or a lower `max_stock_level`.

## Computation (`compute.py`)

### `item_tables(params, *, raised_precision=False)`

Each item's own Model 1-shaped `backorder_table` (items are independent,
so this is literally Model 1 applied per item — including its range and
precision: an item is tabulated in doubles at any finite `demand_rate *
repair_turnaround_time`, every row computed from its definitions). Items of one
pipeline (the same product and `max_stock_level`) share one computed
table (Model 1's `backorder_tables`). With `raised_precision`, every item
is tabulated in decimal arithmetic and its table keeps the unrounded
`Decimal` values, and an item above `1e49` raises `ValueError` before any
item is tabulated.

### `efficient_solutions(item_tables, cost_cap, number_of_systems=None, *, least_stocks=None)`

The core Marginal Allocation Algorithm. Takes tables directly (not the
schema), so the same function runs on analytic or simulated item tables.
Returns one row per step: `item_purchased`, `marginal_value` (the canceled
quotient), `cumulative_cost`, `expected_backorders`, and one
`stock_level_<item_name>` column per item; with `number_of_systems`, also
`availability` right after `expected_backorders` (`step_availability`),
which the allocation itself does not read. Step 0 is no stock, or
`least_stocks`, a stock by item name (0 for an item it leaves out; one for
an item without a table, or beyond its table's last row, is a `ValueError`).
The steps then go on from there, as they do from that stock in the middle of
the list that starts at none: no step holds less of any item, the
`stock_level_<item_name>` columns are the whole stock, and `cumulative_cost`
and `cost_cap` count what is bought above it. Models 3 to 5 (and Models 10 and 11, through Models 3 and 5) call it over
their sites' or SRUs' tables without `number_of_systems`.
Of equal quotients the first item's goes first. From double tables, where
there are many quotients to compare (`SORTED_FROM`), the steps are found by
one sort of the items' quotients instead of a search at every step, and are
the same ones, bit for bit.
`expected_backorders` is the items' own expected backorders at the step's
stock levels, added up afresh at every step, (2.2), not the running total
of Step 2: that one subtracts a backorder probability a step and keeps the
rounding of its first values, so that far down the list it has no correct
digit and can end below zero. From double tables the sum is rounded once
(`logistics_optim.precision.rounded_sum`), so it is within a few units in
the last place of the tables' own precision and never goes up; from the
`Decimal` tables of `item_tables(raised_precision=True)` it is taken in 50
digits. The returned table holds doubles either way.

### `step_availability(item_tables, table, number_of_systems)`

The availability at each step of an `efficient_solutions` table: each
item's `expected_backorders` at its stock in that step, read from its
table, put through `logistics_optim.availability.aircraft_availability`,
the Aircraft Availability Model's product (O'Malley 1983, equations (2.1)
and (2.5); Sherbrooke's form) `prod_j (1 - EBO_j(s_j) / (N * Z_j)) **
Z_j` with `N = number_of_systems` and every `Z_j = 1`. The step's
`expected_backorders` is not enough: two backorders on the same system
hold down one system, so `1 - expected_backorders / number_of_systems`
would understate the systems up, and the product is at or above it. The
formula assumes each item's backorders are spread at random over the
systems, independently of the other items' (as the items' pipelines are),
and that no part is moved from one system to another (no
cannibalization). The formula comes from O'Malley, not from Section 2 of
the paper, whose allocation minimizes the total expected backorders: the
allocation is the paper's, and the column only measures its steps.

Where some item's expected backorders exceed `number_of_systems`, its
factor `1 - EBO_j / N`, the probability that a system has the item, would
be negative (and two such factors would make a positive product of them):
the availability is NaN there. Those steps are the first ones, as an
item's expected backorders only fall with its stock, and no availability
target is met at them.

### `analytic_efficient_solutions(params, *, raised_precision=False)`

Convenience wrapper: `efficient_solutions` of the `item_tables`, with the
input's `cost_cap` and `number_of_systems`, from the items' `existing_quantity`,
or with `start_at_pipeline_mean` their pipelines' means;
this is `SPEC.core_table`.

### `least_levels(least_stocks, places)`

A `least_stocks` argument made whole, for the functions of Models 2 to 5
that take one: a stock for each of `places`, 0 where none was given.
`ValueError` for one given elsewhere, or below 0.

### `optimal_solution(table, backorder_cost)`

The efficient solution for a given cost-per-shortage `q`.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Re-exported unchanged from Model 1 (generic over
`expected_backorders`/`cumulative_cost` columns).

### `basket_for_availability_targets(table, availability_targets)`

Model 1's function of the same name on the table's `availability`, with
its output's `stock_level` column renamed to `step` (Model 2 has no single
scalar stock level; see the per-item columns on `table` instead). For each
target it is the first step of the paper's allocation (by total expected
backorders) that reaches it, not the cheapest stock that does: the
allocation does not aim at this availability, and a model that allocates
by the availability itself (the Aircraft Availability Model's) can reach
the same target for less. With three items of `lambda_j * T_j` 3, 1 and
0.5 at costs 1, 5 and 2 and 4 systems, the 80% target's step costs 12,
while stocks (4, 1, 1) reach it for 11.

## Range, precision and checks

With `start_at_pipeline_mean` on, an item starts at the mean number of its
units in repair, its demand rate times its repair time, rounded down. An item
starts from its existing quantity at a place where that is more, and the items
with the option off start there.

That stock is bought: `cumulative_cost` counts it in every row, above the
existing quantity, and so do the limits on the cost. From there the allocation
goes on as from the same existing quantity. Solutions with less stock at any place
are not listed, and one of them may meet a target for less: where the first
row already meets one, `logistics_optim.pipeline_start.restart_below_start`
gives the input to compute the table again from without the option. Nothing
checks a target met only further down.

An item whose start is above its `max_stock_level` starts as with the option
off. Where the others' starts together cost `cost_cap` or more, every item
starts as with its option off. `precompute` records a `warning` naming each
limit that a start is beyond, and, where some item does start at its means, an
`info` check with the number of spares bought for the start and their cost.
`table_rows` and `work` count from the start.

With a `quantity_per_system` above 1 an item's installed units are one
pooled item: its demand rate, as given, is that of all of them, and a
backorder is a unit missing from any system. `availability` is still the
product over items of `1 - EBO_j / N` (`aircraft_availability` with every
quantity 1, as `step_availability` computes it), which takes every system
to carry one unit of each item and every missing unit of an item to empty
a system's only slot. It is therefore not the share of systems with all
their units installed: two units missing from the same system hold down
one system, not two. This is a mild limitation: the table is computed, and
`precompute` records a `warning` for each item with a quantity above 1
when the input gives `number_of_systems` (without it there is no
availability column). With a `quantity_per_system` of 1, the default,
nothing changes.

Each item's range and precision are Model 1's (`item_tables` above).

An existing quantity that leaves an item more expected backorders than there are
systems is not refused: the availability is NaN on those steps, as at no
stock (`step_availability`). An existing quantity that already reaches a target
makes step 0, at a cost of 0, its basket.

### `precompute(raw, params, *, raised_precision=False)`

Every item's Model 1 checks, starting with the item's input path checks (at
raised precision with `decimal_values`, since the item tables keep their
`Decimal` values), then the `quantity_per_system` warning of the range above
(`logistics_optim.availability.pooled_units_checks`) for each item, then
`existing_quantity_checks`, those of the start at the pipelines' means and one
for the total; raises Model 1's `ValueError` for an item beyond its range, like
`item_tables` does.

### `existing_quantity_checks(held, costs="cumulative_cost and cost_cap", *, started=False)`

With any of the stocks `held` above 0, one `info` check: the table starts at
the existing quantity and no row holds less, the `costs` count what is bought
above it, and how many spares are held in all. With `started`, where some
item starts at its pipeline's mean, it does not say that the table starts at
the existing quantity. It names no item. Models 10
and 11 use it too.

### `postcheck(params, table, *, raised_precision=False)`

A `warning` for each value that rounding alone could give: a total of
`expected_backorders` below zero or going up, a negative `marginal_value`
(the paper's quotients are positive), an `availability` outside [0, 1]
(above 1 where an item's expected backorders came out below zero). In
doubles the tables and the total leave none on the inputs measured (700
random ones); a finding there suggests raised precision. At raised
precision, far past the items' default `max_stock_level`, the tables'
recursions leave some, and the finding says that doubles resolve them.
With none of these findings it gives one `info` check. When `availability` is NaN at some steps (see
`step_availability`), one more `warning` says at how many.

### `table_rows(params, *, raised_precision=False)`

The most rows `analytic_efficient_solutions` can have, without computing
it: step 0, and at most one step per stock level of every item above the
stock it starts from and at most
`allocation_steps` steps under `cost_cap` (the units the cap buys cheapest
first, plus the step that crosses the cap and one more for rounding).

It is `allocation_rows` of the input: 1 with every item at its
`max_stock_level`.

### `allocation_rows(prices, levels, cost_cap)`

That bound for any prices and numbers of units to buy; Model 9 uses it too.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps `analytic_efficient_solutions`
takes, in Model 1's unit, known without running it: `RUN_WORK` (1,000),
Model 1's `tables_work` for the items' tables (each distinct pipeline
once, from no stock whatever is already owned), and `allocation_work(steps, items,
in_decimal=...)` for the allocation: `STEP_WORK` (3) a step and
`QUOTIENT_WORK` (0.5), or `DECIMAL_QUOTIENT_WORK` (0.6) with `Decimal`
tables, per item and step, as every step compares the quotients of the
items (or, in doubles, sorts them once, within the same bound),
adds up their expected backorders and writes every item's stock.

- `allocation_steps(prices, levels, cost_cap)` bounds the steps. Each step
  buys one unit, and every step but the last ends below the cap, so there
  are at most as many as the units the cap pays for when the cheapest are
  bought first, plus the last; and no more than the tables hold. The
  algorithm itself may buy far fewer (it buys what cuts backorders most
  per unit of cost first), or about that many: once the backorder
  probabilities of cheap items are tiny, it goes on buying them at tiny
  quotients until the cap, as the source's procedure does.
- `sum_over_states(prices, levels, budget, (a, b, c))` is the same bound
  for a sum over the states of such a sequence of a + b B + c B^2, B being
  the budget left at a state: the state after k purchases has at most the
  budget less the k cheapest units' cost left. Models 4 and 5 use it for
  work that grows with what an SRU solution leaves of the cap.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Re-exported unchanged from Model 1.

### `plot_stock_levels_by_item(table)`

New: each item's stock level vs. cumulative cost, showing how the
algorithm spreads the budget across items. Up to 10 items, each has its
own color and legend entry. Above 10, only the 10 items with the highest
stock anywhere in the table do (of equal ones, the earlier column); the
others are the thin light gray lines behind them, under one legend entry
that counts them. Every item's stock is in the table, in its
`stock_level_<item>` column.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (three items, two
  given by fleet and reliability figures, one by its demand rate), the
  one in `examples/single_site_multi_lru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_solutions`; `table_rows`,
  `precompute` and `postcheck` are the functions above), with the `items`
  and `settings` sheets above.
