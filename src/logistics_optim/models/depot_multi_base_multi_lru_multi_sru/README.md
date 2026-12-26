# Model 11: a central depot and several bases, several LRU, each with its SRUs

Several types of repairable item ("LRUs"), each with its own shop-replaceable
units ("SRUs"), used at several bases, with one budget for the spares of all
of them. Every removed LRU needs exactly one of its SRUs replaced. The bases
hold spare LRUs but no workshop: a removed LRU goes to the central depot,
whose workshop repairs it by fitting a spare of the SRU it needs and repairs
the SRU itself. An LRU with its SRUs is a family, and each family alone is
Model 5. The result is a list of steps: which family to buy for next, and the
stock of every LRU at the depot and at every base, and of every SRU, after
each step. This file documents the code in this directory — how to use the
schemas and what each function computes.

The model combines Model 5 (each family's curve, by the source's three
steps) with Model 10 (the total curve from the families' segments) and
reuses their functions. Only the METRIC approximation is offered, as in
Model 5.

## Final input (`schema.py`)

`DepotMultiBaseMultiLRUMultiSRUInput`, every time in the time unit of the
demand rates. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `items` | list of at least 2 `LRUItem`, unique `item_name`s | The families (below). |
| `transit_time_base_to_depot` | float, at least 0 | Mean time from the removal of a unit at a base to its arrival at the depot's workshop; the same for every LRU; may be 0. |
| `transit_time_depot_to_base` | float, at least 0 | Mean time from the dispatch of a spare at the depot to its arrival at the base; the model adds the wait while the depot has none; the same for every LRU; may be 0. |
| `cost_cap` | float, above 0 | No row of the table costs more than this, up to rounding. It counts what is bought, not the existing quantity. |
| `number_of_systems` | int above 0, optional | Fleet size across all bases, used only for the `availability` column and its target lookups. |

`LRUItem`, one family:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text | Label for this LRU in tables and plots. |
| `unit_price` | float, above 0 | Price of one spare LRU, the same at the depot and every base. |
| `repair_turnaround_time_sru_in_stock` | float, at least 0 | Mean time to repair a removed LRU at the depot's workshop, from its arrival there to the shelf, when a spare of the SRU it needs is in stock; may be 0. The model adds the wait for a spare SRU, so a measured turnaround time, which has it, would count it twice; it also adds the transit both ways and a base's wait while the depot has none. |
| `bases` | list of at least one of Model 3's `Base` | `base_name` and the `demand_rate` (above 0) of this LRU there. Every family has the same bases in the same order; names are unique and none may be `depot`. The LRU's demand rate at the workshop is not a field: it is its bases' added up. |
| `srus` | list of at least one of Model 4's `SRU` | `sru_name`, `demand_rate` of its removals, its `repair_turnaround_time` (above 0), from its removal from the LRU to its return to the workshop's shelf, and `unit_price` of one spare. |
| `max_item_cost` | float, above 0 | The most to spend on this LRU and its SRUs together: its own curve is computed up to the least of this and `cost_cap`. It counts what is bought, not the existing quantity. |
| `depot_existing_quantity` | int, at least 0, default 0 | Spares of this LRU already owned at the depot. |
| `base_stocks` | list of Model 10's `BaseStock`, default empty | The same at the bases: a `base_name`, one of the LRU's `bases` and in one row only, and its `existing_quantity` (int, at least 0). A base not listed holds none. |
| `sru_stocks` | list of `SRUStock`, default empty | Spares of its SRUs already owned, all at the depot: an `sru_name`, one of the LRU's `srus` and in one row only, and its `existing_quantity` (int, at least 0). An SRU not listed has none. |
| `start_at_pipeline_mean` | bool, default `False` | Whether this LRU, with its SRUs, starts at the mean of each of its pipelines, rounded down, instead of at the existing quantity (see the range below). |

The table starts at the existing quantity, which nothing bounds from above, unless
`start_at_pipeline_mean` is on. An
LRU's property `existing_quantity` is the stock at each place by name: `depot`,
the bases and the SRUs.

SRU names are unique across every family's SRUs, none is `depot` and none
is a base's name. The result has a column `stock_level_<item_name>_<place>`
for every LRU at the depot and at every base and for each of its SRUs, so
names under which two of them would be the same column are refused: LRU
`a_b` at base `c`, and `a` at `b_c`, or `a`'s SRU `b_c`. A family whose
cap, the least of `cost_cap` and its `max_item_cost`, over the price of a
spare of the LRU or of one of its SRUs is not a finite number is refused
too, as Model 5 refuses it.

## Raw input (`raw_schema.py`)

`DepotMultiBaseMultiLRUMultiSRURawInput` and `resolve()`. As tables it is
six sheets:

- `items` — one `ItemRawInput` row per LRU, at least 2: Model 10's columns
  without `max_stock_level`, with `max_item_cost` in its place.
  `repair_turnaround_time_sru_in_stock` is Model 5's, the repair with a spare
  of the SRU it needs in stock, and `unit_price` the price at the depot and
  every base. Names must differ (`repeated_item_name`).
- `bases` — Model 10's: one `BaseRawInput` row per base, its fleet and how
  much a system there operates. Names must differ (`repeated_base_name`)
  and none may be `depot` (`reserved_base_name`).
- `demand_rates` — Model 10's, optional: one `DemandRateRawInput` row per LRU
  and base whose demand rate is known. Each names an LRU of `items` and a base
  of `bases` (`unknown_demand_rates_name`), and each pair has at most one row
  (`repeated_demand_rate`).
- `base_stocks` — Model 10's, optional: one `BaseStockRawInput` row per LRU
  and base that holds spares of it already; a pair without a row holds none.
  Refused as the `demand_rates` rows are (`unknown_base_stocks_name`,
  `repeated_base_stock`).
- `srus` — one `SRURawInput` row per SRU, at least one for every LRU
  (`lru_without_srus`, at the LRU's row): Model 5's columns, then
  `item_name`, the LRU it belongs to, which must be on `items`
  (`unknown_sru_item`), and `existing_quantity`. Names must differ across the sheet
  (`repeated_sru_name`), none may be `depot` (`reserved_sru_name`) and none
  a base's name (`sru_named_as_base`). An SRU shared by two LRUs is not
  covered.
- `settings` — one row: both transit times, each with its own `_unit`
  column; `cost_cap`; `number_of_systems`. They hold for every family.
  There is no `approximation`: METRIC is the only one.

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU (required). | — |
| `items` | `unit_price` | Price of one spare LRU, the same at the depot and every base (required). | price |
| `items` | `repair_turnaround_time_sru_in_stock` | Mean time to repair a removed LRU at the depot's workshop, from its arrival there to the shelf, when a spare of the SRU it needs is in stock; may be 0. The model adds the wait for a spare SRU, so a measured turnaround time, which has it, would count it twice; it also adds the transit both ways and a base's wait while the depot has none (required). | `repair_turnaround_time_sru_in_stock_unit` |
| `items` | `repair_turnaround_time_sru_in_stock_unit` | Time unit of `repair_turnaround_time_sru_in_stock`. | time unit |
| `items` | `quantity_per_system` | Units of the LRU installed on each system; 1 when blank. It enters no rate, only the `precompute` warning that the availability takes the units as one (see the range). | units |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) on one system, in operating hours. | operating hours |
| `items` | `mtbr_calendar_time` | Mean time between removals (MTBR) on one system, in calendar time. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals per 1,000 operating hours. | per 1,000 operating hours |
| `items` | `max_item_cost` | The most to spend on the LRU and its SRUs, for what is bought; when blank, see `resolve()`. | cost |
| `items` | `depot_existing_quantity` | Spares of the LRU already owned at the depot; 0 when blank. | spares |
| `items` | `start_at_pipeline_mean` | TRUE to start this LRU, with its SRUs, at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `bases` | `base_name` | Label of the base (required). | — |
| `bases` | `number_of_systems` | Systems operating from this base. | systems |
| `bases` | `operating_hours_per_system` | Operating hours per system. | hours per `operating_hours_time_unit` |
| `bases` | `operating_hours_time_unit` | Time unit of `operating_hours_per_system`. | time unit |
| `demand_rates` | `item_name` | The LRU, as on `items` (required). | — |
| `demand_rates` | `base_name` | The base, as on `bases` (required). | — |
| `demand_rates` | `demand_rate` | Removals of this LRU at this base (required in each row). | per `demand_rate_time_unit` |
| `demand_rates` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `base_stocks` | `item_name` | The LRU, as on `items` (required). | — |
| `base_stocks` | `base_name` | The base, as on `bases` (required). | — |
| `base_stocks` | `existing_quantity` | Spares of this LRU already owned at this base; 0 when blank. | spares |
| `srus` | `sru_name` | Label of the SRU (required). | — |
| `srus` | `unit_price` | Price of one spare of this SRU (required). | price |
| `srus` | `repair_turnaround_time` | Mean time from the removal of this SRU from the LRU to its return to the shelf of the same workshop, every wait in between included: the model adds none. Above 0 (required). | `repair_turnaround_time_unit` |
| `srus` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `srus` | `demand_rate` | Removals of this SRU from the LRU, if known. | per `demand_rate_time_unit` |
| `srus` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `srus` | `share_of_lru_removals` | Fraction of its LRU's removals in which this SRU is the one to replace, in (0, 1]. | — |
| `srus` | `item_name` | The LRU this SRU belongs to, as on `items` (required). | — |
| `srus` | `existing_quantity` | Spares of this SRU already owned, at the depot; 0 when blank. | spares |
| `settings` | `transit_time_base_to_depot` | Mean time from the removal of a unit at a base to its arrival at the depot's workshop (required). | `transit_time_base_to_depot_unit` |
| `settings` | `transit_time_base_to_depot_unit` | Its time unit. | time unit |
| `settings` | `transit_time_depot_to_base` | Mean time from the dispatch of a spare at the depot to its arrival at the base; the model adds the wait while the depot has none (required). | `transit_time_depot_to_base_unit` |
| `settings` | `transit_time_depot_to_base_unit` | Its time unit. | time unit |
| `settings` | `cost_cap` | `C^max`, for what is bought; when blank, see `resolve()`. | cost |
| `settings` | `number_of_systems` | Fleet size across all bases; when blank, see `resolve()`. | systems |

Each LRU gets its demand rate at every base by one of Model 10's
`INPUT_PATHS`, and each SRU its own by one of Model 4's, the first that is
complete; two LRUs, and two SRUs, may use different ones. A column written
`<sheet>.<column>` is another sheet's, given when every row there gives it,
except that `direct` is complete for an LRU when `demand_rates` has a row of it
for every base:

| Target field | Path | Columns |
|---|---|---|
| `demand_rate` of the LRU at each base | `direct` | `demand_rates.demand_rate` |
| `demand_rate` of the LRU at each base | `derived` | `mtbr_hours`, `bases.operating_hours_per_system`, `bases.number_of_systems` |
| `demand_rate` of the LRU at each base | `calendar` | `mtbr_calendar_time`, `bases.number_of_systems` |
| `demand_rate` of the LRU at each base | `removal_rate` | `removals_per_1000_hours`, `bases.operating_hours_per_system`, `bases.number_of_systems` |
| `demand_rate` of the SRU | `direct` | `demand_rate` |
| `demand_rate` of the SRU | `share` | `share_of_lru_removals`, of its LRU's rates at the bases added up |

The `demand_rates` rows of an LRU that lacks some base are ignored when
another path is complete. With none complete, the LRU's row is refused, naming
the bases without a `demand_rates` row (`uncovered_demand_rate`, or
`missing_input_path` when `demand_rates` has no rows at all), and an SRU row
with neither column is refused (`missing_input_path`). Every LRU path gives
the LRU's removals as the workshop receives them, all installed units
together, as in Model 10: `quantity_per_system` does not enter the rate. Every
removal that sends a unit to the workshop counts, scheduled ones included,
since each needs a spare; a mean time between failures (MTBF) is another
figure.

The sheets' checks of Model 10 are shared functions of its `raw_schema.py`
(`demand_rate_errors`, `pathless_errors`, `base_stock_errors`, `lru_paths`,
`lru_path_checks`); the `srus` rows are Model 5's `SRURawInput` with
`item_name` and `existing_quantity` added after its columns.

### `srus_by_item()`

A method: each LRU's rows of the `srus` sheet, in their order there.

### `lru_demand_rates()`

A method: each LRU's demand rate per day, its rates at the bases by its
first complete path added up, of which an SRU's share is taken.

### `path_checks()`

A method: Model 10's records of the LRUs' paths (per LRU, which path gave
its rates and their total over the bases; per base a warning for each other
complete path more than 1% away there or not computable), then Model 4's of
each SRU's, under `<sru_name> of <item_name>`.

### `resolve(raw)`

`resolve()` converts every time to days and every rate to per day. An LRU's
`max_item_cost`, when omitted, is Model 5's default `cost_cap` for that family
alone: its `unit_price` times Model 1's `default_max_stock_level` of the whole
fleet's pipeline with no stock anywhere, the LRU's and its SRUs'. The existing
quantity does not change it, as it is for what is bought: with many spares
already owned it allows more than there is use for. `cost_cap`, when omitted,
is every LRU's `max_item_cost` added up, so that every family's curve is
followed to its end. When `number_of_systems` is omitted and every base gives
its fleet, it is their sum. A rate, a time or a default that is not a finite
number above 0 once converted is refused with a `ValueError` naming the LRU,
and the base or the SRU where it is one's.

## Computation (`compute.py`)

### `family_cost_cap(params, item)`

The cap of a family's own curve: the least of `cost_cap` and its
`max_item_cost`.

### `as_model_5(params, item)`

One family as Model 5's final input: `unit_price` as the price of a spare
LRU at the depot and at every base, its cost cap `family_cost_cap`, and
without `number_of_systems`, since the availability here is not Model 5's.
The existing quantity is not in it: Model 5's functions take that as their
`least_stocks`.

### `family_curves(params, *, raised_precision=False)`

For each family in turn, the `LRUItem`, its Model 5 input and Model 5's
`analytic_efficient_curve` for it from its existing quantity (`least_stocks`).
A generator; it refuses an input that
cannot be computed before it computes the first curve.

### `efficient_rows(curve)`

The rows of a family's curve that the total takes: its `efficient` rows,
each with fewer expected backorders than every cheaper one kept. Model 5's
`efficient` marks the points on the southwestern boundary of the hull, the
points on an edge included within a tolerance, so two can have one cost
(a spare SRU and a spare LRU at the depot give the same point when nothing
takes time on the way to the depot), or one a hair more backorders than
the one before it. Of two at one cost the first is kept, which has the
fewest, and such a point is left out, so that every step of the total costs
more than 0 and has a `marginal_value` of at least 0.

### `total_efficient_curve(curves, cost_cap, number_of_systems=None, *, allowances=None)`

Model 10's function, re-exported: it takes the families' curves as tables
by name, not the schema, so it runs on curves computed any other way, each
in the shape of Model 5's `efficient_curve`. From one row of a curve to the
next is a segment, bought as a whole. Starting from the first row of
every curve, which is the existing quantity, each step
takes the steepest of the families' next segments (the largest drop in
expected backorders per cost); of equally steep ones, that of the family
given first. A family's segments are taken in its own order. It stops at
the first segment that would take the total past `cost_cap` and does not
look for a cheaper one, so some budget can be left, and at the end of
every curve. With `allowances`, a family's segment may pass `cost_cap` by
that family's allowance (here Model 5's `cost_cap_allowance`, a billionth
of a spare of its cheapest kind) and the rounding of the costs, and the
table has no `units_purchased`: a segment can change a family's LRU and SRU
stocks in both directions, so a count of the units it buys would mean
nothing; the stock columns say what is held.

### `analytic_total_efficient_curve(params, *, raised_precision=False)`

`total_efficient_curve` of the `efficient_rows` of the `family_curves`, with
each family's `cost_cap_allowance`, from the existing quantity or, with
`start_at_pipeline_mean`, the pipelines' means; this is `SPEC.core_table`. One row per
step (index `step`, step 0 at the existing quantity and a cost of 0), with
columns:

- `item_purchased`, the family whose segment the step takes, and
  `marginal_value`, the segment's drop in expected backorders over its
  cost;
- `cumulative_cost`, of what is bought above the existing quantity, and
  `expected_backorders`, the families' own values at
  their stocks in that row, added up afresh and rounded once, not a running
  total; a family's `expected_backorders` are its LRU's at the bases added
  up, Model 5's (5.6);
- with `number_of_systems`, `availability`: the Aircraft Availability
  Model's product over the families of each one's expected backorders
  against the whole fleet (`logistics_optim.availability.aircraft_availability`,
  as in Models 2 and 10). It is NaN where a family's expected backorders
  exceed the fleet;
- `stock_level_<item_name>_depot`, `stock_level_<item_name>_<base_name>`
  for every base and `stock_level_<item_name>_<sru_name>` for each of its
  SRUs, for every family: the whole stock, the existing quantity included.

Each family's curve is Model 5's, the source's three-step heuristic, with
its misses: a family's stocks in a row are the best the heuristic found at
its cost, not always the best there is (Model 5's README says where it can
miss). A segment joins two of a family's solutions, each found for its own
cost, so a stock can go down from one step to the next while others go up:
the LRU at the depot for more at the bases, or one SRU for another. Read a
row as what to hold and where, not as a shipment to add to the row before.
In the example 26 of the 94 steps lower some stock. No row holds less than
the existing quantity at any place, so what is owned is never moved: a stock
falls only as far as that.

With spares already owned the heuristic can miss more. Its second step, which
chooses the depot's stock, stays the source's, as if the bases held nothing,
whatever they do hold; their existing quantity enters in the third step.
Measured, not a bound: every stock at or above the existing quantity was
enumerated for 4,836 random inputs of two LRUs (price 1 to 2), two bases and
one or two SRUs each (price 0.4 to 1.5), with 0 to 2 already owned at the depot
and of each SRU and 0 to 3 at each base, and a cap of 5. In 122 of them some
row had more expected backorders than the best stock of its cost or less, by at
most 60%; with none already owned the same inputs had 8, by at most 2%. It is
mostly the last row, where the cap ends the curves: in the first 1,000 inputs,
where the largest was 29%, no row before the last was more than 2.4% above. The
tests keep one case of 50%.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Re-exported unchanged from Model 1.

### `basket_for_availability_targets(table, availability_targets)`

Model 2's function of the same name: for each target, the first step whose
availability reaches it. The steps minimize total expected backorders, not
cost per availability, so another stock can reach a target for less.

## Range, precision and checks

With `start_at_pipeline_mean` on, each SRU of an LRU starts at the mean number
of its units in repair, and the LRU at the depot and at each base as in Model
10: at the depot the mean number on their way to it or in repair there when no
SRU is waited for, at a base the mean number on their way to it when the depot
has one to send, each rounded down. An item starts from its existing quantity at a
place where that is more, and the items with the option off start there.

That stock is bought: `cumulative_cost` counts it in every row, above the
existing quantity, and so do the limits on the cost. From there the curve goes on
as from the same existing quantity, `cost_cap` and each `max_item_cost` less what
the starts cost. Solutions with less stock at any place are not listed, and
one of them may meet a target for less: where the first row already meets one,
`logistics_optim.pipeline_start.restart_below_start` gives the input to
compute the table again from without the option. Nothing checks a target met
only further down.

An LRU whose start, its SRUs' included, costs more than its `max_item_cost`
starts as with the option off. Where the others' starts together cost
`cost_cap` or more, every item starts as with its option off. `precompute`
records a `warning` naming each limit that a start is beyond, and, where some
item does start at its means, an `info` check with the number of spares bought
for the start and their cost. `table_rows` and `work` count from the start.

The `availability` takes a family's backorders to be spread at random over
the whole fleet, wherever the system is based, and independently of the
other families', as Model 10's. With one family it would not be Model 5's
column, which counts the systems down from the backorders' distribution.

With a `quantity_per_system` above 1 the installed units are one pooled
item, as in Models 1 to 6 and 10: the availability takes every missing unit
to hold down a system of its own, so it is not the share of systems with all
their units installed. The table is computed, and `precompute` records a
`warning` for each such LRU when there is an availability column.

In doubles every family's curve has Model 5's range and precision: each
value is summed from its definition at any pipeline mean. With
`raised_precision=True` every family's curve is computed in 50-digit decimal
arithmetic and rounded to doubles, and the curves are combined in doubles.
On the example the two give the same stocks in every step, and values that
agree to a relative 3e-14. An LRU has one price at the depot and every base,
so in doubles a family's curve leaves out the depot stocks that can give no
row of it (Model 5's README, under its range): the example's two families go
through 83 of their 144.

### `pipeline_means(params)`

The largest mean of every family's pipelines (Model 5's `pipeline_means`),
under names like `engine at the depot`, `engine at north` and `compressor
of engine`.

### `check_computable(params, *, raised_precision=False)`

Raises `ValueError`, naming the LRU and the depot or base, or the SRU and
its LRU, where one of those means is not a finite double or, at raised
precision, is above `1e49`. The depot's pipeline holds its SRUs' means, so
it is the one named when an SRU's is too large. `family_curves`, and so
the core table and `postcheck`, and `precompute` call it before anything is
computed.

### `precompute(raw, params, *, raised_precision=False)`

Records, when `raw` is given, the raw input's `path_checks()` and the
`quantity_per_system` warnings; with spares already owned, Model 2's
`existing_quantity_checks`; the checks of the start at the pipelines' means;
for each family, Model 5's `warning`, under the LRU's name, when its SRUs'
demand rates add up to more than 1% away from its LRU's (`sru_rate_checks`);
an `info` check naming the LRUs whose `max_item_cost` was left blank, with the
cost each was given, and one for a blank `cost_cap`; one `info` check naming
the families whose `max_item_cost` ends their curve where `cost_cap` alone
would allow more; the arithmetic, with the largest pipeline mean (that with
none already owned, and worded so where there is some); and Model 5's check
naming the approximation (`approximation_check`).

### `postcheck(params, table, *, raised_precision=False)`

Gives, for the table, Model 2's checks of an allocation: a `warning` for
`expected_backorders` or `marginal_value` below zero, an `availability`
outside [0, 1] or a total that goes up, and one for the steps whose
availability is blank, naming the LRUs whose expected backorders exceed
the fleet. For each family it computes the curve again and gives what Model
5's `postcheck` finds on it, under the LRU's name. One `info` check when
there is nothing to find. Computing the curves again takes about as long as
the table did.

### `table_rows(params, *, raised_precision=False)`

The most rows the table can have: step 0, and one for each row past the
first of every family's curve, of which Model 5's `table_rows`, from the
stock it starts from, is the bound. It computes what Model 5's `table_rows` computes, Steps 1 and 2 of a
family where they are small, and raises where it raises.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps of `precompute`, the core table and
`postcheck` together, in Model 1's unit, known without running them: Model
5's `work` for every family's curve, twice, since `postcheck` computes it
again, Model 5's `postcheck` of it (`POSTCHECK_WORK` a family and
`POSTCHECK_ROW_WORK` a row of its `table_rows`), and Model 2's
`allocation_work` for the steps. The curves dominate. It computes what
Model 5's `work` and `table_rows` compute for each family, so on the
example it takes about 0.05 seconds in version 0.28.4, under half the run
of all three, and it raises where they raise. Once a family's curve makes the
bound infinite it returns, and computes nothing more of that family or of
those after it. It does not read `number_of_systems`. A family's curve is
bounded by its own cap, so one cheap family under a large `cost_cap` is
bounded by its `max_item_cost`.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Re-exported unchanged from Model 2: total cost against expected backorders,
a point per step.

### `plot_stock_levels_by_family(table)`

Model 2's `plot_stock_levels_by_item` over every LRU's stock at the depot
and at each base and every SRU's; above 10 such columns, those with the
highest stock are named.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input: an engine with three
  SRUs (two by their share of the engine's removals, one by its own rate)
  and a radar with two (by their shares), at three bases of 36 systems; the
  engine's rates come from its reliability figures and the bases' operating hours,
  the radar's from the `demand_rates` sheet, which also gives a `max_item_cost`
  below `cost_cap`. The 80% target needs stock of both LRUs at the depot
  and at every base, and of every SRU. It is the one in
  `examples/depot_multi_base_multi_lru_multi_sru.xlsx`, and `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_total_efficient_curve`), with the `items`,
  `bases`, `demand_rates`, `base_stocks`, `srus` and `settings` sheets above.

Prices that differ between the depot and the bases, transit times that differ
between families, an LRU used at only some of the bases, an SRU shared by two
LRUs, moving stock already owned from one place to another, and an allocation
by availability are not covered.
