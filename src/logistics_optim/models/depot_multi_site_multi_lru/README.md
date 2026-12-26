# Model 10: a central depot and several sites, several LRU

Several types of repairable item ("LRUs"), each held at a central depot, which
has the only workshop, and at several sites, which send their removed units to
it, with one budget for the spares of all of them. The result is a list of
steps: which LRU to buy next, how many of it, and where every spare bought so
far is held. Each LRU alone is Model 3. This file documents the code in this
directory — how to use the schemas and what each function computes.

## Final input (`schema.py`)

`DepotMultiSiteMultiLRUInput`, every time in the time unit of the demand
rates. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `items` | list of at least 2 `LRUItem`, unique `item_name`s | The LRUs (below). |
| `transit_time_site_to_depot` | float, at least 0 | Mean time from the removal of a unit at a site to its arrival at the depot's workshop; the same for every LRU; may be 0. |
| `transit_time_depot_to_site` | float, at least 0 | Mean time from the dispatch of a spare at the depot to its arrival at the site; the model adds the wait while the depot has none; the same for every LRU; may be 0. |
| `cost_cap` | float, above 0 | No row of the table costs more than this, up to rounding. It counts what is bought, not the existing quantity. |
| `approximation` | `vari-metric` (default) or `metric` | The distribution taken for the number of units in a site's pipeline, as in Model 3. |
| `number_of_systems` | int above 0, optional | Fleet size across all sites, used only for the `availability` column and its target lookups. |

`LRUItem`, one LRU:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text | Label for this LRU in tables and plots. |
| `unit_price` | float, above 0 | Price of one spare, the same at the depot and every site. |
| `repair_turnaround_time` | float, above 0 | Mean time from a removed unit's arrival at the depot's workshop to the depot's shelf, the waits in the workshop included. The model adds the transit both ways and a site's wait while the depot has none. |
| `sites` | list of at least one of Model 3's `Site` | `site_name` and the `demand_rate` (above 0) of this LRU there. Every LRU has the same sites in the same order; names are unique and none may be `depot`. |
| `max_stock_level` | int, at least 0 | The most spares of this LRU to consider, at the depot and the sites together, those already owned included. |
| `depot_existing_quantity` | int, at least 0, default 0 | Spares of this LRU already owned at the depot. |
| `site_stocks` | list of `SiteStock`, default empty | The same at the sites: a `site_name`, one of the LRU's `sites` and in one row only, and its `existing_quantity` (int, at least 0). A site not listed holds none. |
| `start_at_pipeline_mean` | bool, default `False` | Whether this LRU starts at the mean of each of its pipelines, rounded down, instead of at the existing quantity (see the range below). |

The table starts at the existing quantity, unless `start_at_pipeline_mean` is
on. An LRU's, at the depot and the sites together, is at most its
`max_stock_level`; its property `existing_quantity` is the stock at each place
by name (`depot` and the sites).

The result has a column `stock_level_<item_name>_<place>` for every LRU at
the depot and at every site, so names under which two of them would be the
same column are refused: LRU `a_b` at site `c`, and `a` at `b_c`.

## Raw input (`raw_schema.py`)

`DepotMultiSiteMultiLRURawInput` and `resolve()`. As tables it is five
sheets:

- `items` — one `ItemRawInput` row per LRU, at least 2: its price, repair
  time, quantity per system, its stock at the depot and, where known, its
  reliability figures and `max_stock_level`. Names must differ
  (`repeated_item_name`), and a `max_stock_level` below the LRU's existing
  quantity, at the depot and the sites together, is refused
  (`stock_above_horizon`).
- `sites` — one `SiteRawInput` row per site: its fleet and how much a
  system there operates. Names must differ (`repeated_site_name`) and none
  may be `depot` (`reserved_site_name`).
- `demand_rates` — optional, one `DemandRateRawInput` row per LRU and site
  whose demand rate is known. Each names an LRU of `items` and a site of
  `sites` (`unknown_demand_rates_name`), and each pair has at most one row
  (`repeated_demand_rate`).
- `site_stocks` — optional, one `SiteStockRawInput` row per LRU and site
  that holds spares of it already; a pair without a row holds none. Refused
  as the `demand_rates` rows are (`unknown_site_stocks_name`,
  `repeated_site_stock`).
- `settings` — one row, the same columns as Model 3's: both transit times,
  each with its own `_unit` column; `cost_cap`; `approximation`, read in any
  letter case; `number_of_systems`. They hold for every LRU.

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU (required). | — |
| `items` | `unit_price` | Price of one spare, the same at the depot and every site (required). | price |
| `items` | `repair_turnaround_time` | Mean time from a removed unit's arrival at the depot's workshop to the depot's shelf, the waits in the workshop included. The model adds the transit both ways and a site's wait while the depot has none (required). | `repair_turnaround_time_unit` |
| `items` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `items` | `quantity_per_system` | Units of the LRU installed on each system; 1 when blank. It enters no rate, only the `precompute` warning that the availability takes the units as one (see the range). | units |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) on one system, in operating hours. | operating hours |
| `items` | `mtbr_calendar_time` | Mean time between removals (MTBR) on one system, in calendar time. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals per 1,000 operating hours. | per 1,000 operating hours |
| `items` | `max_stock_level` | The most spares of the LRU, at the depot and the sites together; when blank, see `resolve()`. | spares |
| `items` | `depot_existing_quantity` | Spares of the LRU already owned at the depot; 0 when blank. | spares |
| `items` | `start_at_pipeline_mean` | TRUE to start this LRU at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `sites` | `site_name` | Label of the site (required). | — |
| `sites` | `number_of_systems` | Systems operating from this site. | systems |
| `sites` | `operating_hours_per_system` | Operating hours per system. | hours per `operating_hours_time_unit` |
| `sites` | `operating_hours_time_unit` | Time unit of `operating_hours_per_system`. | time unit |
| `demand_rates` | `item_name` | The LRU, as on `items` (required). | — |
| `demand_rates` | `site_name` | The site, as on `sites` (required). | — |
| `demand_rates` | `demand_rate` | Removals of this LRU at this site (required in each row). | per `demand_rate_time_unit` |
| `demand_rates` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `site_stocks` | `item_name` | The LRU, as on `items` (required). | — |
| `site_stocks` | `site_name` | The site, as on `sites` (required). | — |
| `site_stocks` | `existing_quantity` | Spares of this LRU already owned at this site; 0 when blank. | spares |
| `settings` | `transit_time_site_to_depot` | Mean time from the removal of a unit at a site to its arrival at the depot's workshop (required). | `transit_time_site_to_depot_unit` |
| `settings` | `transit_time_site_to_depot_unit` | Its time unit. | time unit |
| `settings` | `transit_time_depot_to_site` | Mean time from the dispatch of a spare at the depot to its arrival at the site; the model adds the wait while the depot has none (required). | `transit_time_depot_to_site_unit` |
| `settings` | `transit_time_depot_to_site_unit` | Its time unit. | time unit |
| `settings` | `cost_cap` | `C^max`, for what is bought; when blank, see `resolve()`. | cost |
| `settings` | `approximation` | `vari-metric` (default) or `metric`. | — |
| `settings` | `number_of_systems` | Fleet size across all sites; when blank, see `resolve()`. | systems |

Each LRU gets its demand rate at every site by one of `INPUT_PATHS`, the
first that is complete; two LRUs may use different ones. A column written
`<sheet>.<column>` is another sheet's, given when every row there gives it,
except that `direct` is complete for an LRU when `demand_rates` has a row of it
for every site:

| Target field | Path | Columns |
|---|---|---|
| `demand_rate` of the LRU at each site | `direct` | `demand_rates.demand_rate` |
| `demand_rate` of the LRU at each site | `derived` | `mtbr_hours`, `sites.operating_hours_per_system`, `sites.number_of_systems` |
| `demand_rate` of the LRU at each site | `calendar` | `mtbr_calendar_time`, `sites.number_of_systems` |
| `demand_rate` of the LRU at each site | `removal_rate` | `removals_per_1000_hours`, `sites.operating_hours_per_system`, `sites.number_of_systems` |

The `demand_rates` rows of an LRU that lacks some site are ignored when another
path is complete. With none complete, the LRU's row is refused, naming the
sites without a `demand_rates` row (`uncovered_demand_rate`, or
`missing_input_path` when `demand_rates` has no rows at all).

Every path gives the LRU's removals as the workshop receives them, all
installed units together, by Model 1's formulas with the site's fleet and
operating hours: `quantity_per_system` does not enter the rate. Every removal
that sends a unit to the workshop counts, scheduled ones included, since each
needs a spare; a mean time between failures (MTBF) is another figure. Models 8
and 9 read their `mtbr_hours` and `removals_per_1000_hours` (Model 8 also
`mtbr_calendar_time`) per installed unit, so where a part has more than one
unit per system the same column means a different rate to them.

`path_checks()` records, per LRU, which path gave its rates and their total
over the sites, and per site a warning for each other complete path that is
more than 1% away there or cannot be computed. It and the refusals above are
functions of any input with these four sheets, which Model 11 shares:
`lru_paths` (an LRU's complete paths), `lru_path_checks`, `demand_rate_errors`
(the `demand_rates` rows refused) and `pathless_errors` (the LRUs without a
path), `site_stock_errors` (the `site_stocks` rows refused), with
`demand_rates_by_item`, `site_stocks_by_item` and `input_error`.

### `resolve(raw)`

`resolve()` converts every time to days and every rate to per day. An LRU's
`max_stock_level`, when omitted, is Model 3's default horizon for that LRU
alone: Model 1's `default_max_stock_level` of the whole fleet's pipeline
with no stock at the depot, plus the LRU's existing quantity at the depot and the
sites together. The horizon is one number for the depot and all the sites,
and stock at one place is no spare at another, so the existing quantity, wherever
it lies, takes nothing off what can be bought.

`cost_cap`, when omitted, is the cost of buying every LRU from its existing
quantity up to its `max_stock_level` (`logistics_optim.names.default_cost_cap`),
so that every curve is followed to its end, or the cheapest `unit_price` where
that is 0. When `number_of_systems` is omitted and every site gives its
fleet, it is their sum. A rate, a time or a default that is not a finite
number above 0 once converted is refused with a `ValueError` naming the LRU,
and the site where it is one site's.

## Computation (`compute.py`)

### `most_spares(params, item)`

The number of spares at which an LRU's curve ends: its `max_stock_level`,
or its existing quantity and the most that `cost_cap` alone would buy of it if
that is fewer (with Model 3's `COST_CAP_TOLERANCE`).

### `as_model_3(params, item)`

One LRU as Model 3's final input, its cost cap set so that Model 3's
`max_total_stock` is what is left to buy up to `most_spares`, and without
`number_of_systems`, since the availability here is not Model 3's. The
existing quantity is not in it: Model 3's functions take that as their
`least_stocks`.

### `item_curves(params, *, raised_precision=False)`

For each LRU in turn, the `LRUItem`, its Model 3 input and Model 3's
`analytic_efficient_curve` for it from its existing quantity (`least_stocks`).
A generator; it refuses an input that
cannot be computed before it computes the first curve.

### `total_efficient_curve(curves, cost_cap, number_of_systems=None, *, allowances=None)`

The core algorithm. It takes the LRUs' curves as tables by name, not the
schema, so it runs on curves computed any other way: each in the shape of
Model 3's `efficient_curve`, with the same `stock_level_<place>` columns.

Only the `efficient` rows of a curve are used, and the stretch from one to
the next is a segment, bought as a whole. Starting from the first row of
every curve, which is the existing quantity, each step
takes the steepest of the LRUs' next segments (the largest drop in expected
backorders per cost); of equally steep ones, that of the LRU given first.
An LRU's segments are taken in their own order. It stops at the first
segment that would cost more than `cost_cap` and does not look for a
cheaper one, so some budget can be left, and at the end of every curve. A
segment may pass `cost_cap` by Model 3's allowance, `COST_CAP_TOLERANCE`
spares at its price per spare, and the rounding of the costs. With
`allowances`, a cost by curve name, by that curve's instead, and the curves'
index is not read as a count of spares: there is no `units_purchased`
(Model 11, whose curves are Model 5's, with stocks that can fall).

One row per step (index `step`, step 0 at the existing quantity and a cost of
0), with columns:

- `item_purchased`, `units_purchased` (above 1 where a segment joins totals
  that are not next to each other) and `marginal_value`, the segment's
  quotient;
- `cumulative_cost`, of what is bought above the existing quantity, and
  `expected_backorders`, the LRUs' own values at their
  stocks in that row, added up afresh and rounded once, not a running total;
- with `number_of_systems`, `availability`: the Aircraft Availability
  Model's product over the LRUs of each one's expected backorders, added up
  over the sites, against the whole fleet
  (`logistics_optim.availability.aircraft_availability`, as in Model 2). It
  is NaN where an LRU's expected backorders exceed the fleet;
- `stock_level_<item_name>_depot` and `stock_level_<item_name>_<site_name>`,
  the whole stock there, the existing quantity included.

A segment joins two best splits of one LRU's spares, each best for its own
total, so the stock at one place can go down from one step to the next while
the LRU's total goes up: with one spare more, the best split may hold fewer
at the depot and more at the sites, or the other way round. Read a row as what to hold and where, not as a
shipment to add to the row before. In the example it happens in 35 of the
194 steps. No row holds less than the existing quantity at any place, so what is
owned is never moved: a stock falls only as far as that.

### `analytic_total_efficient_curve(params, *, raised_precision=False)`

`total_efficient_curve` of the `item_curves`, from the existing quantity or, with
`start_at_pipeline_mean`, the pipelines' means; this is `SPEC.core_table`.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Re-exported unchanged from Model 1.

### `basket_for_availability_targets(table, availability_targets)`

Model 2's function of the same name: for each target, the first step whose
availability reaches it. The steps minimize total expected backorders, not
cost per availability, so another stock can reach a target for less.

## Range, precision and checks

With `start_at_pipeline_mean` on, an LRU starts at the depot at the mean
number of units on their way to it or in repair there, its demand rates at
the sites added up times the transit and repair times, and at each site at
the mean number on their way there from the depot, its demand rate there
times that transit time, each rounded down. An item starts from its existing
quantity at a place where that is more, and the items with the option off start
there.

That stock is bought: `cumulative_cost` counts it in every row, above the
existing quantity, and so do the limits on the cost. From there the curve goes on
as from the same existing quantity. Solutions with less stock at any place are not
listed, and one of them may meet a target for less: where the first row
already meets one, `logistics_optim.pipeline_start.restart_below_start` gives
the input to compute the table again from without the option. Nothing checks a
target met only further down.

An LRU whose starts add up to more than its `max_stock_level` starts as with
the option off. Where the others' starts together cost `cost_cap` or more,
every item starts as with its option off. `precompute` records a `warning`
naming each limit that a start is beyond, and, where some item does start at
its means, an `info` check with the number of spares bought for the start and
their cost. `table_rows` and `work` count from the start.

The `availability` takes an LRU's backorders to be spread at random over
the whole fleet, wherever the system is based, and independently of the
other LRUs'. It does not see that the backorders of one site fall on that
site's own systems only, and it is no availability per site.

With a `quantity_per_system` above 1 the installed units are one pooled
item, as in Models 1 to 6: the availability takes every missing unit to hold
down a system of its own, so it is not the share of systems with all their
units installed. The table is computed, and `precompute` records a `warning`
for each such LRU when there is an availability column.

In doubles every LRU's curve has Model 3's range and precision: each value
is summed from its definition at any pipeline mean. With
`raised_precision=True` every LRU's curve is computed in 50-digit decimal
arithmetic and rounded to doubles, and the curves are combined in doubles.
On the example the two give the same stocks in every step, and values that
agree to a relative 2e-14.

In doubles every LRU's curve, Model 3's `analytic_efficient_curve`, stops at
the depot stock from which none can give a row of it, so nothing is lost: on
the example after 34, 15 and 20 of 87, 52 and 60.

### `pipeline_means(params)`

The largest mean of every LRU's pipeline at the depot and at each site
(Model 3's `pipeline_means`), under names like `hydraulic_pump at north`.

### `check_computable(params, *, raised_precision=False)`

Raises `ValueError`, naming the LRU and the place, where one of those means
is not a finite double or, at raised precision, is above `1e49`.
`item_curves`, and so the core table, and `precompute` call it before
anything is computed.

### `precompute(raw, params, *, raised_precision=False)`

Records the LRUs' `path_checks()` and the `quantity_per_system` warnings when
`raw` is given; with spares already owned, Model 2's
`existing_quantity_checks`; the checks of the start at the pipelines' means;
one `info` check naming the LRUs whose `max_stock_level` ends their curve where
`cost_cap` alone would buy more; the arithmetic, with the largest pipeline mean
(that with none already owned, and worded so where there is some); and the
approximation.

### `postcheck(params, table, *, raised_precision=False)`

Gives, for the table, Model 2's checks of an allocation: a `warning` for
`expected_backorders` or `marginal_value` below zero, an `availability`
outside [0, 1] or a total that goes up, and one for the steps whose
availability is blank, naming the LRUs whose expected backorders exceed
the fleet. For each LRU it computes the curve again and gives what Model
3's `postcheck` finds on it, under the LRU's name. One `info` check when
there is nothing to find. Computing the curves again takes about as long as
the table did.

### `table_rows(params, *, raised_precision=False)`

The most rows the table can have: step 0, and one for every spare above the
stock it starts from within `most_spares` and `cost_cap` (Model 2's `allocation_steps`). A segment of
several units makes it fewer.

### `work(params, *, raised_precision=False)`

An upper bound on the elementary steps of `precompute`, the core table and
`postcheck` together, in Model 1's unit, known without running them: Model
3's `work` for every LRU's curve, twice, since `postcheck` computes it
again, and Model 2's `allocation_work` for the steps. The curves dominate.
An LRU's curve grows as the square of what is bought of it, up to its
`most_spares`, times the number of sites, and as that times its existing quantity
at the sites, whose rows are in every table, so one cheap LRU under a large `cost_cap` is bounded by its
`max_stock_level`.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Re-exported unchanged from Model 2: total cost against expected backorders,
a point per step.

### `plot_stock_levels_by_item_and_location(table)`

Model 2's `plot_stock_levels_by_item` over every LRU's stock at the depot
and at each site; above 10 such columns, those with the highest stock are
named.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (three LRUs, each with a
  different input path, three sites, 36 systems, the 80% target needing stock
  of every LRU at the depot and at every site), the one in
  `examples/depot_multi_site_multi_lru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_total_efficient_curve`), with the `items`,
  `sites`, `demand_rates`, `site_stocks` and `settings` sheets above.

Transit times that differ between LRUs, an LRU used at only some of the
sites, and moving stock already owned from one place to another are not
covered.
