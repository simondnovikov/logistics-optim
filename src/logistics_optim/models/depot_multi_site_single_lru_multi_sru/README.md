# Model 5: a central depot and several sites, one LRU, several SRU

One type of repairable item ("LRU") used at several sites, of which every
removed unit needs exactly one of its shop-replaceable units ("SRUs")
replaced. The sites hold spare LRUs but no workshop: a removed LRU goes to the
central depot, whose workshop repairs it by fitting a spare of the SRU it
needs and repairs the SRU itself, while the depot sends a spare LRU to the
site. Spares are bought of the LRU at the depot and at each site, each place
at its own price, and of each SRU at the depot. The result is the efficient
curve: the solutions the source's three-step heuristic computes, each a stock
of the LRU at the depot and at every site and of every SRU, and which of them
are efficient. This file documents the code in this directory — how to use the
schemas and what each function computes.

The model combines Model 3 (the depot and the sites) with Model 4 (the LRU
and its SRUs) and reuses their functions. Only the METRIC approximation is
offered: it is the only one the source gives for this model.

## Final input (`schema.py`)

`DepotMultiSiteSingleLRUMultiSRUInput`, every time in the time unit of the
demand rates. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text, default `item` | Label for the LRU. |
| `depot_unit_price` | float, above 0 | Price of one spare LRU held at the depot. |
| `repair_turnaround_time_sru_in_stock` | float, at least 0 | Mean time to repair a removed LRU at the depot's workshop, from its arrival there to the shelf, when a spare of the SRU it needs is in stock; may be 0. The model adds the wait for a spare SRU, so a measured turnaround time, which has it, would count it twice; it also adds the transit both ways and a site's wait while the depot has none. |
| `transit_time_site_to_depot` | float, at least 0 | Mean time from the removal of a unit at a site to its arrival at the depot's workshop; may be 0. |
| `transit_time_depot_to_site` | float, at least 0 | Mean time from the dispatch of a spare at the depot to its arrival at the site; the model adds the wait while the depot has none; may be 0. |
| `sites` | list of at least one `Site` | Model 3's `site_name` and the `demand_rate` of the LRU there, and `unit_price` (above 0), the price of one spare LRU held there. The LRU's demand rate at the workshop is not a field: it is the sites' added up. |
| `srus` | list of at least one `SRU` | Model 4's `SRU`: `sru_name`, `demand_rate` of its removals, its `repair_turnaround_time` (above 0), from its removal from the LRU to its return to the workshop's shelf, and `unit_price` of one spare. |
| `cost_cap` | float, above 0 | Only solutions costing at most this are computed. |
| `number_of_systems` | int above 0, optional | Fleet size across all sites, used only for the `availability` column and its target lookups. |
| `start_at_pipeline_mean` | bool, default `False` | Whether the table starts at the mean of each of its pipelines, rounded down, instead of at no stock (see the range below). |

Site names and SRU names are each unique, no site shares a name with an
SRU, and none is `depot`, since each names a stock column of the result.

## Raw input (`raw_schema.py`)

`DepotMultiSiteSingleLRUMultiSRURawInput` and `resolve()`. As tables it is
four sheets, each one a sheet other models have too, with the same
columns:

- `items` — exactly one `ItemRawInput` row, the LRU: `item_name`,
  `unit_price`, `repair_turnaround_time_sru_in_stock`,
  `repair_turnaround_time_sru_in_stock_unit`, `quantity_per_system` and
  `start_at_pipeline_mean`. Here `repair_turnaround_time_sru_in_stock` may be
  0, as in Model 4, and `unit_price` is the price of a spare LRU wherever no
  other is given. The LRU's own demand-rate columns of Models 1 and 4 are not
  read: the sites give it.
- `sites` — one `SiteRawInput` row per site: Model 3's row (its demand
  rate in any of Model 1's four ways, and optionally `number_of_systems`,
  the systems operating from it), and optionally `unit_price`, the price of
  a spare LRU held at that site. Model 3 does not read that column.
- `srus` — one `SRURawInput` row per SRU: Model 4's row, with its two ways
  of giving the SRU's demand rate (`INPUT_PATHS`, below).
- `settings` — one row: `transit_time_site_to_depot` and
  `transit_time_depot_to_site`, each with its `_unit`;
  `depot_unit_price`, optionally, the price of a spare LRU held at the
  depot; `cost_cap`; `number_of_systems`. It has no `approximation` column: Models 3 and 4
  read that one, so a workbook holding it can still run this model, which
  ignores it.

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU; `item` when blank. | — |
| `items` | `unit_price` | Price of a spare LRU wherever no other is given (required). | price |
| `items` | `repair_turnaround_time_sru_in_stock` | Mean time to repair a removed LRU at the depot's workshop, from its arrival there to the shelf, when a spare of the SRU it needs is in stock; may be 0. The model adds the wait for a spare SRU, so a measured turnaround time, which has it, would count it twice; it also adds the transit both ways and a site's wait while the depot has none (required). | `repair_turnaround_time_sru_in_stock_unit` |
| `items` | `repair_turnaround_time_sru_in_stock_unit` | Time unit of `repair_turnaround_time_sru_in_stock`. | time unit |
| `items` | `quantity_per_system` | Units of the LRU installed on each system; 1 when blank. It enters no rate, only the `precompute` warning that the availability takes the units as one (see the range). | units |
| `items` | `start_at_pipeline_mean` | TRUE to start the table at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `sites` | `site_name` | Label of the site (required). | — |
| `sites` | `demand_rate` | Removals at this site, if already known. | per `demand_rate_time_unit` |
| `sites` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `sites` | `operating_hours_per_system` | Operating hours per system. | hours per `operating_hours_time_unit` |
| `sites` | `operating_hours_time_unit` | Time unit of `operating_hours_per_system`. | time unit |
| `sites` | `mtbr_hours` | Mean time between removals (MTBR) on one system, in operating hours. | operating hours |
| `sites` | `mtbr_calendar_time` | Mean time between removals (MTBR) on one system, in calendar time. | `mtbr_calendar_time_unit` |
| `sites` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `sites` | `removals_per_1000_hours` | Removals per 1,000 operating hours. | per 1,000 operating hours |
| `sites` | `number_of_systems` | Systems operating from this site. | systems |
| `sites` | `unit_price` | Price of a spare LRU held at this site; the item's `unit_price` when blank. | price |
| `srus` | `sru_name` | Label of the SRU (required). | — |
| `srus` | `unit_price` | Price of one spare of this SRU (required). | price |
| `srus` | `repair_turnaround_time` | Mean time from the removal of this SRU from the LRU to its return to the shelf of the same workshop, every wait in between included: the model adds none (required). | `repair_turnaround_time_unit` |
| `srus` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `srus` | `demand_rate` | Removals of this SRU from the LRU, if known. | per `demand_rate_time_unit` |
| `srus` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `srus` | `share_of_lru_removals` | Fraction of the LRU's removals in which this SRU is the one to replace (above 0, at most 1). | fraction |
| `settings` | `transit_time_site_to_depot` | Mean time from the removal of a unit at a site to its arrival at the depot's workshop (required). | `transit_time_site_to_depot_unit` |
| `settings` | `transit_time_site_to_depot_unit` | Its time unit. | time unit |
| `settings` | `transit_time_depot_to_site` | Mean time from the dispatch of a spare at the depot to its arrival at the site; the model adds the wait while the depot has none (required). | `transit_time_depot_to_site_unit` |
| `settings` | `transit_time_depot_to_site_unit` | Its time unit. | time unit |
| `settings` | `depot_unit_price` | Price of a spare LRU held at the depot; the item's `unit_price` when blank. | price |
| `settings` | `cost_cap` | `C^max`; when blank, see `resolve()`. | cost |
| `settings` | `number_of_systems` | Fleet size across all sites; when blank, see `resolve()`. | systems |

The input paths (`INPUT_PATHS`), a site's being Model 1's and an SRU's
Model 4's:

| Target field | Path | Columns | Demand rate |
|---|---|---|---|
| `demand_rate` of the site | `direct` | `demand_rate` | as given |
| `demand_rate` of the site | `derived` | `operating_hours_per_system`, `mtbr_hours`, `number_of_systems` | Model 1's |
| `demand_rate` of the site | `calendar` | `mtbr_calendar_time`, `number_of_systems` | Model 1's |
| `demand_rate` of the site | `removal_rate` | `operating_hours_per_system`, `removals_per_1000_hours`, `number_of_systems` | Model 1's |
| `demand_rate` of the SRU | `direct` | `demand_rate` | as given |
| `demand_rate` of the SRU | `share` | `share_of_lru_removals` | the fraction of the LRU's removals in which this SRU is the one to replace (above 0, at most 1), of the sites' demand rates added up |

Every path gives the site's removals as the workshop receives them, all
installed units together: `quantity_per_system` does not enter the rate. Every
removal that sends a unit to the workshop counts, scheduled ones included,
since each needs a spare; a mean time between failures (MTBF) is another
figure. Models 8 and 9 read their `mtbr_hours` and `removals_per_1000_hours`
(Model 8 also `mtbr_calendar_time`) per installed unit, as their sources
define them, so where a part has more than one unit per system
(`quantity_per_system` above 1) the same column means a different rate to
them.

Validation refuses repeated site names (`repeated_site_name`), a site named
`depot` (`reserved_site_name`), repeated SRU names (`repeated_sru_name`),
an SRU named `depot` (`reserved_sru_name`) and an SRU named like a site
(`sru_named_as_site`), the last three reported on the `srus` sheet.

### `resolve(raw)`

`resolve()` converts every time to days and every rate to per day. A price of
a spare LRU left blank at the depot or at a site is the item's `unit_price`,
so a workbook giving one price, as Model 3's does, runs with that price
everywhere. When `cost_cap` is omitted it is the cost of Model 1's
`default_max_stock_level` of spare LRUs, each at the dearest of the depot's
and the sites' prices, for the whole fleet's pipeline with no stock anywhere:
every removed LRU in transit or repair, and every removed SRU in repair. When
`number_of_systems` is omitted on `settings`, it is the sites' added up, if
every site gives one.

## Computation (`compute.py`)

The demand rate, the times and what the cost cap leaves for the sites
(`lru_demand_rate`, `depot_time`, `workshop_input`, `cost_cap_allowance`,
`site_spares_within`) are in `pipelines.py`, Steps 1 and 2 (`sru_solutions`,
`depot_lru_table`, `depot_curves`, `depot_solutions`) in `depot.py`, and Step
3 and the functions after it in `compute.py`, from which all of them can be
imported.

The source's procedure has three steps, each built from earlier models:

1. The SRU stocks at the depot, by Model 2's marginal allocation, as in
   Model 4.
2. For each SRU stock of Step 1, the LRU stock at the depot, growing from
   0, with none at the sites; then the convex hull of all those curves.
   This is Model 4's procedure for the depot's workshop, whose LRU repair
   time includes the transit to the depot.
3. For each efficient solution of Step 2, the LRU stock at the sites, by
   Model 2's marginal allocation over the sites, each at its own price,
   as in Model 3; then the convex hull of all those curves.

The cost cap is applied as in Model 4: a solution costing no more than a
billionth of a spare of the cheapest kind at the depot (an SRU or the
LRU) over `cost_cap` is within it (`cost_cap_allowance(params)`).

The efficient curve is the source's heuristic, which the source says gives
a very good approximation in most cases without proving it. Enumerating
every stock of small cases shows it can miss efficient solutions in three
ways:

- In Step 1, as in Model 4: with unequal SRU prices, Model 2's marginal
  allocation can skip the SRU stock that is best for a budget.
- In Step 2, which decides the depot stock with no stock at the sites: a
  depot stock that is not efficient there can be part of an efficient
  solution once the sites hold stock, and Step 3 never sees it.
- In Step 3, when the sites' prices differ, as in Step 1: Model 2's
  marginal allocation ends at the first step that would take the cost
  over the cap, so what the rest of the cap would still buy at a cheaper
  site is never tried, and that stock can be efficient.

With one price at every site, Step 3 has no miss of its own: every site
spare costs the same and each site's backorders are convex in its stock,
so the marginal allocation gives the best split of every number of site
spares. With unequal prices, the marginal allocation still gives every
vertex of the boundary of one Step 2 solution's site stocks, as Model 2
does, but only up to the step that ends it. Enumerating every stock of 324
small cases (two sites, two SRUs, caps of 4 to 8 spares, depot and site
prices from 1 to 3), Step 3 missed an efficient solution in 18 of the 252
whose two sites' prices differ and in none of the other 72; every missed
stock cost the cap, or less by at most the price of one site spare. This is part
of the source's heuristic, and is not corrected. When an
efficient solution is missed, a point the curve marks efficient can lie
above the boundary of all solutions. The tests keep one case of each
kind.

### Least stocks

The functions below with `least_stocks` take a stock by name (0 where it is
left out): `depot`'s and each site's of the LRU, and each SRU's. Model 11
sets it to the existing quantity; this model's own input has no such column. The
three steps start at those stocks, at a cost of 0, no row holds less
anywhere, and `cumulative_cost` and `cost_cap` count what is above them,
while the `stock_level_*` columns are the whole stock. Step 2 still takes
the sites to hold nothing, as the source has it, whatever their least stocks,
which enter in Step 3. In `work` every table also has the rows below them.

### `lru_demand_rate(params)`

The sites' demand rates added up: the rate at which removed LRUs reach the
workshop.

### `depot_time(params)`

The transit time to the depot and the repair time together.

### `workshop_input(params)`

The depot's workshop as Model 4's input, for Steps 1 and 2: the LRU (named
`depot`) at the depot's price, with `depot_time` as its repair time, the
SRUs and the cost cap, under METRIC.

### `sru_solutions(params, *, raised_precision=False, least_stocks=None)`

Step 1: Model 4's `sru_steps` on `workshop_input`, every SRU solution whose
cost is within the cap, with Model 4's `sru_solutions` columns (index
`sru_step`).

### `depot_lru_table(params, sru_ebo, max_stock_level, *, raised_precision=False)`

The LRU's backorder table at the depot for every depot stock up to
`max_stock_level`, given the SRUs' summed expected backorders, and the name
of the distribution taken for the number of LRUs on their way to the
workshop or in it. That number's mean comes from the workshop's demand
rate, `depot_time` and the SRUs' summed backorders, as in Model 4. The
distribution:

- Poisson: Model 1's `backorder_table` for that mean.
- Empty (Model 3's `empty_pipeline_table`) where the mean, as a time
  per unit of the demand rate, is not positive as a double: only with
  no transit time to the depot, no repair time and the SRUs'
  backorders at or below zero in the arithmetic used (`postcheck`
  reports it).

### `depot_curves(params, *, raised_precision=False, least_stocks=None)`

Step 2's curves: for each SRU solution in turn, a table over every depot
stock the cap leaves for it, from 0, or its least, up, with no stock at the
sites (a
generator). In doubles the depot's backorders are computed for many SRU
solutions together (`logistics_optim.tails.grouped_backorders`), with the
values `depot_lru_table` has. Columns:

- `stock_level_depot` and one `stock_level_<sru_name>` per SRU;
- `sru_step`, the SRU solution's step;
- `cumulative_cost`;
- `expected_backorders`, the sites' with no stock there;
- `depot_expected_backorders`, the depot's backorders of the LRU;
- `sru_expected_backorders`, the SRU solution's summed backorders;
- `depot_distribution`: `poisson` or `empty`.

### `depot_solutions(params, *, raised_precision=False, least_stocks=None)`

Step 2's convex hull: Model 4's `efficient_curve` over `depot_curves`,
every point with `efficient`, whether it is one of Step 2's efficient
solutions.

### `cost_cap_allowance(params)`

How far over `cost_cap` a solution may cost and still be within it.

### `site_spares_within(params, budget)`

For each site, the most spare LRUs there alone that `budget` pays for, with
that allowance.

### `lru_cost(params, depot_stock, site_stock)`

The cost of the LRU spares at the depot and at the sites, for each row of
`site_stock`. It counts the spares at each price first and multiplies once
per price, so that two stocks with as many spares at every price cost
exactly the same: with one price, the same total LRU stock.

### `site_tables(params, depot_ebo, max_stock_levels, *, raised_precision=False)`

Each site's backorder table for every site stock up to its entry in
`max_stock_levels`, at its own price, given the depot's expected backorders
of the LRU. A site's pipeline is Poisson, with the mean Model 3 gives it
from the transit time from the depot and the depot's backorders. It is
Model 1's `backorder_table`, or Model 3's `empty_pipeline_table` where the
pipeline time is not positive as a double: only with no transit time from
the depot and the depot's backorders at or below zero in the arithmetic
used (`postcheck` reports it). Sites with the same demand rate and stock
range share one table, each with its own name and price (as in
Model 1's `backorder_tables`).

### `site_distribution(params, site, depot_ebo, number=float)`

A site's pipeline in `site_tables` as its mean and its excess over a
Poisson's variance, 0, in `number`s (`float` or `Decimal`), the form
`logistics_optim.availability.fleet_systems` takes: a mean of 0 where the
pipeline is empty.

### `site_curve(params, depot_solution, *, raised_precision=False, least_stocks=None)`

Step 3 for one of Step 2's solutions (a row of `depot_solutions`): Model
2's `efficient_solutions` over `site_tables`, each site's spares at its own
price, one row per number of site spares while the total cost is within the
cap. As in Step 1, the step that would take the cost over the cap ends the
sequence and is dropped; each site's table reaches one spare past what the
rest of the cap buys there, so that step can be taken. Columns: the
depot's, each site's and each SRU's stock, `sru_step`, `cumulative_cost`
(`lru_cost` and the SRUs'), `expected_backorders` (the sites' added up),
the Step 2 solution's `depot_expected_backorders`,
`sru_expected_backorders` and `depot_distribution`, and `site_distribution`
(`poisson` or `empty`).

### `restricted_curves(params, *, raised_precision=False, least_stocks=None)`

Step 3's curves, gathered by SRU solution (a generator; in doubles the
sites' tables of many of Step 2's solutions are computed together, with the
values `site_tables` has): for each SRU
solution that one of Step 2's efficient solutions has, the `site_curve`s of
those solutions, keeping at each cost the row with the least expected
backorders, and of equal ones the one with the least depot stock. With one
price everywhere, a cost is a total LRU stock (depot and sites together). A
row left out costs the same as one kept and has no fewer expected
backorders, so the efficient curve is the same; leaving it out is what
keeps the table within `table_rows`. The set of efficient solutions can be
smaller than the source's: when two stocks of the same cost have equal
expected backorders, the source counts both, and the table keeps only one:
the one with the least depot stock, or, when they differ only by rounding,
the lower.

### `efficient_curve(restricted)`

Model 4's function, re-exported: every point sorted by cost and, among
equal costs, by expected backorders (index `solution`), with `efficient`,
whether it lies on the southwestern boundary of their convex hull, a vertex
or on an edge.

### `analytic_efficient_curve(params, *, raised_precision=False, least_stocks=None)`

`efficient_curve(restricted_curves(params))`; this is `SPEC.core_table`. It
has the columns of `site_curve` and `efficient`, and every solution
`restricted_curves` keeps, not only the efficient ones. With
`number_of_systems` it also has `availability`, right after
`expected_backorders`: the whole fleet's expected share of systems up, `1 -
systems_down / number_of_systems`
(`logistics_optim.availability.share_up_availability`). As in Model 3, a
system carries one LRU and waits for a spare at a site, so every site
backorder is an empty slot on a system (depot and SRU backorders delay
resupply and hold down no system themselves), and at most the whole fleet
is down. It is in [0, 1], and above `1 - expected_backorders /
number_of_systems` where the sites' backorders can exceed the fleet.

### `systems_down(params, table, *, raised_precision=False)`

The expected systems down at each row of a Step 3 table: E[min(B, N)] for
the sites' backorders (5.6) added up, B, and the fleet N. For each of Step
2's solutions in the table (rows of one `depot_expected_backorders`) it
sums the levels of each site's pipeline (`site_distribution`) up to N past
its largest stock there and, as Model 3's `systems_down` does, takes EBO(s)
- EBO(s + N) with one site (in doubles neither time nor memory grows with
N) or convolves the sites' backorder distributions at the row's stock with
several (`logistics_optim.availability.fleet_systems`; at raised precision
`decimal_fleet_systems_down`, from `site_tables` continued past their last
rows). In doubles they are joined in pairs, the pairs in pairs, and so on,
each row taking from the row before it in the same solution the joins the
two have alike; at raised precision one after another for every row. METRIC gives
only each site's own distribution; taking the sites as independent is this
package's assumption, made because the share of systems up needs their
joint distribution and the source does not define it. The sites' backorders
rise together through the depot's. Where two sites' joint distribution is
positively quadrant dependent, joining the same marginals independently
understates the share of systems up; three sites or more need a stronger
notion of dependence. In an exact two-site check of Model 3's setup (a
Poisson depot pipeline) that held on every row. The column is no bound on
the true share: the marginals are themselves approximate, in their mean and
their shape, and can put it on either side (see the package README's
Availability section). A `Series` in the run's arithmetic: `Decimal`s at
raised precision. The sites' own fleet sizes are not kept after
`resolve()`, so a site's backorder may count against a system of another
site; per site the share of systems up would be no lower than this column.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Re-exported unchanged from Model 1.

### `basket_for_availability_targets(table, availability_targets)`

Model 4's function, re-exported: for each target, the cheapest computed
solution whose `availability` meets it, which need not be efficient, with
its index as `solution`.

## Range, precision and checks

`pipeline_means`, `raised_precision_needed` and `check_computable` are in
`pipelines.py`, `precompute` and `postcheck` in `checks.py`, `table_rows`,
`work` and `steps_1_2_work` in `bounds.py`; `compute.py` imports them all.

With `start_at_pipeline_mean` on, each SRU starts at the mean number of its
units in repair, and the LRU at the depot and at each site as in Model 3: at
the depot the mean number on their way to it or in repair there when no SRU is
waited for, at a site the mean number on their way to it when the depot has
one to send, each rounded down.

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
item: each site's demand rate, as given, is that of all its units, and a
backorder is a unit missing from any system there. `availability` is still
`1 - systems_down / number_of_systems`, with `systems_down` taking every
missing LRU to hold down a system of its own. It is therefore not the
share of systems with all their units installed: two units missing from
the same system hold down one system, not two. This is a mild limitation:
the table is computed, and `precompute` records a `warning` for each item
with a quantity above 1 when the input gives `number_of_systems` (without
it there is no availability column). With a `quantity_per_system` of 1,
the default, nothing changes.

### `pipeline_means(params)`

Gives the largest mean each pipeline has: the LRU's at the depot with no
SRU stock (named `depot`), each SRU's, and each site's with no stock at the
depot or of any SRU.

- In doubles every row of every table is summed from its definition
  (`logistics_optim.tails`), which keeps its relative precision at any mean
  and any stock.
- With `raised_precision=True` the computation runs in 50-digit decimal
  arithmetic (`DECIMAL_DIGITS`), all three steps of it: the SRU and site
  tables follow by the source's recursions and keep their `Decimal` values,
  as do the SRUs' sums, and the results are rounded to doubles; the depot's
  table is computed in that arithmetic and rounded to doubles. The depot's
  and the sites'
  pipeline times are passed to Model 1's `backorder_table` as doubles, so
  they carry a relative error of about `1e-16` either way. Far beyond a
  pipeline's mean the recursions lose their digits, as Model 1's do, where
  doubles keep theirs.
- A mean that is not a finite double is refused, and at raised precision
  one above `1e49` (`logistics_optim.precision.DECIMALS_RESOLVE_UP_TO`),
  where 50 digits do not resolve the recursions' subtractions:
  `check_computable` raises `ValueError` naming the depot, the SRU or the
  site, before anything is computed.
- With one price of a spare LRU at the depot and every site, in doubles,
  `analytic_efficient_curve` takes an SRU solution's depot stocks in turn
  only as far as one can still give a row of its table; `restricted_curves`
  goes through them all. One cost is then one total LRU stock, of which a
  larger depot stock leaves fewer spares for the sites. No site waits less for
  the depot than where the depot has its fewest backorders, so with any depot
  stock a number of site spares leaves at least the backorders that it leaves
  with that wait (`_least_backorders`, over Model 3's
  `least_site_backorders`). Once that least is at or above the fewest
  backorders found, at every total LRU stock from the next depot stock on, no
  later one has fewer anywhere, and of equal rows the first is kept (Model 3's
  `FewestBackorders`). For rounding the least is lowered first, as in Model 3.
  It is computed at most once, and only when a depot stock has gained nothing.
  Every depot stock is gone through with several prices, as the 96 of the
  example are, since a later one can then hold a cost that no earlier one
  has; where each one gains a row; with stocks far below the pipelines'
  means; and at raised precision. With the depot's price at its sites too,
  the example goes through 72 of its 96. `work` counts them all.
- The table has at most a row per SRU solution and cost, but
  the work grows with the number of Step 2's efficient solutions times
  the LRU spares left for each, and with the number of sites, each of
  which gets its own table for each of those solutions: the example's
  1,566 rows take about 0.14 seconds in version 0.28.4 (0.04 of it without
  the availability, and 0.35 of 1.4 s at raised precision), while 150 sites
  at a `table_rows` of about 15,000 take 2.4 seconds (the example with each
  of its three sites replaced by fifty, each at a fiftieth of its demand
  rate and an eighth of its price). The default
  `cost_cap` (when the raw input leaves it blank) can allow far more when the SRUs are much cheaper than the LRU, the usual
  case: on the example's input Model 4's bound on Step 2 alone is then
  about 156,000, and `table_rows` about 23 million. A caller with a bound
  on the rows should give `cost_cap`, and can check `table_rows` first.

### `raised_precision_needed(params, *, raised_precision=False)`

Whether the computation runs in decimal arithmetic: only when
`raised_precision` asks for it.

### `check_computable(params, *, raised_precision=False)`

Raises the `ValueError` above. `analytic_efficient_curve`,
`restricted_curves`, `depot_curves`, `sru_solutions` and `precompute`
call it.

### `precompute(raw, params, *, raised_precision=False)`

Records, when `raw` has them, each site's Model 1 input path check and each
SRU's Model 4 path checks. It gives a `warning` when the SRUs' demand
rates add up to more than 1% away from the sites' (`sru_rate_checks(params)`,
which Model 11 records for each family): the sites' sum is used
as the workshop's demand rate, and each SRU's own rate for its pipeline;
and the `quantity_per_system` warning of the range above (`logistics_optim.availability.pooled_units_checks`).
It records as `info` each price of a spare LRU left blank, at the depot or
at a site, and taken from the item's `unit_price`, and a `cost_cap` left
blank with the value it was given. Then the checks of the start at the
pipelines' means, one `info` check saying
the computation runs in doubles, with the largest pipeline mean, or, when
asked, in decimal; and an `info` check naming the
approximation, METRIC (`approximation_check()`).

### `postcheck(params, table, *, raised_precision=False, least_stocks=None)`

Gives a `warning` for each of:

- `expected_backorders`, `depot_expected_backorders` or
  `sru_expected_backorders` below zero;
- `expected_backorders` going up with the site stock on one of Step 3's
  curves (one SRU solution and depot stock): with prices that differ,
  more LRU stock elsewhere can cost more and back order more, so only
  one curve is compared;
- with one price at the depot and every site, `expected_backorders` going
  up with the total LRU stock on one SRU solution's curve, where each row
  is the least backorders at its total LRU stock;
- `availability` outside [0, 1], or below `1 - expected_backorders /
  number_of_systems` by more than rounding
  (`logistics_optim.availability.availability_findings`).

It suggests raised precision when the table was computed in doubles, and
gives one `info` check when it finds nothing. It also records the rows where
the depot's or the sites' pipelines were taken as empty: `info` in doubles,
where their mean is below the smallest positive double, and a `warning` at
raised precision, whose recursions lose it sooner.

### `table_rows(params, *, raised_precision=False, least_stocks=None)`

An upper bound on the rows of `analytic_efficient_curve(params,
raised_precision=raised_precision)`, computed without Step 3. The table has
at most one row per SRU solution and cost, and Step 3 gives each of Step
2's efficient solutions a curve of at most one row per spare that the rest
of the cap buys at the cheapest site.

- When Model 4's `table_rows` on `workshop_input`, a bound on Step 2's
  points, is at most `STEP_2_ROWS_COMPUTED` (20,000, about 0.02 seconds of
  Step 2 in version 0.28.4), and `steps_1_2_work` at most
  `STEPS_1_2_WORK_COMPUTED` (see `work`), `table_rows` computes Steps 1 and 2, at the precision
  given, and counts those curves. Which of Step 2's points are
  efficient can differ between doubles and decimals within rounding,
  so pass the precision the table will be computed in. Computing Step
  2 raises `check_computable`'s `ValueError` where it applies. On the
  example the bound is 1,931 for 1,566 rows.
- Otherwise nothing is computed: every point of Step 2 is counted
  with a curve as long as the whole cap buys, which is far looser. On
  the example's input with a cap of 3.1 million (Model 4's bound
  20,823) it is 1,124,442 for 2,749 rows. A caller declining tables
  over some number of rows can then decline an input whose table is
  within it: with 100 SRUs (the example's three repeated) and a cap of
  1 million, the bound is 42,174 for 2,213 rows.
- With one price at the depot and every site, a cost is a total LRU
  stock, so Model 4's bound holds as well, and the lower of the two
  is given.

### `work(params, *, raised_precision=False, least_stocks=None, started=False)`

An upper bound on the elementary steps `analytic_efficient_curve` takes at
that precision, in Model 1's unit, known without running Step 3. Unlike the
other models' `work`, it may compute Steps 1 and 2, and then raises where
`table_rows` raises (`check_computable`'s `ValueError`).

- `steps_1_2_work` bounds Steps 1 and 2 (below).
- Without computing anything, Step 3 is bounded by giving every point
  of Step 2 a curve: with b left after its depot stock, site tables of
  at most (b + `cost_cap_allowance`) / c_0j + 3 rows and Model 2's
  allocation over them for at most b / min c_0j + 3 steps, each a
  point. The allowance, a billionth of the cheapest of the depot's and
  the SRUs' prices, adds many rows only where those prices are far
  above the sites'. Summed over a depot table, b falls by c_00 a row,
  so that sum is quadratic in B, and `sum_over_states` bounds it over
  the SRU solutions. As only some of Step 2's points are efficient,
  this is far above the run. On the two inputs of `tests/test_work.py`
  it applies to, both with the example's fleet of 36, it is about 1,200 (the
  one whose steps run far past the SRUs' pipelines) and 2,400 times (`Step 2
  not computed`) in version 0.28.4; without the fleet about 2,100 and 2,800.
- Steps 1 and 2 are computed, at the precision given, only where
  `table_rows` computes them too (Model 4's bound on Step 2's points
  at most `STEP_2_ROWS_COMPUTED`, and `steps_1_2_work` at most
  `STEPS_1_2_WORK_COMPUTED`, 2,000,000, a few seconds: many SRUs can
  make Step 1 slow below the first threshold), and where the bound above is at
  least `STEPS_1_2_PAY_OFF` (10) times `steps_1_2_work` and finite (an
  infinite one is returned as it is); below that it
  is already within 10 times of the bound on Steps 1 and 2, and
  computing them would cost about as much as the run. With
  `start_at_pipeline_mean`, or `started` where `least_stocks` are such a
  start (Model 11's), once is enough: the start lowers the bound without
  Steps 1 and 2 more than the run, and `work` is not to grow by it. Step 3 is then
  counted on Step 2's efficient solutions alone, in a constant time
  each: with b of the cap left for the sites, `CURVE_WORK` (1,500),
  and per site `CURVE_SITE_WORK` (60) and a table of at most (b +
  `cost_cap_allowance`) / c_0j + 2 rows (`site_curve`'s), and Model
  2's allocation over them for at most `allocation_steps` steps at the
  cheapest site's price, each a point; and once, Model 4's `RUN_WORK`
  (3,000) for the run's own overhead, which is most of a small run.
- With `number_of_systems` N, both bounds add `systems_down`'s work
  (`_availability_terms`): each of Step 3's curves has its sites'
  tables computed twice, the second time up to N levels further,
  and each point
  `logistics_optim.availability.fleet_systems_down_work`, up to N x N
  products for each site after the first, as for a point that has nothing
  alike with the one before it: at raised precision, where
  each is a `Decimal`'s, the largest term with a large fleet (the
  example with a fleet of 300, in version 0.28.4: 0.18 s in doubles, 41
  s at raised precision, `work` 8.5e7).
- The bound, at 2.5 microseconds a unit, is then about 5 to 86 times the
  run in version 0.28.4 on the inputs of `tests/test_work.py`, all with a
  fleet of 36 to 300 (31 on the example, 39 just below
  `STEP_2_ROWS_COMPUTED`, 51 with a fleet of 300, and the most with 30
  sites, whose rows share most of the joins the bound counts in full). Outside the test, sites
  far cheaper than the depot ran at no more than 0.1 microseconds per unit
  (those 150, and the example's three, or thirty made of them the same way,
  at a twentieth of the price).
- Evaluating it takes about as long as Steps 1 and 2 of the run: 4%
  to 54% of the run in version 0.28.4 on the inputs of
  `tests/test_work.py` (12% on the example, the most with sites far cheaper
  than the depot), and up to about as long as
  the run where Step 2 is most of it and the bound without it is still over 10 times looser
  (many SRU solutions, few of them efficient); `STEPS_1_2_WORK_COMPUTED`
  keeps that to a few seconds.

### `steps_1_2_work(params, *, in_decimal, least_stocks=None)`

Bounds Steps 1 and 2: Model 4's `step_1_work` on `workshop_input`, and for
each SRU solution, with B of the cap left, `DEPOT_CURVE_WORK` (1,000) and a
depot table of at most B / c_00 + 2 rows, each a point of Step 2; Model 2's
`sum_over_states` bounds the sum over the SRU solutions.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Model 4's: each SRU solution's curve as a thin line, the efficient points
joined as the efficient curve.

### `plot_stock_levels(table)`

Model 4's `plot_stock_levels_by_item`: the LRU's stock at the depot and at
each site, and each SRU's, along the efficient curve.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (an engine operated from
  Model 3's three sites, with Model 4's three SRUs, a price of its own at
  the depot and at one site, the item's at the other two; the 80% target
  needs spare engines at the depot and at every site and spares of every
  SRU),
  the one in `examples/depot_multi_site_single_lru_multi_sru.xlsx`; it is
  `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_curve`), with the `items`, `sites`,
  `srus` and `settings` sheets above.

Several LRU types, each with its own SRUs, are Model 11, which runs this
model's `analytic_efficient_curve` for each.
