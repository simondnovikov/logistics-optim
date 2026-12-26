# Model 6: a central depot and several sites, one LRU, lateral supply between sites

Model 3's system — one type of repairable item ("LRU") held at a central
depot, which has the only workshop, and at several sites — where a site
with a backorder can be supplied by another site that has a spare, after
Sherbrooke, *Multi-Echelon Inventory Systems with Lateral Supply: A
Technical Note* (LMI, 1988). The result is Model 3's efficient curve with
the expected backorders under lateral supply, which lie between two bounds
the table also holds.
This file documents the code in this directory — how to use the schemas
and what each function computes.

## Final input (`schema.py`)

`DepotMultiSiteSingleLRULateralInput`, every time in days and every rate
per day (the source's interpolation is a regression fitted in those units).
Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text, default `item` | As in Model 3. |
| `unit_price` | float, above 0 | As in Model 3. |
| `repair_turnaround_time` | float, above 0 | As in Model 3; what lateral supply saves is taken off a site's wait. |
| `transit_time_site_to_depot` | float, at least 0 | As in Model 3. |
| `transit_time_depot_to_site` | float, at least 0 | As in Model 3; also the source's order and shipping time S. |
| `lateral_transit_time` | float, at least 0 | Mean time from the dispatch of a spare at another site to its arrival at the site that lacks it, in days, the same between any two sites; may be 0. |
| `sites` | list of at least two `Site` | Model 3 `Site`s (`site_name`, `demand_rate`), names unique and none `depot` or `pooled system` (`POOLED`, the pooled system's label in the checks). |
| `cost_cap` | float, above 0 | As in Model 3. |
| `number_of_systems` | int above 0, optional | As in Model 3. |
| `start_at_pipeline_mean` | bool, default `False` | Whether the table starts at the mean of each of its pipelines, rounded down, instead of at no stock (see the range below). |

There is no `approximation`: the source's bounds are VARI-METRIC's.
`as_model_3()` gives Model 3's input for the same depot and sites, under
`vari-metric`.

## Raw input (`raw_schema.py`)

`DepotMultiSiteSingleLRULateralRawInput` and `resolve()`. As tables it is
Model 3's three sheets, with the same row classes (`ItemRawInput`,
`SiteRawInput`) and column names:

- `items` — exactly one row: `item_name`, `unit_price`,
  `repair_turnaround_time`, `repair_turnaround_time_unit`,
  `quantity_per_system`, `start_at_pipeline_mean`.
- `sites` — at least two rows: `site_name` and the demand rate in any of
  Model 1's four ways (`INPUT_PATHS` is Model 1's).
- `settings` — one row: both of Model 3's transit times and
  `lateral_transit_time`, each with its own `_unit` column; `cost_cap`;
  `number_of_systems`. Model 3's `approximation` column is not read.

Site names must differ (`repeated_site_name`) and none may be `depot` or
`pooled system` (`reserved_site_name`). A time unit is one of `hour`,
`day`, `week`, `month`, `year`, `day` when blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU; `item` when blank. | — |
| `items` | `unit_price` | Price of one spare, the same at the depot and every site (required). | price |
| `items` | `repair_turnaround_time` | Mean time from a removed unit's arrival at the depot's workshop to the depot's shelf, the waits in the workshop included. The model adds the transit both ways and a site's wait while the depot has none, less what lateral supply saves (required). | `repair_turnaround_time_unit` |
| `items` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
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
| `settings` | `transit_time_site_to_depot` | Mean time from the removal of a unit at a site to its arrival at the depot's workshop (required). | `transit_time_site_to_depot_unit` |
| `settings` | `transit_time_site_to_depot_unit` | Its time unit. | time unit |
| `settings` | `transit_time_depot_to_site` | Mean time from the dispatch of a spare at the depot to its arrival at the site; the model adds the wait while the depot has none (required). | `transit_time_depot_to_site_unit` |
| `settings` | `transit_time_depot_to_site_unit` | Its time unit. | time unit |
| `settings` | `lateral_transit_time` | Mean time from the dispatch of a spare at another site to its arrival at the site that lacks it (required). | `lateral_transit_time_unit` |
| `settings` | `lateral_transit_time_unit` | Its time unit. | time unit |
| `settings` | `cost_cap` | `C^max`; when blank, Model 3's default. | cost |
| `settings` | `number_of_systems` | Fleet size across all sites; when blank, Model 3's default. | systems |

Each row of `sites` gives its demand rate by one of `INPUT_PATHS`
(Model 1's):

| Target field | Path | Columns |
|---|---|---|
| `demand_rate` of the site | `direct` | `demand_rate` |
| `demand_rate` of the site | `derived` | `operating_hours_per_system`, `mtbr_hours`, `number_of_systems` |
| `demand_rate` of the site | `calendar` | `mtbr_calendar_time`, `number_of_systems` |
| `demand_rate` of the site | `removal_rate` | `operating_hours_per_system`, `removals_per_1000_hours`, `number_of_systems` |

Every path gives the site's removals as the workshop receives them, all
installed units together: `quantity_per_system` does not enter the rate. Every
removal that sends a unit to the workshop counts, scheduled ones included,
since each needs a spare; a mean time between failures (MTBF) is another
figure. Models 8 and 9 read their `mtbr_hours` and `removals_per_1000_hours`
(Model 8 also `mtbr_calendar_time`) per installed unit, as their sources
define them, so where a part has more than one unit per system
(`quantity_per_system` above 1) the same column means a different rate to
them.

`as_model_3()` gives Model 3's raw input for the same data.

### `resolve(raw)`

`resolve()` is Model 3's `resolve()` of it (every time in days, every rate per day, Model
3's defaults for `cost_cap` and `number_of_systems`), with the lateral
transit time converted to days.

## Computation (`compute.py`)

The source's three quantities, the interpolation, and the bounds and the
table, from the final input.

### `order_and_shipping_time(params)`

S: `transit_time_depot_to_site`.

### `depot_repair_and_transit_time(params)`

R: Model 3's depot time, `transit_time_site_to_depot + repair_turnaround_time`,
the time from a removal at a site to the end of its repair at the depot.

### `average_site_demand(params)`

D: the sites' demand rates added up, over the number of sites.

### `pooled_pipeline_mean(params)`

The mean number of units in repair and resupply in the whole system,
lambda_0 (R + S): the pooled system's Poisson mean.

### `interpolation_parameter(params)`

A, the source's regression on S, R and D (`REGRESSION_CONSTANT`,
`REGRESSION_TERMS`). Computed in logarithms; `inf` where it is beyond a
double; `ValueError` at S = 0.

### `interpolation_value(params)`

F, the source's interpolation value from A and the lateral transit time T:
the share, between 0 and 1, of the gap between the bounds that is left with
lateral supply. 0 at T = 0 whatever A is; it rises towards 1 as T grows.
A T is taken as log A + log T.

### `check_interpolation_defined(params)`

`ValueError` at S = 0 with T above 0, where F has no value.

### `pooled_table(params, *, raised_precision=False)`

The lower bound: Model 1's `backorder_table` for the whole system as one
site holding all the stock (the sites' demand rates added up, and the time
from a removal to the end of repair plus the order and shipping time), for
every total stock up to `max_total_stock`.

The upper bound is Model 3's `analytic_efficient_curve` of
`as_model_3()`: at each total stock, Model 3's best split between the
depot and the sites, and its expected backorders with no lateral supply.

### `lateral_curve(curve, pooled, interpolation)`

The core algorithm. It takes the tables, not the schema: Model 3's
efficient curve (index `total_stock`), a table of the lower bound by
`stock_level`, and F, and gives at each total stock the expected backorders
under lateral supply, between the two bounds. Columns: Model 3's
(`stock_level_depot`, one `stock_level_<site_name>` per site,
`cumulative_cost`, `depot_expected_backorders`,
`depot_backorder_variance`), `expected_backorders` (under lateral supply),
`expected_backorders_without_laterals` (the upper bound),
`expected_backorders_pooled` (the lower bound), and `efficient` recomputed
for the new expected backorders with Model 3's `southwest_boundary`.

### `analytic_lateral_curve(params, *, raised_precision=False)`

`lateral_curve` on Model 3's curve, `pooled_table` and
`interpolation_value`; this is `SPEC.core_table`. With `number_of_systems`
it also has `availability`, right after `expected_backorders`:
`logistics_optim.availability.single_lru_availability` of the expected
backorders under lateral supply, with one LRU per system. It
counts every backorder as a system down, also those beyond the systems
there are, so wherever the backorders can exceed the systems it understates
the share of systems up, and it is below zero where the expected backorders
exceed `number_of_systems` (at no stock in the example); `postcheck` warns
about the latter. Unlike Models 1, 3, 4 and 5, whose availability is the
expected share of systems up, `1 - E[min(B, N)] / N`, from the distribution
of the backorders B, this model has only the expected backorders under
lateral supply, an interpolation between two bounds, and no distribution of
them; the share of systems up would need the interpolation carried over to
the systems down, which the source does not do. Model 3's curve is computed
without `number_of_systems`, so it adds no availability of its own bound
and none of its cost (`work` leaves it out too). The split of the stock at
each row is Model 3's, chosen without lateral supply, as in the source's
cases.

### `split_expected_backorders(params, depot_stock, site_stocks)`

For one given split (`site_stocks` maps each site's name to its stock), a
`Series` of the two bounds, F and the expected backorders under lateral
supply: how the source evaluates each of its cases.

### `basket_for_availability_targets(table, availability_targets)`

Model 3's, re-exported: for each target, the cheapest row whose
`availability` meets it, with its `total_stock`.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Model 1's, re-exported.

### `max_total_stock(params)`

Model 3's.

## Range, precision and checks

With `start_at_pipeline_mean` on, the depot starts at the mean number of units
on their way to it or in repair there, the sites' demand rates added up times
the transit and repair times, and each site at the mean number on their way
to it from the depot, its own demand rate times that transit time, each
rounded down. These are Model 3's starts: a lateral shipment changes none of
them.

That stock is bought: `cumulative_cost` counts it in every row, and so do the
limits on the cost. At every total stock from there on, the row is the best
split with no less at any place. The pooled system's row there is that of the
same total stock. Solutions with less stock at any place are not listed, and
one of them may meet a target for less: where the first row already meets one,
`logistics_optim.pipeline_start.restart_below_start` gives the input to
compute the table again from without the option. Nothing checks a target met
only further down.

Where the start costs `cost_cap` or more, the table starts as with the option
off. `precompute` then records a `warning` naming the limit, and otherwise an
`info` check with the number of spares bought for the start and their cost.
`table_rows` and `work` count from the start.

With a `quantity_per_system` above 1 the installed units are one pooled
item: each site's demand rate, as given, is that of all its units, and a
backorder is a unit missing from any system there. `availability` is still
`1 - expected_backorders / number_of_systems`, which takes every missing
unit to hold down a system of its own. It is therefore not the share of
systems with all their units installed: two units missing from the same
system hold down one system, not two. This is a mild limitation: the table
is computed, and `precompute` records a `warning` for each item with a
quantity above 1 when the input gives `number_of_systems` (without it
there is no availability column). With a `quantity_per_system` of 1, the
default, nothing changes.

The interpolation is an empirical fit to the source's simulations of
depot-reparable items. Outside the cases it was fitted on its accuracy is
unknown, so an input outside their range is a mild limitation: it is
computed, and `precompute` warns. The ranges are `FITTED_RANGES`:

- number of sites, 2 to 20;
- S, 8 to 30 days;
- R, 30 to 120 days;
- D, 0.055 to 0.88 a day;
- T, 1 to 8 days;
- the largest site demand rate over the smallest, at most 4.

T longer than S is warned about separately: the source gives its function
only for T at most S. At T = 0 nothing is warned about: F is 0 by the
function's form, whatever the fit gives, and the result is the pooled
bound. Items with repair at the sites are not covered: the source treats
them separately.

Time and memory are Model 3's, plus one Model 1 table. The curve is Model 3's
`analytic_efficient_curve`, which in doubles stops at the depot stock from
which none can give a row of it, so nothing is lost: on the example after 30
of 86.

### `pipeline_means(params)`

Model 3's, plus the pooled system's (`pooled_pipeline_mean`, lambda_0
(R + S)), the largest of them. Both bounds are computed in doubles, each
row summed from its definition, at any mean, or in 50-digit decimal
arithmetic with `raised_precision=True`, as in Model 3.

### `raised_precision_needed(params, *, raised_precision=False)`

Whether both bounds are computed in decimal arithmetic: only when
`raised_precision` asks for it.

### `check_computable(params, *, raised_precision=False)`

Raises `ValueError` before anything is computed where a pipeline's mean is
not a finite double, or at raised precision above `1e49` (Model 3's
range), and at S = 0 with T above
0, where the source's function has no value: a serious limitation of the
source's model, not an input error. S = 0 with T = 0 is computed.

### `precompute(raw, params, *, raised_precision=False)`

Records the sites' input paths; the `quantity_per_system` warning of the range above (`logistics_optim.availability.pooled_units_checks`); the checks of the start at the pipelines' means; the arithmetic (Model 3's
`precision_checks`, with the pooled system); an `info` check on the bounds;
an `info` check with S, R, D, A, T and F (or, at T = 0, that F is 0); an
`info` check on the range of total stock the source's cases covered
(`FITTED_STOCK_OVER_PIPELINE`, 0.72 to 1.44 times the pooled pipeline:
every total stock, from the start on, is computed, and outside that range the two bounds
approach each other); and, unless T = 0, a `warning` for each input outside
the fitted range, or one `info` check saying every input is within it.

### `postcheck(params, table, *, raised_precision=False)`

Gives Model 3's findings on the upper bound (`postcheck_findings`, read
from `expected_backorders_without_laterals`), `expected_backorders` and
`expected_backorders_pooled` below zero or going up with total stock,
suggesting raised precision when the table was computed in doubles
(`logistics_optim.precision.rounding_checks`). It also warns where `expected_backorders_pooled` is above
`expected_backorders_without_laterals` by more than rounding
(`BOUND_TOLERANCE` and `ROUNDING_ULPS`): VARI-METRIC is an approximation,
and with a short order and shipping time it can come out below the pooled
system. The interpolation is applied as given there, between the two
values; the warning suggests reading `expected_backorders_without_laterals`
(Model 3's result, with no fitted function) instead. At T = 0 it says that
the pooled value is the model's answer. With no finding it
gives one `info` check (`in_range_check`); in every case it adds
`below_zero_checks` of the availability.

### `table_rows(params, *, raised_precision=False)`

Model 3's.

### `work(params, *, raised_precision=False)`

Model 3's `work` for the upper bound, without `number_of_systems` as it is
computed, plus Model 1's `table_work` for the pooled table, plus `ROW_WORK`
(3) per row for the interpolation and the boundary.

## Plots, example, registry

`plots.py`:

### `plot_lateral_bounds(table)`

Expected backorders under lateral supply and both bounds against cost.

### `plot_efficient_curve(table)`

Model 3's, re-exported.

### `plot_stock_levels_by_location(table)`

Model 3's, re-exported.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (three sites, 24
  systems, every input inside the fitted range, the 80% target needing
  stock at the depot and at every site), the one in
  `examples/depot_multi_site_single_lru_lateral.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_lateral_curve`), with the `items`, `sites`
  and `settings` sheets above.
