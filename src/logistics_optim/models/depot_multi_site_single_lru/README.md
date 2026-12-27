# Model 3: a central depot and several sites, one LRU

One type of repairable item ("LRU") held at a central depot, which has the
only workshop, and at several sites, which send their removed units to it.
The result is the efficient curve: for every number of spares bought, the
best split between the depot and the sites, and which of those splits are
efficient. This file documents the code in this directory — how to use the
schemas and what each function computes.

## Final input (`schema.py`)

`DepotMultiSiteSingleLRUInput`, every time in the time unit of the demand
rates. Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text, default `item` | Label for the LRU. |
| `unit_price` | float, above 0 | Price of one spare, the same at the depot and every site. |
| `repair_turnaround_time` | float, above 0 | Mean time from a removed unit's arrival at the depot's workshop to the depot's shelf, the waits in the workshop included. The model adds the transit both ways and a site's wait while the depot has none. |
| `transit_time_site_to_depot` | float, at least 0 | Mean time from the removal of a unit at a site to its arrival at the depot's workshop; may be 0. |
| `transit_time_depot_to_site` | float, at least 0 | Mean time from the dispatch of a spare at the depot to its arrival at the site; the model adds the wait while the depot has none; may be 0. |
| `sites` | list of at least one `Site` | `site_name` and the `demand_rate` (above 0) of the LRU at that site. Names are unique, and none may be `depot`, which names the depot's column in the result. |
| `cost_cap` | float, above 0 | The table covers every total number of spares up to the largest one costing at most this. |
| `approximation` | `vari-metric` (default) or `metric` | The distribution taken for the number of units in a site's pipeline (see `site_tables`). |
| `number_of_systems` | int above 0, optional | Fleet size across all sites, used only for the `availability` column and its target lookups. |
| `start_at_pipeline_mean` | bool, default `False` | Whether the table starts at the mean of each of its pipelines, rounded down, instead of at no stock (see the range below). |

## Raw input (`raw_schema.py`)

`DepotMultiSiteSingleLRURawInput` and `resolve()`. As tables it is three
sheets:

- `items` — exactly one `ItemRawInput` row: `item_name`, `unit_price`,
  `repair_turnaround_time`, `repair_turnaround_time_unit`,
  `quantity_per_system` and `start_at_pipeline_mean`, the same columns as
  Models 1 and 2 have on their `items` sheet; but here `repair_turnaround_time`
  leaves out the transit, which `settings` gives.
- `sites` — one `SiteRawInput` row per site: `site_name`, and the site's
  demand rate in any of Model 1's four ways, with Model 1's column names,
  units and meaning (`INPUT_PATHS` is Model 1's). `number_of_systems` here
  is the fleet at that site. `as_model_1()` turns the row into Model 1's
  raw input (its `demand_rate_columns`, with placeholder repair time and
  cost); the demand rate is
  Model 1's `demand_rate_from_path`, and `path_checks()` is Model 1's.
  Site names must differ (`repeated_site_name`) and none may be `depot`
  (`reserved_site_name`).
- `settings` — one row: both transit times, each with its own `_unit`
  column; `cost_cap`; `approximation`, read in any letter case;
  `number_of_systems`.

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the LRU; `item` when blank. | — |
| `items` | `unit_price` | Price of one spare, the same at the depot and every site (required). | price |
| `items` | `repair_turnaround_time` | Mean time from a removed unit's arrival at the depot's workshop to the depot's shelf, the waits in the workshop included. The model adds the transit both ways and a site's wait while the depot has none (required). | `repair_turnaround_time_unit` |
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
| `settings` | `cost_cap` | `C^max`; when blank, see `resolve()`. | cost |
| `settings` | `approximation` | `vari-metric` (default) or `metric`. | — |
| `settings` | `number_of_systems` | Fleet size across all sites; when blank, see `resolve()`. | systems |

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

### `resolve(raw)`

`resolve()` converts every time to days and every rate to per day. When
`cost_cap` is omitted it is the cost of Model 1's `default_max_stock_level`
for the whole fleet's pipeline with no stock at the depot. When
`number_of_systems` is omitted and every site gives its fleet, it is their
sum.

## Computation (`compute.py`)

`max_total_stock`, `depot_demand_rate` and `depot_time` are in `pipelines.py`,
the other functions of this section in `compute.py`, from which all of them
can be imported.

### Least stocks

`fixed_depot_solutions`, `restricted_curves`, `analytic_efficient_curve`,
`work` and `availability_work` take `least_stocks`, a stock by place, `depot`
or a site's name (0 where it is left out), which Model 10 sets to the existing
quantity. This model's own input has no such column. The curve then starts at
those stocks at a cost of 0, no row holds less anywhere, and
`cumulative_cost`, `cost_cap` and `max_total_stock` count what is above them;
`total_stock` and the `stock_level_*` columns are the whole stock.

### `max_total_stock(params)`

The largest number of spares, depot and sites together, costing at most
`cost_cap`; a cap within `COST_CAP_TOLERANCE` (a billionth of a spare) of a
whole number of spares' cost buys that number.

### `depot_demand_rate(params)`

The sites' demand rates added up.

### `depot_time(params)`

Transit to the depot plus repair there.

### `depot_table(params, *, raised_precision=False)`

Model 1's `backorder_table` for the depot's pipeline, for every depot stock
up to `max_total_stock`. Its `expected_backorders` and `backorder_variance`
are the depot's backorders' mean and variance.

### `pipeline_moments(params, depot_ebo, depot_vbo)`

For one depot stock, each site's pipeline mean, variance, pipeline
time and `excess`, the variance less the mean over the mean (the
variance-to-mean ratio less 1, which the ratio itself would round away where
it is small), in the arithmetic of the depot values given (`float` or `Decimal`).

### `negative_binomial_table(name, mean, excess, unit_price, max_stock_level)`

A site's backorder table (`item`, `p`, `backorder_prob`, `expected_backorders`,
`unit_price`, `cumulative_cost`, index `stock_level`) when its pipeline is
negative binomial with this mean and `excess`, its variance-to-mean ratio
less 1, above 0. In
doubles every row is summed from its definition
(`logistics_optim.tails.negative_binomial_backorder_moments`); for a
`Decimal` mean and excess, in the active decimal context, the rows follow by
recursion from the probabilities, carried as logarithms
(`logistics_optim.negative_binomial.decimal_log_negative_binomial`).

### `empty_pipeline_table(name, mean, unit_price, max_stock_level)`

The same table for a pipeline that holds nothing: no backorders at any
stock.

### `site_pipelines(params, depot_stock, depot_ebo, depot_vbo)`

Which distribution each site's pipeline is taken as at that depot stock:
`("empty", mean)`, `("poisson", pipeline_time)` or `("negative binomial",
mean, excess)`. `site_tables` builds its tables from it.

### `pipeline_distribution(demand_rate, pipeline, number=float)`

A pipeline of `site_pipelines` as its mean and excess, in
`number`s (`float` or `Decimal`), the form
`logistics_optim.availability.fleet_systems` takes: an excess of 0 for a
Poisson pipeline, a mean of 0 for an empty one.

### `site_tables(params, depot_stock, depot_ebo, depot_vbo, *, raised_precision=False, levels=None)`

Every site's backorder table for each site stock the remaining budget
allows (0..`levels` if given), with the distribution `site_pipelines`
takes for each site's pipeline. Sites with the same demand rate share one
table, computed once, each with its own name:

- Poisson under `metric`, and under `vari-metric` when the depot holds no
  stock: Model 1's `backorder_table` with the site's demand rate and its
  pipeline time.
- Negative binomial (`negative_binomial_table`) under `vari-metric` when
  the depot holds stock.
- Poisson again, the negative binomial's limit, where the depot's backorder
  variance does not come out above its mean although it holds stock. The
  source's analysis has it above, but as doubles the two are equal where the
  depot's stock is so deep that both are at or below the smallest doubles (a
  stock of 176 at a mean of 1, 372 at 20), or where its pipeline is a tiny
  fraction of a unit. The excess is then 0 to a double, and the backorders
  it could change are far below any that matter.
- Empty (`empty_pipeline_table`) where the pipeline mean is not positive:
  no transit time from the depot, and the depot's expected backorders at
  or below zero in the arithmetic used (`postcheck` reports it).

### `fixed_depot_solutions(params, depot_stock, *, raised_precision=False, least_stocks=None)`

The allocation over the sites with the depot's stock held fixed: Model 2's
`efficient_solutions` on `site_tables`. One row per total stock (index
`total_stock`), with columns:

- `stock_level_depot` and one `stock_level_<site_name>` per site;
- `site_purchased` and `marginal_value`, Model 2's `item_purchased` and
  quotient;
- `cumulative_cost` and `expected_backorders`, the sites' added up;
- `depot_expected_backorders` and `depot_backorder_variance`.

### `restricted_curves(params, *, raised_precision=False, least_stocks=None)`

Those tables for every depot stock from 0, or its least, up, one at a time (a generator:
they are not all held at once). In doubles the sites' backorder
probabilities and expected backorders are computed for many depot stocks
together (`logistics_optim.tails.grouped_backorders`), with the values
`site_tables` has.

### `efficient_curve(restricted)`

The core algorithm. It takes the restricted curves, not the schema, so it
runs on tables computed any other way; each needs a row, and all of them the
same columns (`site_purchased` and `marginal_value` may be missing), or it
raises a `ValueError`. At each total stock it keeps the
row with the fewest expected backorders (of equal ones, the first given,
which is the least depot stock) and drops `site_purchased` and
`marginal_value`, since consecutive rows may come from different depot
stocks. Its `efficient` column says whether the row's point (cost,
expected backorders) lies on the southwestern boundary of the convex hull
of all of them: a vertex, or on an edge (see `southwest_boundary`), from
total stock 0 to the first row with the fewest expected backorders.

### `southwest_boundary(x, y)`

That flag for any points given in order of x (and of y among equal x): it
finds the boundary's vertices with no tolerance, then marks every point
lying on the edge over it within `COLLINEAR_TOLERANCE` of that edge's drop
(plus `ROUNDING_ULPS` units of rounding), so equal points are all
efficient or all not; nothing past the first point with the fewest
expected backorders is. Models 4 and 5 use it too.

### `analytic_efficient_curve(params, *, raised_precision=False, least_stocks=None)`

`efficient_curve(restricted_curves(params))`, without computing the curves that
can give no row of it (see the range); this is `SPEC.core_table`.
It has a row for every total stock, not only the efficient ones: a row
that is not efficient is still the cheapest split found for its expected
backorders. With `number_of_systems` it also has `availability`, right
after `expected_backorders`: the whole fleet's expected share of systems
up, `1 - systems_down / number_of_systems`
(`logistics_optim.availability.share_up_availability`). A system carries
one LRU and waits for a spare at a site, so every site backorder is an
empty slot on a system, and at most the whole fleet is down. It is in [0,
1], and above `1 - expected_backorders / number_of_systems` where the
sites' backorders can exceed the fleet.

### `systems_down(params, table, *, raised_precision=False)`

The expected systems down at each row of an efficient-curve table: E[min(B,
N)] for the sites' backorders added up, B, and the fleet N. For each depot
stock in the table it takes the sites' distributions again
(`site_pipelines`) and sums their levels up to N past the largest site
stock there (`logistics_optim.availability.fleet_systems`). With one site
that is EBO(s) - EBO(s + N), as in Models 1 and 4, and in doubles neither
time nor memory grows with N. With several it convolves the sites'
backorder distributions at the row's site stock, whichever distribution
the approximation took (Poisson, negative binomial or empty): the sites in
pairs, the pairs in pairs, and so on, each row taking from the row before
it at the same depot stock the joins the two have alike, so that a row that
differs from it at one site takes about log2 of the number of sites. At raised
precision `decimal_fleet_systems_down` convolves them from `site_tables`,
continued past their last rows by their pipelines' recursions, one site
after another for every row. The approximation gives only each site's own
distribution; taking the sites as independent is this package's
assumption, made because the share of systems up needs their joint
distribution and the source does not define it. The sites' backorders
rise together through the depot's. Where two sites' joint distribution is
positively quadrant dependent, joining the same marginals independently
understates the share of systems up; three sites or more need a stronger
notion of dependence. In an exact two-site check that held on every row.
The column is no bound on the true share: the marginals are themselves
approximate, in their mean and their shape, and can put it on either side
(see the package README's Availability section). A `Series` in the run's
arithmetic: `Decimal`s at raised precision. The sites' own fleet sizes are
not kept after `resolve()`, so a site's backorder may count against a
system of another site; per site the share of systems up would be no
lower than this column.

### `basket_for_target(table, *, target_ebo=None, budget=None)`

Re-exported unchanged from Model 1.

### `basket_for_availability_targets(table, availability_targets)`

Model 1's function of the same name on the full table's `availability`,
with its `stock_level` column renamed to `total_stock`: for each target,
the cheapest total stock whose best split meets it, which need not be an
efficient row.

## Range, precision and checks

`pipeline_means`, `raised_precision_needed` and `check_computable` are in
`pipelines.py`, `precompute` and `postcheck` in `checks.py`, `table_rows` and
`work` in `bounds.py`; `compute.py` imports them all.

With `start_at_pipeline_mean` on, the depot starts at the mean number of units
on their way to it or in repair there, the sites' demand rates added up times
the transit and repair times, and each site at the mean number on their way
to it from the depot, its own demand rate times that transit time, each
rounded down. A site's wait for a unit the depot is short of is not in its
mean.

That stock is bought: `cumulative_cost` counts it in every row, and so do the
limits on the cost. At every total stock from there on, the row is the best
split with no less at any place. Solutions with less stock at any place are
not listed, and one of them may meet a target for less: where the first row
already meets one, `logistics_optim.pipeline_start.restart_below_start` gives
the input to compute the table again from without the option. Nothing checks a
target met only further down.

Where the start costs `cost_cap` or more, the table starts as with the option
off. `precompute` then records a `warning` naming the limit, and otherwise an
`info` check with the number of spares bought for the start and their cost.
`table_rows` and `work` count from the start.

With a `quantity_per_system` above 1 the installed units are one pooled
item: each site's demand rate, as given, is that of all its units, and a
backorder is a unit missing from any system there. `availability` is still
`1 - systems_down / number_of_systems`, with `systems_down` taking every
missing unit to hold down a system of its own. It is therefore not the
share of systems with all their units installed: two units missing from
the same system hold down one system, not two. This is a mild limitation:
the table is computed, and `precompute` records a `warning` for each item
with a quantity above 1 when the input gives `number_of_systems` (without
it there is no availability column). With a `quantity_per_system` of 1,
the default, nothing changes.

### `pipeline_means(params)`

Gives the largest mean each pipeline has: the depot's, and each site's with
no stock at the depot.

- In doubles every row of every table is summed from its definition
  (`logistics_optim.tails`), which keeps its relative precision at any mean
  and any stock, but for the depot's variance less its mean, the difference
  of two nearly equal doubles where the depot's pipeline is far below a unit.
  With no transit time from the depot, where the sites then wait for next
  to nothing, their expected backorders are off by up to a few times 1e-15
  over the depot's mean, relatively (about `3e-11` at a mean of 1e-4, `2e-7`
  at 1e-8, at site stocks up to 5); with a transit time the units in
  transit hide it. On the example every row of `expected_backorders` is
  within about `1e-14` of its own size, down to the last, `6e-16`, and
  none is negative.
- With `raised_precision=True` the computation runs in 50-digit decimal
  arithmetic (`DECIMAL_DIGITS`): the depot and site tables follow by the
  source's recursions and keep their `Decimal` values, and the results are
  rounded to doubles. A
  site's pipeline time is passed to Model 1's `backorder_table` as a
  double, so it carries a relative error of about `1e-16` either way. Far
  beyond a pipeline's mean the recursions lose their digits, as Model 1's
  do, where doubles keep theirs.
- A mean that is not a finite double is refused, and at raised precision
  one above `1e49` (`logistics_optim.precision.DECIMALS_RESOLVE_UP_TO`),
  where 50 digits do not resolve the recursions' subtractions:
  `check_computable` raises `ValueError` naming the depot or the site,
  before anything is computed.
- In doubles `analytic_efficient_curve` takes the depot stocks in turn only
  as far as one can still give a row of its table; `restricted_curves` gives
  them all. No site waits less for the depot than where the depot has its
  fewest backorders, and a site's pipeline is Poisson or spreads wider around
  the same mean, so with any depot stock a number of site spares leaves at
  least the backorders that it leaves with that wait and Poisson pipelines
  (`_least_backorders`). At one total stock, a larger depot stock leaves
  fewer spares for the sites. So once that least is at or above the fewest
  backorders found, at every total stock from the next depot stock on, no
  later depot stock has fewer anywhere, and of equal rows the first is kept
  (`FewestBackorders`). For rounding the least is lowered first by a
  billionth, and by more for a large mean (`BACKORDER_ROUNDING`), so that no
  depot stock is left out that rounding alone could have put first. The
  example computes 35 of its 88 depot stocks. Every depot stock is computed
  with stocks far below the pipelines' means, where a spare lowers the
  backorders by about one wherever it is, and with no transit time from
  the depot, where the spares are best held there. `work` counts them all.
- Time and memory grow at most with the square of `max_total_stock` times
  the number of sites (one allocation over the sites per depot stock
  computed): about 0.015 s for the example's 88 rows and three sites in
  version 0.30.1, and 0.5 s at raised precision in version 0.28.4. The
  availability adds about 0.05 s to
  that with the example's 36 systems (0.25 s at raised precision), 0.07 s
  with 400 systems in doubles, and 5 s with 400 systems at raised
  precision, where every product of the convolutions is a
  `Decimal`'s.

### `raised_precision_needed(params, *, raised_precision=False)`

Whether the computation runs in decimal arithmetic: only when
`raised_precision` asks for it.

### `check_computable(params, *, raised_precision=False)`

Raises the `ValueError` above. `analytic_efficient_curve`,
`restricted_curves`, `fixed_depot_solutions` and `precompute` call it.

### `precompute(raw, params, *, raised_precision=False)`

Records the sites' input path checks (Model 1's, under the site's name)
when `raw` has them, and the `quantity_per_system` warning of the range above (`logistics_optim.availability.pooled_units_checks`); the
checks of the start at the pipelines' means; one `info` check
saying the computation runs in doubles, with the largest pipeline mean, or,
when asked, in decimal; and an `info` check naming the
approximation. The arithmetic's part is `precision_checks(means, *,
raised_precision, started=False)` (`logistics_optim.precision.pipeline_precision_checks`
worded for these tables), which takes any pipelines' largest means, so that
Model 6 adds its pooled system's.

### `postcheck(params, table, *, raised_precision=False)`

Gives a `warning` for each of:

- `expected_backorders`, `depot_expected_backorders` or
  `depot_backorder_variance` below zero;
- `expected_backorders` going up with the total stock;
- under `vari-metric`, rows where the depot holds stock but
  `depot_backorder_variance` is below `depot_expected_backorders` by more
  than rounding, which the source rules out (`variance_below_mean`);
- `availability` outside [0, 1], or below `1 - expected_backorders /
  number_of_systems` by more than rounding
  (`logistics_optim.availability.availability_findings`).

It suggests raised precision when the table was computed in doubles, and
gives one `info` check when it finds nothing. With no transit time from
the depot it also records the rows where the depot holds stock but
`depot_expected_backorders` is 0, where the sites' pipelines were taken as
empty (`empty_findings`): `info` in doubles, where that number is below the
smallest positive double, and a `warning` at raised precision, whose
recursions lose it sooner.

Model 6 reuses `postcheck_findings(params, table, *, backorders="expected_backorders")`,
which gives the findings above but the availability's, one sentence each,
reading the sites' expected backorders from the column `backorders`;
`logistics_optim.precision.rounding_checks` turns them into the checks.

### `table_rows(params, *, raised_precision=False)`

One more than `max_total_stock` (of what is bought above the start of
`start_at_pipeline_mean`), computed without the table.

### `work(params, *, raised_precision=False, least_stocks=None)`

An upper bound on the elementary steps `analytic_efficient_curve` takes at
that precision, in Model 1's unit, known without running it. Each depot
stock s_0 gives every site a table of s^max - s_0 + 1 rows, computed once
for each distinct demand rate, at Model 1's `SUMMED_ROW_WORK` (0.5) a row
and `LEVEL_BEYOND_WORK` (0.15) for each stock level it reads beyond them
(`logistics_optim.tails.levels_beyond`, with `site_pipeline_bounds`, the
least and largest mean and the largest variance-to-mean ratio a site's
pipeline can have at any depot stock the cap pays for; a table far below
its mean reads none),
or `DECIMAL_TABLE_ROW_WORK` (27) a row in decimals. Model 2's allocation
takes at most s^max - s_0 + 2 steps over them, each a
point of the curve (`POINT_WORK`, 3), so the work grows as the square of
s^max times the number of sites. Each depot stock also costs `CURVE_WORK`
(2,500) for its own curve and `SITE_WORK` (600) per site. With
`number_of_systems` N, `availability_work(params, *, in_decimal)` adds what
`systems_down` can at most do: the depot's table again, every site's
tables again for each depot stock and N levels further, and for
each of the s^max + 1 rows
`logistics_optim.availability.fleet_systems_down_work` (up to N x N
products for each site after the first, as for a row that has nothing alike
with the row before it: the term that dominates at raised precision with a
large fleet). From `least_stocks` every table also has the rows below them.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Every row as a point, the efficient rows joined as the efficient curve.

### `plot_stock_levels_by_location(table)`

Model 2's `plot_stock_levels_by_item` over the depot's and the sites'
stock columns.

The rest:

- `example.py` — `EXAMPLE`, one filled-in raw input (three sites, 36
  systems, the 80% target needing stock at the depot and at every site),
  the one in `examples/depot_multi_site_single_lru.xlsx`; it is
  `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_curve`), with the `items`, `sites`
  and `settings` sheets above.

Several LRU types at a depot and its sites are Model 10, which runs this
model's `analytic_efficient_curve` for each.
