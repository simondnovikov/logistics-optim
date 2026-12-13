# Model 6: a central depot and several bases, one LRU, lateral supply between bases

Model 3's system — one type of repairable item ("LRU") held at a central
depot, which has the only workshop, and at several bases — where a base
with a backorder can be supplied by another base that has a spare, after
Sherbrooke, *Multi-Echelon Inventory Systems with Lateral Supply: A
Technical Note* (LMI, 1988). The result is Model 3's efficient curve with
the expected backorders under lateral supply, which lie between two bounds
the table also holds.
This file documents the code in this directory — how to use the schemas
and what each function computes.

## Final input (`schema.py`)

`DepotMultiBaseSingleLRULateralInput`, every time in days and every rate
per day (the source's interpolation is a regression fitted in those units):

- `item_name`, `unit_cost`, `mean_repair_time`,
  `transport_time_base_to_depot`, `transport_time_depot_to_base`,
  `cost_cap`, `number_of_systems` — as in Model 3.
  `transport_time_depot_to_base` is also the source's order and ship
  time S.
- `lateral_supply_time` — days to send a spare from one base to another,
  the same between any two bases; may be 0.
- `bases` — at least two Model 3 `Base`s (`base_name`, `arrival_rate`),
  names unique and none `depot` or `pooled system` (`POOLED`, the pooled
  system's label in the checks).

There is no `approximation`: the source's bounds are VARI-METRIC's.
`as_model_3()` gives Model 3's input for the same depot and bases, under
`vari-metric`.

## Raw input (`raw_schema.py`)

`DepotMultiBaseSingleLRULateralRawInput` and `resolve()`. As tables it is
Model 3's three sheets, with the same row classes (`ItemRawInput`,
`BaseRawInput`) and column names:

- `items` — exactly one row: `item_name`, `unit_cost`, `mean_repair_time`,
  `mean_repair_time_unit`.
- `bases` — at least two rows: `base_name` and the arrival rate in any of
  Model 1's four ways (`INPUT_PATHS` is Model 1's).
- `settings` — one row: both of Model 3's transport times and
  `lateral_supply_time`, each with its own `_unit` column; `cost_cap`;
  `number_of_systems`. Model 3's `approximation` column is not read.

`as_model_3()` gives Model 3's raw input for the same data. `resolve()` is
Model 3's `resolve()` of it (every time in days, every rate per day, Model
3's defaults for `cost_cap` and `number_of_systems`), with the lateral
supply time converted to days.

## Computation (`compute.py`)

The source's three quantities, from the final input:

- `order_and_ship_time(params)` — S: `transport_time_depot_to_base`.
- `depot_repair_time(params)` — R: Model 3's depot time,
  `transport_time_base_to_depot + mean_repair_time`, the time from a
  removal at a base to the end of its repair at the depot.
- `average_base_demand(params)` — D: the bases' arrival rates added up,
  over the number of bases.

The interpolation:

- `interpolation_parameter(params)` — A, the source's regression on S, R
  and D (`REGRESSION_CONSTANT`, `REGRESSION_TERMS`). Computed in
  logarithms; `inf` where it is beyond a double; `ValueError` at S = 0.
- `interpolation_value(params)` — F, the source's interpolation value from
  A and the lateral supply time T: the share, between 0 and 1, of the gap
  between the bounds that is left with lateral supply. 0 at T = 0 whatever
  A is; it rises towards 1 as T grows.
- `check_interpolation_defined(params)` — `ValueError` at S = 0 with T
  above 0, where F has no value.

The bounds and the table:

- `pooled_table(params, *, raised_precision=False)` — the lower bound:
  Model 1's `backorder_table` for the whole system as one site holding all
  the stock (the bases' arrival rates added up, and the time from a removal
  to the end of repair plus the order and ship time), for every total stock
  up to `max_total_stock`.
- The upper bound is Model 3's `analytic_efficient_curve` of
  `as_model_3()`: at each total stock, Model 3's best split between the
  depot and the bases, and its expected backorders with no lateral supply.
- `lateral_curve(curve, pooled, interpolation)` — the core algorithm. It
  takes the tables, not the schema: Model 3's efficient curve (index
  `total_stock`), a table of the lower bound by `stock_level`, and F, and
  gives at each total stock the expected backorders under lateral supply,
  between the two bounds. Columns: Model 3's
  (`stock_level_depot`, one `stock_level_<base_name>` per base,
  `cumulative_cost`, `depot_expected_backorders`,
  `depot_backorder_variance`), `expected_backorders` (under lateral
  supply), `expected_backorders_without_laterals` (the upper bound),
  `expected_backorders_pooled` (the lower bound), and `efficient`
  recomputed for the new expected backorders with Model 3's
  `southwest_boundary`.
- `analytic_lateral_curve(params, *, raised_precision=False)` —
  `lateral_curve` on Model 3's curve, `pooled_table` and
  `interpolation_value`; this is `SPEC.core_table`. With
  `number_of_systems` it also has `availability`, right after
  `expected_backorders`: `logistics_optim.availability.single_lru_availability`
  of the expected backorders under lateral supply, as in Model 3 (one LRU
  per system). It counts every backorder as a system down, also those
  beyond the systems there are, so wherever the backorders can exceed the
  systems it understates the share of systems up, and it is below zero
  where the expected backorders exceed `number_of_systems` (at no stock in
  the example); `postcheck` warns about the latter. Unlike Models 1, 3, 4
  and 5, whose availability is the expected share of systems up, `1 -
  E[min(B, N)] / N`, from the distribution of the backorders B, this
  model has only the expected backorders under lateral supply, an
  interpolation between two bounds, and no distribution of them; the
  share of systems up would need the interpolation carried over to the
  systems down, which the source does not do. Model 3's curve is computed
  without `number_of_systems`, so it adds no availability of its own bound
  and none of its cost (`work` leaves it out too). The split of the stock at each row is
  Model 3's, chosen without lateral supply, as in the source's cases.
- `split_expected_backorders(params, depot_stock, base_stocks)` — for one
  given split (`base_stocks` maps each base's name to its stock), a
  `Series` of the two bounds, F and the expected backorders under lateral
  supply: how the source evaluates each of its cases.
- `basket_for_availability_targets(table, availability_targets)` — Model
  3's, re-exported: for each target, the cheapest row whose `availability`
  meets it, with its `total_stock`. `basket_for_target` is Model 1's,
  re-exported.
- `max_total_stock(params)` and `table_rows(params)` — Model 3's.
- `work(params, *, raised_precision=False)` — Model 3's `work` for the
  upper bound, without `number_of_systems` as it is computed, plus Model 1's `table_work` for the pooled table, plus
  `ROW_WORK` (3) per row for the interpolation and the boundary.

## Range, precision and checks

The interpolation is an empirical fit to the source's simulations of
depot-reparable items. Outside the cases it was fitted on its accuracy is
unknown, so an input outside their range is a mild limitation: it is
computed, and `precompute` warns. The ranges are `FITTED_RANGES`:

- number of bases, 2 to 20;
- S, 8 to 30 days;
- R, 30 to 120 days;
- D, 0.055 to 0.88 a day;
- T, 1 to 8 days;
- the largest base arrival rate over the smallest, at most 4.

T longer than S is warned about separately: the source gives its function
only for T at most S. At T = 0 nothing is warned about: F is 0 by the
function's form, whatever the fit gives, and the result is the pooled
bound. Items with repair at the bases are not covered: the source treats
them separately.

`pipeline_means(params)` is Model 3's, plus the pooled system's
(`pooled_pipeline_mean`, lambda_0 (R + S)), the largest of them. Both
bounds are computed in doubles up to a largest mean of 500 and in 50-digit
decimal arithmetic above it or with `raised_precision=True`
(`raised_precision_needed`), as in Model 3. `check_computable(params)`
raises `ValueError` before anything is computed where a pipeline is beyond
that arithmetic too (a mean of about `2.3e18`), and at S = 0 with T above
0, where the source's function has no value: a serious limitation of the
source's model, not an input error. S = 0 with T = 0 is computed.

`precompute(raw, params, *, raised_precision=False)` records the bases'
input paths; the arithmetic (Model 3's `precision_checks`, with the pooled
system); an `info` check on the bounds; an `info` check with S, R, D, A, T
and F (or, at T = 0, that F is 0); an `info` check on the range of total stock the source's cases
covered (`FITTED_STOCK_OVER_PIPELINE`, 0.72 to 1.44 times the pooled
pipeline: every total stock is computed, and outside that range the two
bounds approach each other); and, unless T = 0, a `warning` for each input
outside the fitted range, or one `info` check saying every input is within
it.

`postcheck(params, table, *, raised_precision=False)` gives Model 3's
findings on the upper bound (`postcheck_findings`, read from
`expected_backorders_without_laterals`), `expected_backorders` and
`expected_backorders_pooled` below zero or going up with total stock,
suggesting raised precision when the table was computed in doubles. It
also warns where `expected_backorders_pooled` is above
`expected_backorders_without_laterals` by more than rounding
(`BOUND_TOLERANCE` and `ROUNDING_ULPS`): VARI-METRIC is an approximation,
and with a short order and ship time it can come out below the pooled
system. The interpolation is applied as given there, between the two
values; the warning suggests reading `expected_backorders_without_laterals`
(Model 3's result, with no fitted function) instead. With no finding it
gives Model 3's `info` check (`in_range_check`); in every case it adds
`below_zero_checks` of the availability.

Time and memory are Model 3's, plus one Model 1 table.

## Plots, example, registry

- `plots.py` — `plot_lateral_bounds` (expected backorders under lateral
  supply and both bounds against cost), and Model 3's
  `plot_efficient_curve` and `plot_stock_levels_by_location`, re-exported.
- `example.py` — `EXAMPLE`, one filled-in raw input (three bases, 24
  systems, every input inside the fitted range, the 80% target needing
  stock at the depot and at every base), the one in
  `examples/depot_multi_base_single_lru_lateral.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_lateral_curve`), with the `items`, `bases`
  and `settings` sheets above.
