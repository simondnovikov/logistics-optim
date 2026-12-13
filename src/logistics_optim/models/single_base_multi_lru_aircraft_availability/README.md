# Model 8: aircraft availability over several LRU (the Aircraft Availability Model)

One aircraft type, made up of subtypes, and several repairable items
(LRUs) installed on them: a number per aircraft (QPA), on a share of each
subtype's aircraft. The core table is a shopping list that buys spares in
order of the gain in aircraft availability per dollar, with the aircraft
availability after each purchase. Source: T. J. O'Malley, *The Aircraft
Availability Model: Conceptual Framework and Mathematics* (LMI, 1983);
equation numbers below are the report's. This file documents the code in
this directory: how to use the schemas and what each function computes.

The items' expected backorders come from Model 1's single-site table
(`backorder_table`), one per item; the report's own depot-and-base
backorder computation is not included. Several aircraft types sharing
items are not included either: the input is one type.

## Final input (`schema.py`)

All times in days.

- `Item`: `item_name`, `arrival_rate` (removals per day over the whole
  fleet), `mean_repair_time`, `unit_cost`, `max_stock_level` (how far its
  table goes), `stock_on_hand` (the spares already owned, where the
  shopping list starts; at most `max_stock_level`) and
  `demand_per_flying_hour` (default `False`): whether its removals come
  with flying hours. Only such an item's backorders are spread over the
  subtypes by the hours they fly (`use_factors`); any other item's by its
  installed units alone.
- `Subtype`: `subtype_name`, `number_of_systems` (its aircraft) and
  `utilization_per_system` (flying hours per aircraft per day), given for
  every subtype or for none, and needed when an item has
  `demand_per_flying_hour`.
- `Application`: `item_name` on `subtype_name`, `qpa` (units per aircraft
  that carries it) and `application_share` (the share of the subtype's
  aircraft that carry it, in (0, 1]).
- `AircraftAvailabilityInput`: `items`, `subtypes`, `applications` (every
  item on at least one subtype, a pair at most once) and `cost_cap`.
  `number_of_systems` is a property: the aircraft of every subtype, so the
  core table always has an `availability` column.

## Raw input (`raw_schema.py`)

`AircraftAvailabilityRawInput` + `resolve()`:

- `items` (`ItemRawInput`): the arrival rate in one of four ways
  (`INPUT_PATHS`, the first complete one used):
    - `arrival_rate` directly.
    - `mtbr_hours`, flying hours between removals of one installed unit,
      with `subtypes.utilization_per_system`: the rate is the hours its
      installed units fly (the sum over its subtypes of `qpa *
      application_share * number_of_systems * utilization_per_system`) over
      `mtbr_hours`.
    - `mtbr_calendar_time` of one installed unit, over the number of
      installed units.
    - `removals_per_1000_hours` of one installed unit, with
      `subtypes.utilization_per_system`, on the same hours.

    `resolve()` sets `demand_per_flying_hour` when any complete path for
    the item is per flying hour (`mtbr_hours` or `removals_per_1000_hours`,
    `per_flying_hour()`), whichever path gives the rate: the data then says
    its demand follows flying hours. An item given only `arrival_rate` or
    `mtbr_calendar_time` is taken as not driven by flying hours, and its
    use factors are 1.

    The rates are per installed unit, so with `qpa` 1 per system: with one
    subtype, `qpa` 1 and share 1 these are Model 1's columns of the same
    names. A path field written `subtypes.utilization_per_system` is a
    column of another sheet (`logistics_optim.input_paths`): the path is
    complete when every row of `subtypes` gives it. `max_stock_level`
    defaults to Model 1's horizon (at least `stock_on_hand`),
    `stock_on_hand` to 0.

- `subtypes` (`SubtypeRawInput`): `utilization_per_system` with its own
  time unit.
- `applications` (`ApplicationRawInput`): `qpa` defaults to 1 and
  `application_share` to 1. An item with no row is installed once on
  every aircraft of every subtype; `resolve()` writes those rows out.
- `cost_cap` defaults to the cost of buying every item from its stock on
  hand to its `max_stock_level`.
- `path_checks()` records, per item, the path used, an `info` check when
  that path is not per flying hour but another complete one is (the item
  then has use factors), and a warning for another complete path more
  than 1% away; `number_of_systems` is a
  property, as on the final input.
- Validation names the sheet: repeated item, subtype or application
  names, an application naming an item or subtype that is not there,
  `utilization_per_system` on some subtypes only, and an item whose only
  complete-looking path needs `utilization_per_system` that `subtypes`
  does not give (`missing_input_path`, located on `subtypes`).

## Computation (`compute.py`)

Availabilities are carried as natural logarithms, in every column and
helper whose name has `log` in it, from equation (2.4) to the list's
running total; only the `availability` column is exponentiated, row by
row. Powers become products, products sums, and the sort values are
differences of logarithms, so a large `qpa` or an availability near 1
keeps its digits.

- `log_component_availability` is `logistics_optim.availability`'s,
  equation (2.4) ((2.1) with use factor 1) in logarithms: `qpa * ln(1 -
  x)`, x the share of slots empty, and with an `application_share` b
  below 1 `ln(1 + b * (exp(qpa * ln(1 - x)) - 1))`, `ln(1 + .)` and
  `exp(.) - 1` taken without forming the sum (`log1p`, `expm1`; at raised
  precision `decimal_log1p` and `decimal_expm1`, whose series are used
  below 0.01). `component_availability` is its exponential, for a caller
  that wants the probability. `log_aircraft_availability` there, which
  Model 2 uses, sums the same logarithms with every item on every
  system, and `aircraft_availability` exponentiates that sum.
- `installed_units(params)` — each item's installed units over the fleet,
  in `Decimal` if `in_decimal`; `ValueError` in doubles where the fleet, a
  subtype's aircraft, a `qpa` or an item's sum is beyond the largest
  double (`beyond_largest_double`).
- `use_factors(params)` — the use factor of equation (2.3) per (item,
  subtype) the item is on. For an item with `demand_per_flying_hour`: the
  subtype's `utilization_per_system` over the average utilization of the
  item's installed units, so that they average 1. Otherwise 1. Computed
  in `Decimal`, so that the sums of hours cannot overflow, and rounded to
  doubles unless `in_decimal`; `ValueError` in doubles for a factor that
  `beyond_doubles` finds (not a normal, finite, positive double).
- `runs_in_decimal(params, *, raised_precision=False)` — whether the run
  is computed at raised precision: when asked, when a use factor is
  `beyond_doubles`, or when the fleet, a subtype's aircraft, a `qpa` or
  an item's installed units are `beyond_largest_double`. `analytic_shopping_list`, `precompute`, `postcheck`
  and `work` all follow it, and each computes the use factors once.
- `log_item_availability(params, expected_backorders)` — equation (2.2)
  per item, in logarithms: the subtypes' component availabilities,
  weighted by their aircraft, 1 on the subtypes the item is not
  installed on. An item on every aircraft of one subtype keeps its
  component's logarithm. Otherwise the mean is `1 + s`, s the weighted
  sum of `exp(l) - 1` over its subtypes' logarithms l, taken as `ln(1 +
  s)` while s > -1/2 and below as the logarithm of the weighted sum of
  `exp(l)`, a log-sum-exp, so that it keeps its digits near 1 and near 0
  and its value where that sum is below the smallest double.
- `log_availability_rate(log_component_availabilities)` — equation
  (2.5) in logarithms: their sum.
- `item_tables(params, *, raised_precision=False)` — Model 1's
  `backorder_table` per item (its range and precision included; with
  `raised_precision`, `Decimal` values).
- `starting_backorders(params)` and `check_slots(params, backorders)` —
  the items' expected backorders at their stock on hand, and the refusal
  (`ValueError`) where the component availability would not be a probability
  at the stock on hand of some item on some subtype (see below).
- `component_tables(params, item_tables)` — per item, from its stock on
  hand to its `max_stock_level`: `expected_backorders` and
  `log_component_availability` (the item's, from `log_item_availability`)
  per stock level, and `unit_cost`. Calls `check_slots` first. In the
  arithmetic of `item_tables`: for an input that `runs_in_decimal`
  without being asked, pass `item_tables(params, raised_precision=True)`
  (doubles raise `ValueError` there); `analytic_shopping_list` switches
  by itself.
- `convexified_segments(log_availability, start)` — one item's units as
  the list buys them, as `(from, to, gain)` with the gain in log
  availability. Where a unit gains more than the unit before it, the
  units are grouped, as the report's Appendix C does, each unit getting
  the group's average gain: a group runs between two vertices of the
  upper concave hull of the log availability over the stock levels. A
  run of zero availability from the start is one group with an infinite
  gain.
- `shopping_list(component_tables, cost_cap)` — the core algorithm
  (Chapter 3). Takes per-item tables (not the schema), so the same
  function runs on simulated ones. Returns one row per purchase (index
  `step`) in decreasing sort value (equation (3.2)): `item_purchased`,
  `units_purchased` (more than 1 for a group), `sort_value`,
  `cumulative_cost` (of the units bought, not of the stock on hand),
  `expected_backorders` (all items'), `log_availability` (equation (3.3)
  in logarithms: the running sum of the items' logarithms, so it is
  `log_availability_rate` at the row's stock levels, and `-inf` while an
  item's availability is 0), `availability` (its exponential), and one
  `stock_level_<item_name>` column per item. Step 0 is the stock on hand. As in Model 2, the step that takes
  the cost to or past `cost_cap` is the last; the list also ends when
  every item reaches its `max_stock_level`. Ties go to the item listed
  first. Computed in the arithmetic of the tables' values; returns
  doubles.
- `analytic_shopping_list(params, *, raised_precision=False)` — the
  model's core table: `shopping_list(component_tables(params,
  item_tables(params)), params.cost_cap)`.
- `basket_for_availability_targets(table, targets)` — Model 1's lookup on
  the `availability` column: the first step reaching each target, one row
  per target, with `achieved_availability` and `step`. The list buys by
  availability per dollar, so this is the cheapest of its steps.
  `ValueError` for a target no step reaches.
- `table_rows(params)` — at most one step per unit between stock on hand
  and `max_stock_level`, and at most Model 2's `allocation_steps` under
  `cost_cap` (a step buys at least one unit), plus step 0.
- `work(params, *, raised_precision=False)` — an upper bound in Model 1's
  unit on the core table, `precompute` and `postcheck` together (the last
  two compute item tables again), at the precision the run uses
  (`runs_in_decimal`): `RUN_WORK` (1,000), per application
  `APPLICATION_RUN_WORK` (30, its use factor, slots and postcheck in all
  three), per subtype `SUBTYPE_WORK` (3, the passes over the subtypes), per
  item `ITEM_CHECK_WORK` (1,000, its Model 1 postcheck) and Model 1's
  `table_work` four times (up to `max_stock_level` twice, up to
  `stock_on_hand` twice: precompute's, and postcheck's for an item it
  never bought), per stock level from the stock on hand
  `LEVEL_WORK` (3) plus `APPLICATION_WORK`
  (0.5) per subtype the item is on (`DECIMAL_TIMES`, 30, times that at
  raised precision, and there `DECIMAL_LOG_WORK`, 100, more per subtype:
  the Decimal logarithms and exponentials of equations (2.4) and (2.2)),
  and per step of the list (`allocation_steps`) `STEP_WORK` (15) plus
  `STOCK_WORK` (1) per item.

## Range, precision and checks

- **Refused (serious).** Where an item's expected backorders at its stock
  on hand, times its use factor on a subtype, exceed its installed units,
  the component availability (equation (2.4)) is not a probability there, and the model is
  not computed: `precompute` and `analytic_shopping_list` raise
  `ValueError` naming the item and subtype. It needs a repair pipeline
  larger than the installed units (or, with use factors, than those on a
  subtype flying more than the average). A `stock_on_hand` that brings
  it down lets the model run. Model 1's own range applies to each item's
  table.
- **Use factors out of the range of doubles (mild).** The use factors
  are computed in `Decimal`. Where one would round to 0, a subnormal or
  infinity as a double (subtypes' utilizations or application shares
  hundreds of orders of magnitude apart), the whole run is computed at
  raised precision, as Model 1 does above its threshold, and `precompute`
  records it as a `warning` naming the item and subtype. Only what is
  refused at raised precision too (an item with more expected
  backorders than its slots, above) is refused. Carrying the
  availability in logarithms does not cover these factors: equation
  (2.4)'s share of slots empty, `U * EBO / T`, is formed from them as a
  plain double.
- **A fleet, qpa or installed units beyond the largest double (mild).** A
  fleet, a subtype's aircraft or a `qpa` of 2^1024 or more, or an item's
  installed units summing past about 1.8e308, would overflow in doubles:
  the whole run is computed at raised precision, and `precompute` records
  it as a `warning` naming the subtype or the item (and the subtype, for
  a `qpa`). The logarithms do not cover these
  either: `qpa` multiplies `ln(1 - x)`, and the installed units divide the
  backorders, as plain doubles.
- **Rounding (mild).** Carried in logarithms, an availability near 1
  keeps its digits, so far beyond an item's mean the list's sort values
  follow the rounding residue of Model 1's expected backorders (about
  `1e-16` of the pipeline in doubles): tiny sort values, some slightly
  negative, units grouped where the residue happens to rise, and the
  availability falling in its last digits, until `cost_cap`; an item's
  expected backorders there can come out slightly negative. `postcheck`
  warns of each and suggests raised precision, which removes nearly all of
  it up to Model 1's default horizon (its own residue is about `1e-50` of
  the pipeline). Installed units near the largest double make the share
  of slots empty underflow in doubles, so a unit's gain can round to
  exactly 0; `postcheck` warns of that too.

`precompute(raw, params, *, raised_precision=False)` records the items'
input paths (when `raw` has them), Model 1's precision decision per item,
which items' use factors follow flying hours (and their range), and the
arithmetic of the list. It warns about an item whose availability is 0 at
its stock on hand (the aircraft availability then starts at 0, and that
item's first units that give it an availability above 0 are bought first
whatever they cost, unless `cost_cap` ends the list first) and about an item
with no stock to buy (`max_stock_level` equal to `stock_on_hand`). It
raises Model 1's `ValueError` for an item beyond its range and
`check_slots`'s.

`postcheck(params, table, *, raised_precision=False)` gives a `warning`
for an `availability` outside [0, 1] or falling, a negative `sort_value`
or `expected_backorders`, a `sort_value` of exactly 0 at a step that
buys units (a gain that rounds to 0 as a double), and Model 1's `postcheck` warnings for each
item's table up to the highest stock level the list reaches (its table is
computed again for this), so that a negative value on one item is found
where the total stays positive. It also warns, per application in
doubles, of a share of slots empty below the smallest normal double at
a stock level the list reaches (its gains lose digits there), and of an
item with no availability at any stock level up to its
`max_stock_level` (its share of slots empty rounding to 1 on every
subtype, from its backorders or the input's numbers). It suggests raised precision when the list
was computed in doubles. An `info` check says when nothing was found, and
another lists the items bought in groups.

## Plots, example, registry

- `plots.py` — `plot_availability_curve` (new): cumulative cost against
  aircraft availability; `plot_stock_levels_by_item` re-exported from
  Model 2.
- `example.py` — `EXAMPLE`: two subtypes flying different hours, four
  items given their arrival rates in each of the four ways, installed
  once, twice, or on half of one subtype's aircraft; it is in
  `examples/single_base_multi_lru_aircraft_availability.xlsx` and is
  `SPEC.example`.
- `__init__.py` — `SPEC`. As tables, the raw input is four sheets:
  `items`, `subtypes`, `applications` (may be empty) and `settings` (one
  optional row: `cost_cap`).
