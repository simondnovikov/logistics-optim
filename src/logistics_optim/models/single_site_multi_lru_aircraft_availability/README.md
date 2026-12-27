# Model 8: aircraft availability over several LRU (the Aircraft Availability Model)

One aircraft type, made up of product variants, and several repairable items
(LRUs) installed on them: a number per aircraft, on a share of each
product variant's aircraft. The core table is a shopping list that buys spares in
order of the gain in aircraft availability per dollar, with the aircraft
availability after each purchase. Source: T. J. O'Malley, *The Aircraft
Availability Model: Conceptual Framework and Mathematics* (LMI, 1983);
equation numbers below are the report's. This file documents the code in
this directory: how to use the schemas and what each function computes.

The items' expected backorders come from Model 1's single-site table
(`backorder_table`), one per item; the report's own depot-and-site
backorder computation is not included. Several aircraft types sharing
items are not included either: the input is one type.

## Final input (`schema.py`)

All times in days. Every number is finite.

`Item`:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text | Label of the item. |
| `demand_rate` | float, above 0 | Removals per day over the whole fleet. |
| `repair_turnaround_time` | float, above 0 | Mean time from the removal of a unit to its return to the shelf, every wait in between included: the model adds none. |
| `unit_price` | float, above 0 | Price of one spare. |
| `max_stock_level` | int, at least 0 | How far its table goes. |
| `existing_quantity` | int, at least 0, default 0, at most `max_stock_level` | The spares already owned, where the shopping list starts. |
| `start_at_pipeline_mean` | bool, default `False` | Whether this item starts at the mean of each of its pipelines, rounded down, instead of at the existing quantity (see the range below). |
| `demand_per_operating_hour` | bool, default `False` | Whether its removals come with operating hours. Only such an item's backorders are spread over the product variants by the hours they operate (`use_factors`); any other item's by its installed units alone. |

`ProductVariant`:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `product_variant_name` | text | Label of the product variant. |
| `number_of_systems` | int, above 0 | Its aircraft. |
| `operating_hours_per_system` | float above 0, optional | Operating hours per aircraft per day, given for every product variant or for none, and needed when an item has `demand_per_operating_hour`. |

`Application`, an item on a product variant:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `item_name` | text | The item installed. |
| `product_variant_name` | text | The product variant it is on. |
| `quantity_per_system` | int, at least 1 | Units per aircraft that carries it. |
| `application_share` | float, in (0, 1] | The share of the product variant's aircraft that carry it. |

`AircraftAvailabilityInput`:

| Field | Type / allowed values | Meaning |
|---|---|---|
| `items` | list of at least one `Item` | The items. |
| `product_variants` | list of at least one `ProductVariant` | The product variants. |
| `applications` | list of at least one `Application` | Every item on at least one product variant, a pair at most once. |
| `cost_cap` | float, above 0 | Stop the shopping list once its cumulative cost reaches this. |

`number_of_systems` is a property: the aircraft of every product variant, so the
core table always has an `availability` column. `systems_by_variant`, also a
property, is each product variant's aircraft by its name.

## Raw input (`raw_schema.py`)

`AircraftAvailabilityRawInput` + `resolve()`. As tables, the raw input is
four sheets: `items`, `product_variants`, `applications` (may be empty) and
`settings` (one optional row: `cost_cap`). A time unit is one of `hour`,
`day`, `week`, `month`, `year`, `day` when blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | Label of the item (required). | — |
| `items` | `demand_rate` | Removals over the fleet, if known. | per `demand_rate_time_unit` |
| `items` | `demand_rate_time_unit` | Time unit of `demand_rate`. | time unit |
| `items` | `mtbr_hours` | Mean time between removals (MTBR) of one installed unit, in operating hours. | operating hours |
| `items` | `mtbr_calendar_time` | Mean time between removals (MTBR) of one installed unit, in calendar time. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals per 1,000 operating hours of one installed unit: `1000 / mtbr_hours`. | per 1,000 operating hours |
| `items` | `repair_turnaround_time` | Mean time from the removal of a unit to its return to the shelf, every wait in between included: the model adds none (required). | `repair_turnaround_time_unit` |
| `items` | `repair_turnaround_time_unit` | Time unit of `repair_turnaround_time`. | time unit |
| `items` | `unit_price` | Price of one spare (required). | price |
| `items` | `max_stock_level` | Tabulation horizon; Model 1's horizon (at least `existing_quantity`) when blank. | stock level |
| `items` | `existing_quantity` | Spares already owned; the shopping list starts from them; 0 when blank. | units |
| `items` | `start_at_pipeline_mean` | TRUE to start this item at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |
| `product_variants` | `product_variant_name` | Label of the product variant (required). | — |
| `product_variants` | `number_of_systems` | Aircraft of this product variant (required). | aircraft |
| `product_variants` | `operating_hours_per_system` | Operating hours per aircraft, given for every product variant or none. | hours per `operating_hours_time_unit` |
| `product_variants` | `operating_hours_time_unit` | Its own time unit. | time unit |
| `applications` | `item_name` | The item installed, as on the `items` sheet (required). | — |
| `applications` | `product_variant_name` | The product variant it is installed on, as on the `product_variants` sheet (required). | — |
| `applications` | `quantity_per_system` | Units installed per aircraft that carries the item, read here and not on `items`, where other models have a column of this name; 1 when blank. | units |
| `applications` | `application_share` | Share of the product variant's aircraft that carry the item; 1 when blank. | fraction |
| `settings` | `cost_cap` | Stop the shopping list at this cumulative cost; when blank, see below. | cost |

`items` (`ItemRawInput`) gives the demand rate in one of four ways
(`INPUT_PATHS`, the first complete one used):

| Target field | Path | Columns | Demand rate |
|---|---|---|---|
| `demand_rate` | `direct` | `demand_rate` | directly |
| `demand_rate` | `derived` | `mtbr_hours`, `product_variants.operating_hours_per_system` | the hours its installed units operate (the sum over its product variants of `quantity_per_system * application_share * number_of_systems * operating_hours_per_system`) over `mtbr_hours` |
| `demand_rate` | `calendar` | `mtbr_calendar_time` | the number of installed units over `mtbr_calendar_time` of one installed unit |
| `demand_rate` | `removal_rate` | `removals_per_1000_hours`, `product_variants.operating_hours_per_system` | `removals_per_1000_hours` of one installed unit, on the same hours |

Every removal that sends a unit to the workshop counts, scheduled ones
included, since each needs a spare; a mean time between failures (MTBF) is
another figure. The rates are per installed unit, so with
`quantity_per_system` 1 per system: with one product variant,
`quantity_per_system` 1 and share 1 these are Model 1's columns of the same
names. Models 1 to 7, 10 and 11 read these columns per system, all installed
units together, whatever their `quantity_per_system`, so at a
`quantity_per_system` above 1 the same value means a different rate there. A
path field written `product_variants.operating_hours_per_system` is a column
of another sheet (`logistics_optim.input_paths`): the path is complete when
every row of `product_variants` gives it. `max_stock_level` defaults to Model
1's horizon (at least `existing_quantity`), `existing_quantity` to 0.

- `product_variants` (`ProductVariantRawInput`): `operating_hours_per_system`
  with its own time unit.
- `applications` (`ApplicationRawInput`): `quantity_per_system` defaults to 1 and
  `application_share` to 1. An item with no row is installed once on
  every aircraft of every product variant; `resolve()` writes those rows out.
- `cost_cap` defaults to the cost of buying every item from its existing
  quantity to its `max_stock_level` (the cheapest `unit_price` where that is 0),
  by `logistics_optim.names.default_cost_cap`. A default that is not a
  finite number, an item's own cost or their total, is refused with a
  `ValueError` naming the item, or saying that the total is not finite, and
  suggesting `cost_cap` or a lower `max_stock_level`.
- `path_checks()` records, per item, the path used, an `info` check when
  that path is not per operating hour but another complete one is (the item
  then has use factors), and a warning for another complete path more
  than 1% away or that cannot be computed; `number_of_systems` is a
  property, as on the final input.
- Validation names the sheet: repeated item, product variant or application
  names, an application naming an item or product variant that is not there,
  `operating_hours_per_system` on some product variants only, and an item whose only
  complete-looking path needs `operating_hours_per_system` that `product_variants`
  does not give (`missing_input_path`, located on `product_variants`).

### `resolve(raw)`

`resolve()` sets `demand_per_operating_hour` when any complete path for the
item is per operating hour (`mtbr_hours` or `removals_per_1000_hours`,
`per_operating_hour()`), whichever path gives the rate: the data then says
its demand follows operating hours. An item given only `demand_rate` or
`mtbr_calendar_time` is taken as not driven by operating hours, and its use
factors are 1.

## Computation (`compute.py`)

The installed units, the use factors and an item's availability
(`installed_units`, `use_factors`, `log_item_availability`,
`log_availability_rate`, `starting_backorders`, `check_slots`) are in
`slots.py`, the item and component tables and the shopping list in
`compute.py`, from which all of them can be imported.

Availabilities are carried as natural logarithms, in every column and helper
whose name has `log` in it, from equation (2.4) to the list's total; only the
`availability` column is exponentiated, row by row. Powers become products,
products sums, and the sort values are differences of logarithms, so a large
`quantity_per_system` or an availability near 1 keeps its digits.

### `log_component_availability(expected_backorders, installed, quantity_per_system=1, application_share=1.0, use_factor=1.0)`

`logistics_optim.availability`'s, re-exported: equation (2.4) ((2.1) with
use factor 1) in logarithms: `quantity_per_system * ln(1 - x)`, x the share of slots empty,
and with an `application_share` b below 1
`ln(1 + b * (exp(quantity_per_system * ln(1 - x)) - 1))`, `ln(1 + .)` and `exp(.) - 1` taken without forming the sum
(`log1p`, `expm1`; at raised precision `decimal_log1p` and `decimal_expm1`,
whose series are used below 0.01). `log_aircraft_availability` there, which
Model 2 uses, sums the same logarithms with every item on every system, and
`aircraft_availability` exponentiates that sum.

### `component_availability(expected_backorders, installed, quantity_per_system=1, application_share=1.0, use_factor=1.0)`

The exponential of `log_component_availability`, for a caller that wants
the probability.

### `installed_units(params, *, in_decimal=False)`

Each item's installed units over the fleet, in `Decimal` if `in_decimal`;
`ValueError` in doubles where the fleet, a product variant's aircraft, a
`quantity_per_system` or an item's sum is beyond the largest double
(`beyond_largest_double`).

### `use_factors(params, *, in_decimal=False)`

The use factor of equation (2.3) per (item, product variant) the item is on.
For an item with `demand_per_operating_hour`: the product variant's
`operating_hours_per_system` over the average operating hours of the item's
installed units, so that they average 1. Otherwise 1. Computed in `Decimal`, so
that the sums of hours cannot overflow, and rounded to doubles unless
`in_decimal`; `ValueError` in doubles for a factor that `beyond_doubles` finds
(not a normal, finite, positive double).

### `log_item_availability(params, expected_backorders, *, in_decimal=False, installed=None, factors=None)`

Equation (2.2) per item, in logarithms: the product variants' component
availabilities, weighted by their aircraft, 1 on the product variants the item is
not installed on. An item on every aircraft of one product variant keeps its
component's logarithm. Otherwise the mean is `1 + s`, s the weighted sum of
`exp(l) - 1` over its product variants' logarithms l, taken as `ln(1 + s)` while
s > -1/2 and below as the logarithm of the weighted sum of `exp(l)`, a
log-sum-exp, so that it keeps its digits near 1 and near 0 and its value
where that sum is below the smallest double.

### `log_availability_rate(log_component_availabilities)`

Equation (2.5) in logarithms: their sum.

### `item_tables(params, *, raised_precision=False)`

Model 1's `backorder_table` per item (its range and precision included;
with `raised_precision`, `Decimal` values), items of one pipeline sharing
one computed table (Model 1's `backorder_tables`).

### `starting_backorders(params, *, raised_precision=False)`

The items' expected backorders at their `existing_quantity`.

### `check_slots(params, backorders, *, installed=None, factors=None)`

The refusal (`ValueError`) where the component availability would not be a
probability at the stock some item starts from, on some product variant (see below).
Where such an item's start at its pipeline's mean was not made, the message
says which limit has no room for it.

### `component_tables(params, item_tables, *, factors=None)`

Per item, from its existing quantity to its `max_stock_level`: `item`,
`expected_backorders` and `log_component_availability` (the item's, from
`log_item_availability`) per stock level, and `unit_price`. Calls
`check_slots` first. In the arithmetic of `item_tables`: for an input that
`runs_in_decimal` without being asked, pass `item_tables(params,
raised_precision=True)` (doubles raise `ValueError` there);
`analytic_shopping_list` switches by itself.

### `convexified_segments(log_availability, start)`

One item's units as the list buys them, as `(from, to, gain)` with the gain
in log availability. Where a unit gains more than the unit before it, the
units are grouped, as the report's Appendix C does, each unit getting the
group's average gain: a group runs between two vertices of the upper
concave hull of the log availability over the stock levels. A run of zero
availability from the start is one group with an infinite gain.

### `shopping_list(component_tables, cost_cap)`

The core algorithm (Chapter 3). Takes per-item tables (not the schema), so
the same function runs on simulated ones. Returns one row per purchase
(index `step`) in decreasing sort value (equation (3.2)): `item_purchased`,
`units_purchased` (more than 1 for a group), `sort_value`,
`cumulative_cost` (of the units bought, not of the existing quantity),
`expected_backorders` (all items'), `log_availability` (equation (3.3) in
logarithms: the sum of the items' logarithms at the row's stock levels,
`log_availability_rate` there, and `-inf` while an
item's availability is 0), `availability` (its exponential), and one
`stock_level_<item_name>` column per item. Step 0 is the existing quantity. As
in Model 2, the step that takes the cost to or past `cost_cap` is the last;
the list also ends when every item reaches its `max_stock_level`. Ties go
to the item listed first. Both totals are added up afresh at every row, as
a running total keeps the rounding of its first terms. Computed in the arithmetic of the tables' values;
returns doubles.

### `analytic_shopping_list(params, *, raised_precision=False)`

The model's core table: `shopping_list(component_tables(params,
item_tables(params)), params.cost_cap)`, from the existing quantity or, with
`start_at_pipeline_mean`, the pipelines' means.

### `basket_for_availability_targets(table, availability_targets)`

Model 1's lookup on the `availability` column: the first step reaching each
target, one row per target, with `achieved_availability` and `step`. The
list buys by availability per dollar, so this is the cheapest of its steps.
`ValueError` for a target no step reaches.

## Range, precision and checks

`runs_in_decimal`, `beyond_largest_double` and `beyond_doubles` are in
`slots.py`, `precompute` and `postcheck` in `checks.py`, `table_rows` and
`work` in `bounds.py`; `compute.py` imports them all.

With `start_at_pipeline_mean` on, an item starts at the mean number of its
units in repair, its demand rate times its repair time, rounded down. An item
starts from its existing quantity at a place where that is more, and the items
with the option off start there.

That stock is bought: `cumulative_cost` counts it in every row, above the
existing quantity, and so do the limits on the cost. From there the list goes
on as from the same existing quantity. An input refused at its existing
quantity (below) runs where the start leaves no more backorders than slots; the
input to restart with is then the refused one, and the table there is is the
one to keep. Solutions with less stock at any place are not listed, and one of
them may meet a target for less: where the first row already meets one,
`logistics_optim.pipeline_start.restart_below_start` gives the input to compute
the table again from without the option. Nothing checks a target met only
further down.

An item whose start is above its `max_stock_level` starts as with the option
off. Where the others' starts together cost `cost_cap` or more, every item
starts as with its option off. `precompute` records a `warning` naming each
limit that a start is beyond, and, where some item does start at its means, an
`info` check with the number of spares bought for the start and their cost.
`table_rows` and `work` count from the start.

- **Refused (serious).** Where an item's expected backorders at the stock it
  starts from, times its use factor on a product variant, exceed its installed
  units, the component availability (equation (2.4)) is not a probability
  there, and the model is not computed: `precompute` and
  `analytic_shopping_list` raise `ValueError` naming the item and product
  variant. It needs a repair pipeline larger than the installed units (or, with
  use factors, than those on a product variant that operates more than the
  average). An `existing_quantity` or a `start_at_pipeline_mean` that brings it
  down lets the model run. Model 1's own range applies to each item's table.
- **Use factors out of the range of doubles (mild).** The use factors
  are computed in `Decimal`. Where one would round to 0, a subnormal or
  infinity as a double (product variants' operating hours or application shares
  hundreds of orders of magnitude apart), the whole run is computed at
  raised precision, and `precompute`
  records it as a `warning` naming the item and product variant. Only what is
  refused at raised precision too (an item with more expected
  backorders than its slots, above) is refused. Carrying the
  availability in logarithms does not cover these factors: equation
  (2.4)'s share of slots empty, `U * EBO / T`, is formed from them as a
  plain double.
- **A fleet, quantity_per_system or installed units beyond the largest double
  (mild).** A fleet, a product variant's aircraft or a `quantity_per_system` of
  2^1024 or more, or an item's installed units summing past about 1.8e308,
  would overflow in doubles: the whole run is computed at raised precision, and
  `precompute` records it as a `warning` naming the product variant or the item
  (and the product variant, for a `quantity_per_system`). The logarithms do not
  cover these either: `quantity_per_system` multiplies `ln(1 - x)`, and the
  installed units divide the backorders, as plain doubles.
- **Rounding (mild).** Carried in logarithms, an availability near 1
  keeps its digits, and so do Model 1's expected backorders, which doubles
  compute from their definitions within about `5e-14` of their own size up
  to the default horizon: far beyond an item's mean its sort values are
  tiny but positive. Where an item's expected backorders come out
  negative, a sort value is negative or the availability falls in its last
  digits (Model 1's recursions, which raised precision runs, leave such
  residue far beyond an item's mean),
  `postcheck` warns of each, and in doubles suggests raised precision,
  which removes such residue up to Model 1's default horizon. Installed
  units near the largest double make the share
  of slots empty underflow in doubles, so a unit's gain can round to
  exactly 0; `postcheck` warns of that too.

### `runs_in_decimal(params, *, raised_precision=False)`

Whether the run is computed at raised precision: when asked, when a use
factor is `beyond_doubles`, or when the fleet, a product variant's aircraft, a
`quantity_per_system` or an item's installed units are `beyond_largest_double`.
`analytic_shopping_list`, `precompute`, `postcheck` and `work` all follow
it, and each computes the use factors once.

### `beyond_largest_double(params)`

The fleet, the product variants' aircraft, the quantity_per_system and the
installed units, one text each, that are beyond the largest double: in doubles
they would overflow.

### `beyond_doubles(factors)`

The use factors that do not round to a normal, finite, positive double.

### `precompute(raw, params, *, raised_precision=False)`

Records the items' input paths (when `raw` has them), Model 1's precision
decision per item, the start at the pipelines' means, which items' use factors
follow operating hours (and their range), and the arithmetic of the list. It
warns about an item whose availability is 0 at the stock it starts from (the
aircraft availability then starts at 0, and that item's first units that give
it an availability above 0 are bought first whatever they cost, unless
`cost_cap` ends the list first) and about an item with no stock to buy
(`max_stock_level` equal to `existing_quantity`). It raises Model 1's
`ValueError` for an item beyond its range and `check_slots`'s.

### `postcheck(params, table, *, raised_precision=False)`

Gives a `warning` for an `availability` outside [0, 1] or falling, a
negative `sort_value` or `expected_backorders`, a `sort_value` of exactly 0
at a step that buys units (a gain that rounds to 0 as a double), and Model
1's `postcheck` warnings for each item's table up to the highest stock
level the list reaches (its table is computed again for this), so that a
negative value on one item is found where the total stays positive. It also
warns, per application in doubles, of a share of slots empty below the
smallest normal double at a stock level the list reaches (its gains lose
digits there), and of an item with no availability at any stock level up to
its `max_stock_level` (its share of slots empty rounding to 1 on every
product variant, from its backorders or the input's numbers). It suggests raised
precision when the list was computed in doubles. An `info` check says when
nothing was found, and another lists the items bought in groups.

### `table_rows(params, *, raised_precision=False)`

At most one step per unit between the stock it starts from and `max_stock_level`, and
at most Model 2's `allocation_steps` under `cost_cap` (a step buys at least
one unit), plus step 0.

### `work(params, *, raised_precision=False)`

An upper bound in Model 1's unit on the core table, `precompute` and
`postcheck` together (the last two compute item tables again), at the precision
the run uses (`runs_in_decimal`): `RUN_WORK` (1,000), per application
`APPLICATION_RUN_WORK` (30, its use factor, slots and postcheck in all three),
per product variant `PRODUCT_VARIANT_WORK` (3, the passes over the product
variants), per item `ITEM_CHECK_WORK` (1,000, its Model 1 postcheck) and Model
1's `tables_work` (each distinct pipeline once) four times (up to
`max_stock_level` twice, up to `existing_quantity` twice: precompute's, and
postcheck's for an item it never bought), per stock level from the existing
quantity `LEVEL_WORK` (3) plus `APPLICATION_WORK` (0.5) per product variant the
item is on (`DECIMAL_TIMES`, 30, times that at raised precision, and there
`DECIMAL_LOG_WORK`, 100, more per product variant: the Decimal logarithms and
exponentials of equations (2.4) and (2.2)), and per step of the list
(`allocation_steps`) `STEP_WORK` (15) plus `STOCK_WORK` (1) per item.

## Plots, example, registry

`plots.py`:

### `plot_availability_curve(table)`

New: cumulative cost against aircraft availability.

### `plot_stock_levels_by_item(table)`

Re-exported from Model 2.

The rest:

- `example.py` — `EXAMPLE`: a civil fleet of two product variants with different
  operating hours, four items given their demand rates in each of the four ways,
  installed once, twice, or on half of one product variant's aircraft; it is in
  `examples/single_site_multi_lru_aircraft_availability.xlsx` and is
  `SPEC.example`.
- `__init__.py` — `SPEC`, with the four sheets above: `items`,
  `product_variants`, `applications` (may be empty) and `settings` (one optional
  row: `cost_cap`).
