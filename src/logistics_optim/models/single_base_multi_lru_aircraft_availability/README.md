# Model 8: aircraft availability over several LRU (the Aircraft Availability Model)

One aircraft type, made up of subtypes, and several repairable items
(LRUs) installed on them: a number per aircraft (QPA), on a share of each
subtype's aircraft. Aircraft availability is the product formula over the
items, and spares are bought from a shopping list ordered by the gain in
log availability per dollar. Source: T. J. O'Malley, *The Aircraft
Availability Model: Conceptual Framework and Mathematics* (LMI, 1983),
Chapters 2 and 3 and Appendix C. This file documents the code in this
directory: how to use the schemas and what each function computes.

The items' expected backorders come from Model 1's single-site table
(`backorder_table`), one per item: the source's own EBO engine is METRIC's
base and depot (its Appendix B), which this model does not include.
Several aircraft types sharing items (the source's Chapter 4) are not
included either: the input is one type.

## What the code in this directory does

- `schema.py` — the final input, all times in days:
  - `Item`: `item_name`, `arrival_rate` (defects per day over the whole
    fleet), `mean_repair_time`, `unit_cost` (`C_i`), `max_stock_level`
    (how far its table goes) and `stock_on_hand` (`n(i)`, the spares
    already owned, where the shopping list starts; at most
    `max_stock_level`).
  - `Subtype`: `subtype_name`, `number_of_systems` (its aircraft) and
    `utilization_per_system` (flying hours per aircraft per day), given
    for every subtype or for none.
  - `Application`: `item_name` on `subtype_name`, `qpa` (units per
    aircraft that carries it) and `application_share` (the share of the
    subtype's aircraft that carry it, in (0, 1]).
  - `AircraftAvailabilityInput`: `items`, `subtypes`, `applications` (every
    item on at least one subtype, a pair at most once) and `cost_cap`.
    `number_of_systems` is a property: the aircraft of every subtype.
- `raw_schema.py` — `AircraftAvailabilityRawInput` + `resolve()`:
  - `items` (`ItemRawInput`): the arrival rate in one of four ways
    (`INPUT_PATHS`, the first complete one used): `arrival_rate` directly;
    `mtbr_hours`, flying hours between removals of one installed unit,
    with the hours its installed units fly (the sum over its subtypes of
    `qpa * application_share * number_of_systems *
    utilization_per_system`); `mtbr_calendar_time` of one installed unit,
    with the number of installed units; `removals_per_1000_hours` with
    the same hours. With one subtype, `qpa` 1 and share 1 these are Model
    1's columns of the same names. `max_stock_level` defaults to Model 1's
    horizon (at least `stock_on_hand`), `stock_on_hand` to 0.
  - `subtypes` (`SubtypeRawInput`): `utilization_per_system` with its own
    time unit; needed on every subtype when an item gives `mtbr_hours`
    or `removals_per_1000_hours`.
  - `applications` (`ApplicationRawInput`): `qpa` defaults to 1 and
    `application_share` to 1. An item with no row is installed once on
    every aircraft of every subtype; `resolve()` writes those rows out.
  - `cost_cap` defaults to the cost of buying every item from its stock
    on hand to its `max_stock_level`.
  - `path_checks()` records, per item, the path used and a warning for
    another complete path more than 1% away; `number_of_systems` is a
    property, as on the final input.
  - Validation names the sheet: repeated item, subtype or application
    names, an application naming an item or subtype that is not there,
    `utilization_per_system` on some subtypes only, or missing where an
    item counts failures per flying hour.
- `compute.py`:
  - `component_availability(expected_backorders, installed, qpa,
    application_share, use_factor)` — equation (2.4) ((2.1) with use
    factor 1): the probability that an aircraft of one subtype is not
    missing a unit of the item, elementwise over arrays, in the
    arithmetic of its arguments. With `qpa` Z, share 1 and use factor 1
    it is the `(1 - EBO/(N Z))^Z` of Sherbrooke's multi-item formula.
  - `installed_units(params)` — `T_i`, each item's installed units over
    the fleet.
  - `use_factors(params)` — `U_{h(k),i}` per (item, subtype), equation
    (2.3): the flying hours a unit installed on the subtype receives over
    the average a unit of the item receives. A unit on subtype k
    receives `qpa * share * F_k` hours over `qpa * share * N_k` units, as
    the source counts them on p. 2-4, so its hours are the subtype's
    `utilization_per_system`. Equation (2.3) as printed (pp. 2-5 and 4-4)
    divides `F_k` by the units instead, which gives `1 / (qpa * share)`
    for a type of one subtype, where the factor is 1 by the source's
    definition; this code follows the definition. All 1 when no subtype
    gives a utilization.
  - `item_availability(params, expected_backorders)` — equation (2.2) per
    item: the subtypes' equation (2.4), weighted by their aircraft, 1 on
    the subtypes the item is not installed on.
  - `availability_rate(component_availabilities)` — equation (2.5),
    their product.
  - `item_tables(params, *, raised_precision=False)` — Model 1's
    `backorder_table` per item (its range and precision included; with
    `raised_precision`, `Decimal` values).
  - `starting_backorders(params)` and `check_slots(params, backorders)` —
    the items' expected backorders at their stock on hand, and the
    refusal (`ValueError`) where `U * EBO / T`, the probability that an
    installed slot waits for a spare, is above 1 at the stock on hand of
    some item on some subtype: equation (2.4) is then not a probability
    (see Known limitations).
  - `component_tables(params, item_tables)` — Table 3-1 per item, from its
    stock on hand to its `max_stock_level`: `expected_backorders` and
    `component_availability` (equation (2.2)) per stock level, and
    `unit_cost`. Calls `check_slots` first.
  - `convexified_segments(log_availability, start)` — one item's units as
    the list buys them: where a unit improves ln q more than the unit
    before it, Appendix C (p. C-9) groups units and gives each the group's
    geometric mean improvement factor; a group runs between two vertices
    of the upper concave hull of ln q over the stock levels. A run of zero
    component availability from the start is one group with an infinite
    gain.
  - `shopping_list(component_tables, cost_cap)` — the core algorithm
    (Chapter 3). Takes per-item tables (not the schema), so the same
    function runs on simulated ones. Returns one row per purchase (index
    `step`) in decreasing sort value, `ln(q_n / q_{n-1}) / C_i`
    (equation (3.2)): `item_purchased`, `units_purchased` (more than 1
    for a group), `sort_value`, `cumulative_cost` (of the units bought,
    not of the stock on hand), `expected_backorders` (all items'),
    `availability` (equation (3.3), kept as a running sum of ln q, equal
    to equation (2.5) at the row's stock levels), and one
    `stock_level_<item_name>` column per item. Step 0 is the stock on
    hand. As Model 2, the step that takes the cost to or past `cost_cap`
    is the last; the list also ends when every item reaches its
    `max_stock_level`. Ties go to the item listed first. Computed in the
    arithmetic of the tables' values; returns doubles.
  - `analytic_shopping_list(params, *, raised_precision=False)` — the
    model's core table: `shopping_list(component_tables(params,
    item_tables(params)), params.cost_cap)`.
  - `basket_for_availability_targets(table, number_of_systems, targets)` —
    the first (cheapest) step whose `availability` reaches each target,
    one row per target, with `achieved_availability` and `step`. The
    `availability` column already holds the fleet, so
    `number_of_systems` is only checked to be positive. `ValueError` for
    a target no step reaches.
  - `precompute(raw, params, *, raised_precision=False)` — the items'
    input paths, Model 1's precision decision per item, whether use
    factors are used (and their range), and the arithmetic of the list;
    raises Model 1's `ValueError` for an item beyond its range and
    `check_slots`'s.
  - `postcheck(params, table, *, raised_precision=False)` — a warning for
    an `availability` outside [0, 1] or falling, a negative `sort_value`
    or `expected_backorders`: rounding residue of doubles, which raised
    precision removes. An `info` check lists the items bought in groups.
  - `table_rows(params)` — at most one step per unit between stock on hand
    and `max_stock_level`, and at most Model 2's `allocation_steps` under
    `cost_cap` (a step buys at least one unit), plus step 0.
  - `work(params, *, raised_precision=False)` — an upper bound in Model 1's
    unit: `RUN_WORK` (1,000), Model 1's `table_work` per item, per stock
    level from the stock on hand `LEVEL_WORK` (3) plus
    `APPLICATION_WORK` (0.5) per subtype the item is on (`DECIMAL_TIMES`,
    30, times that at raised precision), and per step of the list
    (`allocation_steps`) `STEP_WORK` (15) plus `STOCK_WORK` (1) per item.
- `plots.py` — `plot_availability_curve` (new): cumulative cost against
  aircraft availability, the source's availability curve;
  `plot_stock_levels_by_item` re-exported from Model 2.
- `example.py` — `EXAMPLE`: two subtypes flying different hours, four
  items given their arrival rates in each of the four ways, installed
  once, twice, or on half of one subtype's aircraft; it is in
  `examples/single_base_multi_lru_aircraft_availability.xlsx` and is
  `SPEC.example`.
- `__init__.py` — `SPEC`. As tables, the raw input is four sheets:
  `items`, `subtypes`, `applications` (may be empty) and `settings` (one
  optional row: `cost_cap`).

## Known limitations

- **`U * EBO / T` above 1 (serious).** Equation (2.4) takes `U * EBO / T`
  as the probability that an installed slot waits for a spare. Where an
  item's backorders at its stock on hand exceed what its installed units
  on a subtype can hold, so that this is above 1, the formula is not a
  probability and the model is not computed: `precompute` and
  `analytic_shopping_list` raise `ValueError` naming the item and subtype.
  It needs a repair pipeline larger than the installed units (or, with use
  factors, than those on a subtype flying more than the average). A
  stock on hand that brings it to at most 1 lets the model run.
- **Rounding (mild).** In doubles, a component availability within about
  `1e-16` of 1 stops improving, and the list goes on buying units with a
  sort value of 0 (or slightly below) until `cost_cap`; `postcheck` warns
  when that makes a value fall or go negative, and raised precision
  removes it up to the default horizon.
