# Model 3: a central depot and several bases, one LRU

One type of repairable item ("LRU") held at a central depot, which has the
only workshop, and at several bases, which send their defect units to it.
The result is the efficient curve: for every number of spares bought, the
best split between the depot and the bases, and which of those splits are
efficient. This file documents the code in this directory — how to use the
schemas and what each function computes.

## What the code in this directory does

- `schema.py` — `DepotMultiBaseSingleLRUInput`, all times in the time unit
  of the arrival rates:
  - `item_name`, `unit_cost` (`c`, the same at the depot and every base),
    `mean_repair_time` (`T_rep`, at the depot workshop);
  - `transport_time_base_to_depot` (`T_bd`, may be 0) and
    `transport_time_depot_to_base` (`T_db`, must be positive: the bases'
    pipeline times are at least `T_db`, and Model 1's input takes no zero
    repair time);
  - `bases`: at least one `Base` (`base_name`, `arrival_rate` `lambda_j`),
    names unique and none called `depot`, which names the depot's column in
    the result;
  - `cost_cap` (`C^max`): the table covers every total stock up to the
    largest one costing at most this;
  - `approximation`: `vari-metric` (default) or `metric`, the distribution
    taken for a base's pipeline (below);
  - `number_of_systems`: optional fleet size across all bases, used only by
    availability-target lookups.
- `raw_schema.py` — `DepotMultiBaseSingleLRURawInput` + `resolve()`:
  - `items`: exactly one `ItemRawInput` (`item_name`, `unit_cost`,
    `mean_repair_time` with `mean_repair_time_unit`) — the same columns as
    Models 1 and 2 have on their `items` sheet;
  - `bases`: one `BaseRawInput` per base: `base_name`, and the arrival rate
    in any of Model 1's four ways (`INPUT_PATHS` is Model 1's: `direct`,
    `derived`, `calendar`, `removal_rate`), with the same column names,
    units and meaning. `number_of_systems` here is the fleet at that base.
    `as_model_1()` turns the row into Model 1's raw input (with placeholder
    repair time and cost), and both the arrival rate
    (`arrival_rate_from_path`) and `path_checks()` are Model 1's;
  - the rest is one row, `settings`: both transport times, each with its own
    `_unit` column; `cost_cap` (if omitted: `unit_cost` times Model 1's
    `default_max_stock_level` of the whole fleet's pipeline with no stock
    at the depot, `sum(lambda_j) * (T_db + T_bd + T_rep)`); `approximation`
    (read in any letter case); `number_of_systems` (if omitted and every
    base gives one, their sum).

  `resolve()` converts every time to days and every rate to per day.
- `compute.py`:
  - `max_total_stock(params)` — `s^max`, the largest number of spares
    costing at most `cost_cap`; `table_rows(params)` is one more.
  - `depot_arrival_rate`, `depot_time` — `lambda_0`, the bases' rates added
    up, and `T_0 = T_bd + T_rep`.
  - `depot_table(params, *, raised_precision=False)` — Model 1's
    `backorder_table` for the depot's pipeline (`lambda_0`, `T_0`), depot
    stock 0..`s^max`. Its `expected_backorders` and `backorder_variance`
    are `EBO_0` and `VBO_0`.
  - `pipeline_moments(params, depot_ebo, depot_vbo)` — each base's
    pipeline mean, variance and pipeline time for one depot stock, in the
    arithmetic of the depot values given (`float` or `Decimal`).
  - `negative_binomial_table(name, mean, ratio, unit_cost,
    max_stock_level)` — a base's backorder table (`p`, `shortage_prob`,
    `expected_backorders`, `unit_cost`, `cumulative_cost`, index
    `stock_level`) when its pipeline is negative binomial with this mean
    and variance-to-mean `ratio` (> 1).
  - `base_tables(params, depot_stock, depot_ebo, depot_vbo, *,
    raised_precision=False)` — every base's backorder table for base stock
    0..`s^max - depot_stock`. Under `metric`, and under `vari-metric` when
    the depot holds no stock, a base's pipeline is Poisson and its table is
    Model 1's `backorder_table` with the base's arrival rate and its
    pipeline time. Otherwise it is `negative_binomial_table`, except where
    the variance-to-mean ratio comes out at most 1: the depot then holds so
    much stock that its backorder variance and mean no longer differ in the
    arithmetic used, and the Poisson table, the negative binomial's limit,
    is used (`postcheck` reports it).
  - `fixed_depot_solutions(params, depot_stock, *, raised_precision=False)`
    — the allocation over the bases with the depot's stock held fixed:
    Model 2's `efficient_solutions` on `base_tables`, for 0..`s^max -
    depot_stock` base spares. One row per total stock (index
    `total_stock`): `stock_level_depot`, one `stock_level_<base_name>` per
    base, `base_purchased` and `marginal_value` (Model 2's
    `item_purchased` and quotient), `cumulative_cost`,
    `expected_backorders` (the bases' total), `depot_expected_backorders`,
    `depot_backorder_variance`.
  - `restricted_curves(params, *, raised_precision=False)` — those tables
    for depot stock 0, 1, ..., `s^max`, one at a time (a generator: they
    are not all held at once).
  - `efficient_curve(restricted)` — the core algorithm. Takes the
    restricted curves, not the schema, so it runs on tables computed any
    other way. At each total stock it keeps the row with the fewest
    expected backorders (of equal ones, the first given, i.e. the least
    depot stock), drops `base_purchased`/`marginal_value` (consecutive rows
    may come from different depot stocks), and adds `efficient`: whether
    the row's (cost, expected backorders) point is a vertex of the
    southwestern boundary of the convex hull of all of them — from total
    stock 0 to the first row with the fewest expected backorders. Points
    lying exactly on a hull edge are not vertices.
  - `analytic_efficient_curve(params, *, raised_precision=False)` —
    `efficient_curve(restricted_curves(params))`; this is `SPEC.core_table`.
    It has `s^max + 1` rows, all of them, not only the efficient ones: a
    row that is not efficient is still the cheapest way found to reach its
    expected backorders.
  - **Range and precision.** Every pipeline distribution's recursion starts
    from its probability of zero, which is at least `exp(-mean)`.
    `pipeline_means(params)` gives the largest mean each one has: the
    depot's `lambda_0 * T_0`, and each base's with no stock at the depot,
    `lambda_j * (T_db + T_bd + T_rep)`.
    - Up to a largest mean of 500 (`RAISED_PRECISION_ABOVE`, Model 1's) the
      whole computation runs in doubles, with Model 1's and Model 2's
      rounding behaviour: at the default `cost_cap` the last rows' expected
      backorders can be slightly negative, near `-1e-15`.
    - Above 500, or with `raised_precision=True`, it runs in 50-digit
      decimal arithmetic (`DECIMAL_DIGITS`): the depot and base tables keep
      their `Decimal` values, Model 2's running totals are kept in decimal,
      and the results are rounded to doubles.
      `raised_precision_needed(params, *, raised_precision=False)` says
      which. The bases' pipeline time is passed to Model 1's
      `backorder_table` as a double, so it carries a relative error of
      about `1e-16` either way.
    - Beyond a mean of about `2.3e18`, `exp(-mean)` is not representable in
      that arithmetic either, and `check_computable(params)` raises
      `ValueError` naming the depot or the base, before anything is
      computed (`analytic_efficient_curve`, `restricted_curves`,
      `fixed_depot_solutions` and `precompute` call it).
    - The computation takes time and memory growing with `s^max` squared
      times the number of bases (one allocation over the bases per depot
      stock): about a second for the example's 88 rows and three bases.
  - `precompute(raw, params, *, raised_precision=False)` — the bases' input
    path checks (Model 1's, under the base's name) when `raw` has them; a
    `warning` for the depot and each base whose largest mean is above 500,
    or one `info` check saying the computation runs in doubles or, when
    asked, in decimal; and an `info` check naming the approximation.
  - `postcheck(params, table, *, raised_precision=False)` — a `warning` for
    each of: `expected_backorders`, `depot_expected_backorders` or
    `depot_backorder_variance` below zero; `expected_backorders` going up
    with the total stock; and, under `vari-metric`, rows where the depot
    holds stock but `depot_backorder_variance` is not above
    `depot_expected_backorders` (where the Poisson limit was used). It
    suggests raised precision when the table was computed in doubles;
    `info` when nothing is found.
  - `basket_for_target` — re-exported unchanged from Model 1.
  - `basket_for_availability_targets(table, number_of_systems,
    availability_targets)` — Model 1's function of the same name on the
    full table (`availability = 1 - expected_backorders /
    number_of_systems`, with the bases' total expected backorders), with
    its `stock_level` column renamed to `total_stock`: for each target the
    cheapest total stock whose best split meets it, which need not be an
    efficient row.
- `plots.py` — `plot_efficient_curve` (every row as a point, the efficient
  rows joined as the efficient curve) and `plot_stock_levels_by_location`
  (Model 2's `plot_stock_levels_by_item` over the depot's and the bases'
  stock columns).
- `example.py` — `EXAMPLE`, one filled-in raw input (three bases, 36
  systems, the 80% target needing stock at the depot and at every base),
  the one in `examples/depot_multi_base_single_lru.xlsx`; it is
  `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_curve`). As tables, the raw input is
  three sheets: `items` (one row), `bases` (one row per base) and
  `settings` (one row).

Several LRU types at a depot and its bases are not covered here.
