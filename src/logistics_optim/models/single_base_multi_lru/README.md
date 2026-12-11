# Model 2: one base, several LRU

`n` independent repairable line-replaceable units (LRUs) at one base,
allocated spares via the Marginal Allocation Algorithm. This file documents
the code in this directory — how to use the schemas and what each function
computes.

## What the code in this directory does

- `schema.py` — `LRUItem`: one LRU's parameters (`item_name`,
  `arrival_rate` (`lambda_j`), `mean_repair_time` (`T_j`), `unit_cost`
  (`c_j`), `max_stock_level`) — the same fields as Model 1's final schema,
  minus `number_of_systems` (that's shared, not per-item). `SingleBaseMultiLRUInput`:
  `items` (>= 2 LRUs, unique `item_name`s), `cost_cap` (`C^max`, stops the
  allocation algorithm), and an optional shared `number_of_systems`.
- `raw_schema.py` — `SingleBaseMultiLRURawInput` + `resolve()`: `items` is a
  list of Model 1's own `SingleBaseSingleLRURawInput` (one per LRU) — reuses
  its arrival-rate derivation and unit conversion unchanged, once per item.
  `cost_cap` is auto-computed (sum of each item's own resolved
  `max_stock_level * unit_cost`) if omitted.
- `compute.py`:
  - `item_tables(params, *, raised_precision=False)` — each item's own Model 1-shaped
    `backorder_table` (items are independent, so this is literally Model 1
    applied per item — including its range and precision: an item whose
    `arrival_rate * mean_repair_time` exceeds 500 is tabulated in decimal
    arithmetic, and one beyond about `2.3e18` raises `ValueError` before
    any item is tabulated). With `raised_precision`, every item is
    tabulated in decimal arithmetic and its table keeps the unrounded
    `Decimal` values.
  - `precompute(raw, params, *, raised_precision=False)` — every item's
    Model 1 checks, starting with the item's input path checks (at raised precision with `decimal_values`, since the
    item tables keep their `Decimal` values), then one for the running total; raises Model 1's
    `ValueError` for an item beyond its range, like `item_tables` does.
  - `postcheck(params, table, *, raised_precision=False)` — a `warning`
    for each sign of double rounding residue: a running total of
    `expected_backorders` below zero or going up, a negative
    `marginal_value` (the paper's quotients are positive). It suggests
    raised precision when the tables were computed in doubles; `info`
    otherwise. It does
    not see a running total that is wrong but still positive: at the
    default lengths it can end near `1e-13` where the true value is far
    smaller.
  - `table_rows(params)` — the most rows `analytic_efficient_solutions` can
    have (one step per stock level of every item, plus step 0), without
    computing it; `cost_cap` may end the table earlier.
  - `work(params, *, raised_precision=False)` — an estimate of the
    elementary steps `analytic_efficient_solutions` takes, in Model 1's
    unit, known without running it: Model 1's `table_work` for each item,
    and `allocation_work(steps, items)` for the allocation, `STEP_WORK` (3)
    a step and `QUOTIENT_WORK` (3.5) per item and step: every step forms
    every item's quotient. `allocation_steps(costs, means, levels,
    cost_cap, *, in_decimal=False)` estimates the steps in two parts:
    - Until `saturation`, each item's shortage probability is above the
      rounding residue of one minus a distribution function near 1 (about
      5e-17 in doubles, scaled by the item's price over the cheapest, as
      the quotients are). `saturated_levels(means, tails)` gives where
      each item gets there. Up to it the allocation buys spares roughly in
      proportion to what they cost together.
    - From there the quotients are rounding residue, and the algorithm,
      as the source states it, goes on buying one item at a time until
      the cap or every table ends. That can be far more steps than the
      cheap items need; the estimate counts them, at most as many spares
      as the rest of the cap buys cheapest first. The algorithm is not
      changed.
  - `efficient_solutions(item_tables, cost_cap)` — the core Marginal
    Allocation Algorithm. Takes tables directly (not the schema), so the
    same function runs on analytic or simulated item tables. Returns one row
    per step: `item_purchased`, `marginal_value` (the canceled quotient),
    `cumulative_cost`, `expected_backorders`, and one
    `stock_level_<item_name>` column per item. `expected_backorders` is
    accumulated step by step from the items' total (Step 2), in the
    arithmetic of the tables' values. From double tables it carries a
    rounding error that grows with that total and with the number of items
    (up to about `2e-12` for a total near 1000, `1e-10` near 20000) and can
    end slightly below zero; from the `Decimal` tables of
    `item_tables(raised_precision=True)` it is kept in 50 digits. The
    returned table holds doubles either way.
  - `analytic_efficient_solutions(params, *, raised_precision=False)` —
    convenience wrapper: `efficient_solutions(item_tables(params,
    raised_precision=...), params.cost_cap)`.
  - `optimal_solution(table, backorder_cost)` — the efficient solution for a
    given cost-per-shortage `q`.
  - `basket_for_target` — re-exported unchanged from Model 1 (generic over
    `expected_backorders`/`cumulative_cost` columns).
  - `basket_for_availability_targets` — Model 1's function of the same name,
    with its output's `stock_level` column renamed to `step` (Model 2 has no
    single scalar stock level; see the per-item columns on `table` instead).
- `plots.py` — `plot_efficient_curve` re-exported unchanged from Model 1;
  `plot_stock_levels_by_item` (new) — each item's stock level vs. cumulative
  cost, showing how the algorithm spreads the budget across items.
- `example.py` — `EXAMPLE`, one filled-in raw input (three items, two
  given by fleet and reliability figures, one by its arrival rate), the one
  in `examples/single_base_multi_lru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_solutions`; `table_rows`,
  `precompute` and `postcheck` are the functions above). As tables, the raw input
  is two sheets: `items`, one row per LRU with Model 1's columns, and
  `settings`, a single optional row holding `cost_cap` and
  `number_of_systems`.
