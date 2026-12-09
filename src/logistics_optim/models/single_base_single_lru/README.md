# Model 1: single base, single LRU

One base, one workshop, one type of repairable item ("LRU" — line
replaceable unit). This file documents the code in this directory — how to
use the schemas and what each function computes.

## What the code in this directory does

- `schema.py` — `SingleBaseSingleLRUInput`: `arrival_rate` (`lambda`,
  defects per time unit), `mean_repair_time` (`T`), `unit_cost` (`c`),
  `max_stock_level` (how far to tabulate the stock level `s`), `item_name`,
  and an optional `number_of_systems` (fleet size — not used by the
  recursion itself, only by availability-target lookups below).
- `raw_schema.py` — `SingleBaseSingleLRURawInput` + `resolve()`: lets an
  organization supply `arrival_rate` directly, *or* derive it from
  `number_of_systems * utilization_per_system / mtbr_hours` (fleet operating
  hours per unit time, divided by mean flight-hours between removals), with
  per-field time units normalized via `logistics_optim.units`.
- `compute.py`:
  - `backorder_table(params)` — builds a table of backorder metrics (`p`,
    `shortage_prob`, `fill_rate`, `expected_backorders`,
    `backorder_variance`, cost) for `s = 0..max_stock_level`, one row per
    stock level. Because each row `s` differs from row `s-1` by exactly one
    purchased unit, this table also *is* the purchase order/cumulative-cost
    table. **Valid range:** the recursion starts from
    `exp(-arrival_rate * mean_repair_time)`, so it raises `ValueError` once
    that product exceeds about 708 (the value is then below the smallest
    normal double). The repeated subtractions leave an absolute rounding
    error that grows with that product and with `max_stock_level`: at a
    product of 700 and the default `max_stock_level` about `1e-12` in
    `expected_backorders` and `3e-10` in `backorder_variance`, at a product
    of 20 about `1e-15` in `shortage_prob`. Entries smaller than the error
    carry no meaningful digits, and at high stock levels `shortage_prob`,
    `expected_backorders` and `backorder_variance` can be slightly negative
    (`fill_rate` slightly above 1).
  - `optimal_stock_level(table, backorder_cost)` — the cost-minimizing stock
    level for a given cost-per-spare vs. cost-per-shortage tradeoff.
  - `basket_for_target(table, *, target_ebo=None, budget=None)` — cheapest
    row meeting an absolute expected-backorders target and/or a budget cap.
  - `basket_for_availability_targets(table, number_of_systems,
    availability_targets)` — the same idea in fleet-availability terms
    (`availability = 1 - expected_backorders(s) / number_of_systems`), for
    several targets at once (e.g. 80/90/95%).
- `plots.py` — `plot_efficient_curve` (cost vs. expected backorders, the
  classic METRIC tradeoff curve) and `plot_metrics_vs_stock` (`p`,
  `shortage_prob`, `expected_backorders`, `backorder_variance` vs. `s`,
  log-scaled since all four decay towards zero).
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `backorder_table`). As tables, the raw input is one sheet,
  `items`, with a single row. `SingleBaseSingleLRURawInput.INPUT_PATHS` lists
  the alternative column sets that can supply `arrival_rate`.
