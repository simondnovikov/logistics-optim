# Model 1: single base, single LRU

One base, one workshop, one type of repairable item ("LRU" — line
replaceable unit). This file documents the code in this directory — how to
use the schemas and what each function computes. For the physical setup and
governing equations behind the numbers, see the private site's math page
(developer-only): `logistics-optim-web/site/content/single_base_single_lru/math.md`.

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
    `shortage_prob`, `expected_backorders`, `backorder_variance`, cost) for
    `s = 0..max_stock_level`, one row per stock level. Because each row `s`
    differs from row `s-1` by exactly one purchased unit, this table also
    *is* the purchase order/cumulative-cost table.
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

See `logistics-optim-web/simulation/single_base_single_lru/README.md` for
how this is cross-checked against a Monte Carlo simulation.
