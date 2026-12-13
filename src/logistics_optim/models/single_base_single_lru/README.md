# Model 1: single base, single LRU

One base, one workshop, one type of repairable item ("LRU" — line
replaceable unit). This file documents the code in this directory — how to
use the schemas and what each function computes.

## What the code in this directory does

- `schema.py` — `SingleBaseSingleLRUInput`: `arrival_rate` (`lambda`,
  defects per time unit), `mean_repair_time` (`T`), `unit_cost` (`c`),
  `max_stock_level` (how far to tabulate the stock level `s`), `item_name`,
  and an optional `number_of_systems` (fleet size — not used by the
  recursion itself, only for the `availability` column and its target
  lookups below).
- `raw_schema.py` — `SingleBaseSingleLRURawInput` + `resolve()`: lets an
  organization supply the arrival rate in any of four ways
  (`INPUT_PATHS`), with per-field time units normalized via
  `logistics_optim.units`:
  - `direct`: `arrival_rate`;
  - `derived`: `number_of_systems * utilization_per_system / mtbr_hours`
    (fleet operating hours per unit time, divided by operating hours
    between removals);
  - `calendar`: `number_of_systems / mtbr_calendar_time`, for an MTBR stated
    in calendar time per system ("one removal every 50 days per aircraft").
    This is not `mtbr_hours` in another unit: `mtbr_hours` counts operating
    hours only, so converting 50 days to 1,200 hours and giving it as
    `mtbr_hours` would be wrong;
  - `removal_rate`: `number_of_systems * utilization_per_system *
    removals_per_1000_hours / 1000`, the reciprocal of `mtbr_hours` scaled
    to 1,000 operating hours.
  - `arrival_rate_from_path(raw, path)` computes the rate, per day, from one
    complete path (Model 3 uses it for its bases). When a row completes
    several paths, `resolve()` uses the first in that order. `raw.path_checks()` records which paths were complete and which
    was used (`info`), plus a `warning` for each other path whose arrival
    rate is more than `PATHS_AGREE_WITHIN` (1%) of the used value away from
    it, or cannot be computed at all.

- `compute.py`:
  - `backorder_table(params, *, raised_precision=False, decimal_values=False)` — builds a table of backorder metrics (`p`,
    `shortage_prob`, `fill_rate`, `expected_backorders`,
    `backorder_variance`, cost) for `s = 0..max_stock_level`, one row per
    stock level. Because each row `s` differs from row `s-1` by exactly one
    purchased unit, this table also *is* the purchase order/cumulative-cost
    table. With `number_of_systems` it also has `availability`, right after
    `expected_backorders`: the expected share of systems up. Each system
    has one unit of the LRU installed, so a backorder is an empty slot on a
    system of its own and at most the N systems are down; the expected
    systems down are `EBO(s) - EBO(s + N)`, for which the recursion is
    continued N stock levels past `max_stock_level`, keeping only the
    `max_stock_level + 1` values of EBO it needs, so that memory does not
    grow with N (`logistics_optim.availability.expected_backorders_beyond`,
    `systems_down_from_backorders`), and the
    column is `1 - (EBO(s) - EBO(s + N)) / N`
    (`logistics_optim.availability.share_up_availability`), in the
    recursion's arithmetic. It is in [0, 1] and above `1 -
    expected_backorders / number_of_systems` where the pipeline can hold
    more units than there are systems (at `lambda * T = 3`, N = 2: 0.124
    against -0.50 at s = 0, 0.535 against 0.376 at s = 2); at `lambda * T
    = 20`, N = 40 the two differ by about 1e-6 with no stock. The table
    still has `max_stock_level + 1` rows. Without `number_of_systems` the
    column is
    left out. **Range and precision:** the recursion starts from
    `exp(-arrival_rate * mean_repair_time)`.
    - Up to a product of `RAISED_PRECISION_ABOVE` (500) the recursion runs
      in doubles; its starting value stays a normal double up to about 708,
      and the switch is made with a margin below that. The repeated subtractions leave an absolute
      rounding error that grows with the product and with
      `max_stock_level`: at a product of 700 and the default
      `max_stock_level` about `1e-12` in `expected_backorders` and `3e-10`
      in `backorder_variance`, at a product of 20 about `1e-15` in
      `shortage_prob`. Entries smaller than the error carry no meaningful
      digits, and at the default `max_stock_level` the last rows of
      `shortage_prob` and `backorder_variance` are typically slightly
      negative (`fill_rate` slightly above 1) even at a product of 2;
      `postcheck` reports them.
    - Above 500, or with `raised_precision=True` at any product, the same
      recursion runs in `DECIMAL_DIGITS` (50) decimal digits and its results
      are rounded to doubles (`decimal_values=True` keeps the `Decimal`s); `p`
      is then `0.0` wherever the true value is below the double range. This
      is slower (about a second per 150,000 stock levels) and `precompute`
      records it. The rounding error is of the same kind, some thirty orders of
      magnitude smaller: up to the default `max_stock_level` (ten standard
      deviations above the product) every entry is the correctly rounded
      double. An explicit longer table reaches entries below about `1e-43`,
      from roughly fourteen standard deviations up, which again carry no
      meaningful digits and can be slightly negative.
    - Beyond a product of about `2.3e18` the starting value is not
      representable in that arithmetic either, and `ValueError` is raised
      before anything is tabulated.
    - The table needs several hundred bytes per stock level while it is
      built. A `max_stock_level` beyond the machine's address space fails at
      once with `MemoryError`; one that merely exceeds its memory does not,
      so check `table_rows` first. The `max_stock_level` that `resolve()`
      picks when none is given grows with the product
      (`product + 10 * sqrt(product) + 10`), so a large product means a
      large table without anyone having asked for one.
  - `check_computable(params)` — raises the `ValueError` above, and does
    nothing else. `backorder_table` and `precompute` call it first.
  - `raised_precision_needed(params, *, raised_precision=False)` — whether
    `backorder_table` runs in decimal arithmetic.
  - `precompute(raw, params, *, raised_precision=False, decimal_values=False)`
    — the raw input's `path_checks()` when `raw` has them, then one
    `Check`: which arithmetic the recursion runs in and why. It is a
    `warning` whenever the product is above 500, whether or not raised
    precision was asked for, and `info` otherwise. A decimal decision says
    the results are rounded to doubles, or with `decimal_values` (the
    caller keeps `backorder_table`'s `Decimal` values, as Model 2 does at
    raised precision) that they are kept in decimal.
  - `default_max_stock_level(product)` — the horizon `resolve()` picks when
    none is given.
  - `postcheck(params, table, *, raised_precision=False)` — one `warning`
    per column with values outside its valid range (`p`, `shortage_prob`,
    `fill_rate`, `availability` in [0, 1]; `expected_backorders`,
    `backorder_variance` at least 0), and one where `availability` is below
    `1 - expected_backorders / number_of_systems` by more than rounding
    (`logistics_optim.availability.availability_findings`), suggesting
    raised precision when the table was computed in doubles; one `info`
    check when every value is in range. In doubles the rows far beyond the
    mean that leave rounding residue in the other columns can also leave
    `availability` a few units in the last place above 1 (the example: 14
    of its 76 rows, by at most `7e-16`), or below that bound where the
    recursion's residue N levels further is negative. Raised
    precision is said to remove such values only up to
    `default_max_stock_level`, which is as far as it does.
  - `table_rows(params)` — the number of rows `backorder_table` will have
    (`max_stock_level + 1`), without computing it.
  - `work(params, *, raised_precision=False)` — an upper bound on the
    elementary steps `backorder_table` takes at that precision, known
    without running it; its unit, one row of the recursion in double
    precision, is every model's. It is `table_work(rows, in_decimal=...)`:
    `TABLE_WORK` (250) for building the table, and per row 1, or
    `DECIMAL_ROW_WORK` (5) in decimal arithmetic; with `number_of_systems`
    N, `CONTINUED_ROW_WORK` (0.25, or 1 in decimals) for each of the N
    stock levels the recursion is continued, and `AVAILABILITY_ROW_WORK`
    (0.5, or 2) for each row's availability. Every model's `work`
    counts what its computation can at most do, from closed forms on the
    input alone (Model 5 may also compute its Steps 1 and 2, see its
    README), and weighs each count by a constant measured on one
    machine, where a unit took about 2.5 microseconds; so it is an upper
    bound on the run time up to those constants, not an estimate of it. A
    count beyond a float is `inf` (`as_work`), and every model's `work`
    gives `inf` rather than NaN (`finite_or_inf`).
  - `optimal_stock_level(table, backorder_cost)` — the cost-minimizing stock
    level for a given cost-per-spare vs. cost-per-shortage tradeoff.
  - `basket_for_target(table, *, target_ebo=None, budget=None)` — cheapest
    row meeting an absolute expected-backorders target and/or a budget cap.
  - `basket_for_availability_targets(table, availability_targets)` — the
    same idea in fleet-availability terms, for several targets at once (e.g.
    80/90/95%): for each, the first row whose `availability` is at least
    the target, with that value as `achieved_availability`: here the
    cheapest stock level that reaches it. It works on any table with an
    `availability` column in order of cost, which is how the other models
    reuse it; there it is the cheapest of the rows their algorithm
    computed (Model 2: the first step of its allocation). `ValueError` for
    a table without `availability` or a target no row reaches.
- `plots.py` — `plot_efficient_curve` (cost vs. expected backorders, the
  classic METRIC tradeoff curve) and `plot_metrics_vs_stock` (`p`,
  `shortage_prob`, `expected_backorders`, `backorder_variance` vs. `s`,
  log-scaled since all four decay towards zero).
- `example.py` — `EXAMPLE`, one filled-in raw input (40 systems, λT = 20),
  the one in `examples/single_base_single_lru.xlsx`; it is `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `backorder_table`; `table_rows`, `precompute` and
  `postcheck` are the functions above). As tables, the raw input is one sheet,
  `items`, with a single row. `SingleBaseSingleLRURawInput.INPUT_PATHS` lists
  the alternative column sets that can supply `arrival_rate`.
