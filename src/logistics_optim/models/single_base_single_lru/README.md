# Model 1: single base, single LRU

Source: Krister Svanberg, *"Optimization of spare part inventories on
several levels"*, Section 1 — transcribed at
`logistics-optim-web/literature/svanberg-sweden.md` (private repo). Equation
numbers below (e.g. "eq. (1.11)") refer to that transcription.

## The physical setup

One base, one workshop, one type of repairable item ("LRU" — line
replaceable unit; the paper's running example is an aircraft engine):

- Aircraft with a defect LRU arrive at the base as a **Poisson process**
  with intensity `lambda` (defects per time unit).
- A defect LRU is immediately pulled and sent to the workshop. If a spare is
  on hand it's installed immediately (aircraft stays operational); if not, a
  **backorder** is created and the aircraft is grounded until a spare
  becomes available.
- Repaired LRUs return to the spares inventory. Repair times are
  independent and identically distributed with mean `T`; the workshop can
  repair any number of units in parallel (unlimited capacity — an "M/G/inf
  queue" in queueing-theory terms).
- **Decision variable:** `s`, the stock level — how many spare LRUs are
  purchased and held at the base.

**Palm's theorem** (proved in the source's Appendix, for *any* repair-time
distribution with mean `T`, not just exponential) says: the number of units
in the workshop at a random point in time, `X`, is Poisson-distributed with
mean `lambda * T`. Everything below follows from that one fact.

## The governing equations

- `p(k) = P(X = k)`, the Poisson(`lambda*T`) pmf — eq. (1.3), computed
  recursively via eq. (1.5).
- `R(s) = P(X > s)`, the probability of a shortage at stock level `s` — eq.
  (1.6), recursively via eq. (1.7).
- `EBO(s) = E[(X - s)^+]`, the expected number of backorders at stock level
  `s` — eq. (1.4), recursively via eq. (1.11): `EBO(s+1) = EBO(s) - R(s)`.
- `VBO(s) = Var[(X - s)^+]`, the variance of the number of backorders — eq.
  (1.14), recursively via eq. (1.18).
- **Proposition 1.1** (optimal stock level): for a cost-per-spare `c` and a
  cost-per-grounded-aircraft `q`, the `s` minimizing `q*EBO(s) + c*s` is the
  smallest `s` with `R(s) <= c/q`.

## What the code in this directory does

- `schema.py` — `SingleBaseSingleLRUInput`: `arrival_rate` (`lambda`),
  `mean_repair_time` (`T`), `unit_cost` (`c`), `max_stock_level` (how far to
  tabulate `s`), `item_name`, and an optional `number_of_systems` (fleet
  size — not used by the recursion itself, only by availability-target
  lookups below).
- `raw_schema.py` — `SingleBaseSingleLRURawInput` + `resolve()`: lets an
  organization supply `arrival_rate` directly, *or* derive it from
  `number_of_systems * utilization_per_system / mtbr_hours` (fleet operating
  hours per unit time, divided by mean flight-hours between removals), with
  per-field time units normalized via `logistics_optim.units`.
- `compute.py`:
  - `backorder_table(params)` — builds the `p`/`R`/`EBO`/`VBO` recursion
    for `s = 0..max_stock_level` into one DataFrame. Because each row `s`
    differs from row `s-1` by exactly one purchased unit, this table also
    *is* the purchase order/cumulative-cost table.
  - `optimal_stock_level(table, backorder_cost)` — Proposition 1.1.
  - `basket_for_target(table, *, target_ebo=None, budget=None)` — cheapest
    row meeting an absolute EBO target and/or a budget cap.
  - `basket_for_availability_targets(table, number_of_systems,
    availability_targets)` — the same idea in fleet-availability terms
    (`availability = 1 - EBO(s) / number_of_systems`), for several targets
    at once (e.g. 80/90/95%).
- `plots.py` — `plot_efficient_curve` (cost vs. EBO, the classic METRIC
  tradeoff curve) and `plot_metrics_vs_stock` (`p`, `R`, `EBO`, `VBO` vs. `s`,
  log-scaled since all four decay towards zero).

See `logistics-optim-web/simulation/single_base_single_lru/README.md` for
how this is cross-checked against a Monte Carlo simulation.
