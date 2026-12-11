# Model 5: a central depot and several bases, one LRU, several SRU

One type of repairable item ("LRU") used at several bases, whose every
defect is a defect in exactly one of its shop-replaceable units ("SRUs").
The bases hold spare LRUs but no workshop: a defect LRU goes to the central
depot, whose workshop repairs it by fitting a spare of the SRU it needs and
repairs the SRU itself, while the depot sends a spare LRU to the base.
Spares are bought of the LRU at the depot and at each base, and of each
SRU at the depot. The result is the efficient curve: the solutions the
source's three-step heuristic computes, each a stock of the LRU at the
depot and at every base and of every SRU, and which of them are efficient.
This file documents the code in this directory — how to use the schemas
and what each function computes.

The model combines Model 3 (the depot and the bases) with Model 4 (the LRU
and its SRUs) and reuses their functions. Only the METRIC approximation is
offered: it is the only one the source gives for this model.

## Final input (`schema.py`)

`DepotMultiBaseSingleLRUMultiSRUInput`, every time in the time unit of the
arrival rates:

- `item_name` — label for the LRU.
- `unit_cost` — cost of one spare LRU, the same at the depot and at every
  base. The source allows a different price at the depot and at each
  base; one price is narrower than that.
- `mean_repair_time` — time to repair a defect LRU at the depot's workshop
  when a spare of the SRU it needs is in stock (Model 4's meaning). May
  be 0.
- `transport_time_base_to_depot` and `transport_time_depot_to_base` — the
  fixed transport times of a defect LRU to the depot and of a functioning
  one to a base, as in Model 3. Either may be 0.
- `bases` — at least one of Model 3's `Base`: `base_name` and the
  `arrival_rate` of defect LRUs there. The LRU's arrival rate at the
  workshop is not a field: it is the bases' added up.
- `srus` — at least one of Model 4's `SRU`: `sru_name`, `arrival_rate` of
  its defects, `mean_repair_time` of one of its defect units (above 0) and
  `unit_cost` of one spare.
- `cost_cap` — only solutions costing at most this are computed.
- `number_of_systems` — optional fleet size across all bases, used only by
  availability-target lookups.

Base names and SRU names are each unique, no base shares a name with an
SRU, and none is `depot`, since each names a stock column of the result.

## Raw input (`raw_schema.py`)

`DepotMultiBaseSingleLRUMultiSRURawInput` and `resolve()`. As tables it is
four sheets, each one a sheet other models have too, with the same
columns:

- `items` — exactly one `ItemRawInput` row, the LRU: `item_name`,
  `unit_cost`, `mean_repair_time` and `mean_repair_time_unit`. Here
  `mean_repair_time` may be 0, as in Model 4. The LRU's own arrival-rate
  columns of Models 1 and 4 are not read: the bases give it.
- `bases` — one row per base, Model 3's `BaseRawInput` unchanged: its
  arrival rate in any of Model 1's four ways, and optionally
  `number_of_systems`, the systems operating from it.
- `srus` — one `SRURawInput` row per SRU: Model 4's row, with its two ways
  of giving the SRU's arrival rate (`INPUT_PATHS`):
    - `direct`: `arrival_rate`, with `arrival_rate_time_unit`;
    - `share`: `share_of_lru_failures`, the fraction of the LRU's defects
      that are in this SRU (above 0, at most 1), of the bases' arrival
      rates added up.
- `settings` — one row: `transport_time_base_to_depot` and
  `transport_time_depot_to_base`, each with its `_unit`; `cost_cap`;
  `number_of_systems`. It has no `approximation` column: Models 3 and 4
  read that one, so a workbook holding it can still run this model, which
  ignores it.

Validation refuses repeated base names (`repeated_base_name`), a base named
`depot` (`reserved_base_name`), repeated SRU names (`repeated_sru_name`),
an SRU named `depot` (`reserved_sru_name`) and an SRU named like a base
(`sru_named_as_base`), the last three reported on the `srus` sheet.

`resolve()` converts every time to days and every rate to per day. When
`cost_cap` is omitted it is the cost of Model 1's `default_max_stock_level`
of spare LRUs for the whole fleet's pipeline with no stock anywhere: every
defect LRU in transport or repair, and every defect SRU in repair. When
`number_of_systems` is omitted on `settings`, it is the bases' added up,
if every base gives one.

## Computation (`compute.py`)

The source's procedure has three steps, each built from earlier models:

1. The SRU stocks at the depot, by Model 2's marginal allocation, as in
   Model 4.
2. For each SRU stock of Step 1, the LRU stock at the depot, growing from
   0, with none at the bases; then the convex hull of all those curves.
   This is Model 4's procedure for the depot's workshop, whose LRU repair
   time includes the transport to the depot.
3. For each efficient solution of Step 2, the LRU stock at the bases, by
   Model 2's marginal allocation over the bases as in Model 3; then the
   convex hull of all those curves.

The cost cap is applied as in Model 4: a solution costing no more than a
billionth of a spare of the cheapest kind over `cost_cap` is within it.

- `lru_arrival_rate(params)` — the bases' arrival rates added up: the
  rate at which defect LRUs reach the workshop.
- `depot_time(params)` — the transport time to the depot and the repair
  time together.
- `workshop_input(params)` — the depot's workshop as Model 4's input, for
  Steps 1 and 2: the LRU (named `depot`) with `depot_time` as its repair
  time, the SRUs and the cost cap, under METRIC.
- `table_rows(params)` — an upper bound on the rows of
  `analytic_efficient_curve`, computed without it and without a loop over
  the cap: the table has at most one row per SRU solution and total LRU
  stock, which Model 4's `table_rows` bounds on `workshop_input`. On the
  example it is about 6 times the actual number.
- `sru_solutions(params, *, raised_precision=False)` — Step 1: Model 4's
  `sru_steps` on `workshop_input`, every SRU solution whose cost is within
  the cap, with Model 4's `sru_solutions` columns (index `sru_step`).
- `depot_lru_table(params, sru_ebo, max_stock_level, *,
  raised_precision=False)` — the LRU's backorder table at the depot for
  every depot stock up to `max_stock_level`, given the SRUs' summed
  expected backorders, and the name of the distribution taken for the
  number of LRUs on their way to the workshop or in it. That number's
  mean comes from the workshop's arrival rate, `depot_time` and the SRUs'
  summed backorders, as in Model 4. The distribution:
    - Poisson: Model 1's `backorder_table` for that mean.
    - Empty (Model 3's `empty_pipeline_table`) where the mean, as a time
      per unit of the arrival rate, is not positive as a double: only with
      no transport time to the depot, no repair time and the SRUs'
      backorders at or below zero in the arithmetic used (`postcheck`
      reports it).
- `depot_curves(params, *, raised_precision=False)` — Step 2's curves: for
  each SRU solution in turn, a table over every depot stock the cap leaves
  for it, from 0 up, with no stock at the bases (a generator). Columns:
    - `stock_level_depot` and one `stock_level_<sru_name>` per SRU;
    - `sru_step`, the SRU solution's step;
    - `cumulative_cost`;
    - `expected_backorders`, the bases' with no stock there;
    - `depot_expected_backorders`, the depot's backorders of the LRU;
    - `sru_expected_backorders`, the SRU solution's summed backorders;
    - `depot_distribution`: `poisson` or `empty`.
- `depot_solutions(params, *, raised_precision=False)` — Step 2's convex
  hull: Model 4's `efficient_curve` over `depot_curves`, every point with
  `efficient`, whether it is one of Step 2's efficient solutions.
- `base_tables(params, depot_ebo, max_stock_level, *,
  raised_precision=False)` — each base's backorder table for every base
  stock up to `max_stock_level`, given the depot's expected backorders of
  the LRU. A base's pipeline is Poisson, with the mean Model 3 gives it
  from the transport time from the depot and the depot's backorders. It is
  Model 1's `backorder_table`, or Model 3's `empty_pipeline_table` where
  the pipeline time is not positive as a double: only with no transport
  time from the depot and the depot's backorders at or below zero in the
  arithmetic used (`postcheck` reports it).
- `base_curve(params, depot_solution, *, raised_precision=False)` — Step 3
  for one of Step 2's solutions (a row of `depot_solutions`): Model 2's
  `efficient_solutions` over `base_tables`, one row per number of base
  spares while the total cost is within the cap. Columns: the depot's,
  each base's and each SRU's stock, `sru_step`, `cumulative_cost`,
  `expected_backorders` (the bases' added up), the Step 2 solution's
  `depot_expected_backorders`, `sru_expected_backorders` and
  `depot_distribution`, and `base_distribution` (`poisson` or `empty`).
- `restricted_curves(params, *, raised_precision=False)` — Step 3's curves,
  gathered by SRU solution (a generator): for each SRU solution that one
  of Step 2's efficient solutions has, the `base_curve`s of those
  solutions, keeping at each total LRU stock (depot and bases together)
  the row with the least expected backorders, and of equal ones the one
  with the least depot stock. A row left out costs the same as one kept
  and has no fewer expected backorders, so the efficient curve is the
  same; leaving it out is what keeps the table within `table_rows`. The
  set of efficient solutions can be smaller than the source's: when two
  splits of the same total have equal expected backorders, the source
  counts both, and the table keeps only one: the one with the least depot
  stock, or, when they differ only by rounding, the lower.
- `efficient_curve(restricted)` — Model 4's function, re-exported: every
  point sorted by cost and, among equal costs, by expected backorders
  (index `solution`), with `efficient`, whether it lies on the
  southwestern boundary of their convex hull, a vertex or on an edge.
- `analytic_efficient_curve(params, *, raised_precision=False)` —
  `efficient_curve(restricted_curves(params))`; this is `SPEC.core_table`.
  It has the columns of `base_curve` and `efficient`, and every solution
  `restricted_curves` keeps, not only the efficient ones.
- `basket_for_target` — re-exported unchanged from Model 1.
- `basket_for_availability_targets(table, number_of_systems,
  availability_targets)` — Model 4's function, re-exported: for each
  target, the cheapest computed solution whose expected backorders at the
  bases meet it, which need not be efficient, with its index as
  `solution`.

The efficient curve is the source's heuristic, which the source says gives
a very good approximation in most cases without proving it. Enumerating
every stock of small cases shows it can miss efficient solutions in two
ways:

- In Step 1, as in Model 4: with unequal SRU costs, Model 2's marginal
  allocation can skip the SRU stock that is best for a budget.
- In Step 2, which decides the depot stock with no stock at the bases: a
  depot stock that is not efficient there can be part of an efficient
  solution once the bases hold stock, and Step 3 never sees it.

Step 3 adds no miss of its own: every base spare costs the same and each
base's backorders are convex in its stock, so the marginal allocation
gives the best split of every number of base spares. That rests on the one
LRU price of this implementation; with different prices at the bases,
Step 3 would have Step 1's kind of miss too. When an efficient
solution is missed, a point the curve marks efficient can lie above the
boundary of all solutions. The tests keep one case of each kind.

## Range, precision and checks

`pipeline_means(params)` gives the largest mean each pipeline has: the
LRU's at the depot with no SRU stock (named `depot`), each SRU's, and
each base's with no stock at the depot or of any SRU. Every pipeline
distribution's recursion starts from its probability of zero, which is no
smaller than the exponential of minus that mean.

- Up to a largest mean of 500 (`RAISED_PRECISION_ABOVE`, Model 1's), the
  whole computation runs in doubles.
- Above 500, or with `raised_precision=True`, it runs in 50-digit decimal
  arithmetic (`DECIMAL_DIGITS`): the SRU and base tables keep their
  `Decimal` values, as do Model 2's running totals and the SRUs' sums, and
  the results are rounded to doubles; the depot's table is computed in
  that arithmetic and rounded to doubles. `raised_precision_needed(params,
  *, raised_precision=False)` says which. The depot's and the bases'
  pipeline times are passed to Model 1's `backorder_table` as doubles, so
  they carry a relative error of about `1e-16` either way.
- Beyond a mean of about `2.3e18` the starting probability is not
  representable in that arithmetic either: `check_computable(params)`
  raises `ValueError` naming the depot, the SRU or the base, before
  anything is computed. `analytic_efficient_curve`, `restricted_curves`,
  `depot_curves`, `sru_solutions` and `precompute` call it.
- The table has at most a row per SRU solution and total LRU stock, but
  the work grows with the number of Step 2's efficient solutions times
  the LRU spares left for each, and with the number of bases, each of
  which gets its own table for each of those solutions: the example's
  1,456 rows take about a second, while 150 bases at a `table_rows` of
  about 15,000 took 51 seconds. The default `cost_cap` (when the raw input leaves it blank) can
  allow far more when the SRUs are much cheaper than the LRU, the usual
  case: on the example's input `table_rows` is then about 150,000. A
  caller with a bound on the rows should give `cost_cap`, and can check
  `table_rows` first.

`precompute(raw, params, *, raised_precision=False)` records, when `raw`
has them, each base's Model 1 input path check and each SRU's Model 4 path
checks. It gives a `warning` when the SRUs' arrival rates add up to more
than 1% away from the bases': the bases' sum is used as the workshop's
arrival rate, and each SRU's own rate for its pipeline. Then a `warning`
for each pipeline whose largest mean is above 500, or one `info` check
saying the computation runs in doubles or, when asked, in decimal; and an
`info` check naming the approximation, METRIC.

`postcheck(params, table, *, raised_precision=False)` gives a `warning`
for each of:

- `expected_backorders`, `depot_expected_backorders` or
  `sru_expected_backorders` below zero;
- `expected_backorders` going up with the total LRU stock on one SRU
  solution's curve;
- rows where the depot's pipeline was taken as empty;
- rows where the bases' pipelines were taken as empty.

It suggests raised precision when the table was computed in doubles, and
gives one `info` check when it finds nothing.

## Plots, example, registry

- `plots.py` — `plot_efficient_curve` (Model 4's: each SRU solution's
  curve as a thin line, the efficient points joined as the efficient
  curve) and `plot_stock_levels` (Model 4's `plot_stock_levels_by_item`:
  the LRU's stock at the depot and at each base, and each SRU's, along the
  efficient curve).
- `example.py` — `EXAMPLE`, one filled-in raw input (an engine flown from
  Model 3's three bases, with Model 4's three SRUs; the 80% target needs
  spare engines at the depot and at every base and spares of every SRU),
  the one in `examples/depot_multi_base_single_lru_multi_sru.xlsx`; it is
  `SPEC.example`.
- `__init__.py` — `SPEC`: this model's entry in `logistics_optim.registry`
  (`core_table` is `analytic_efficient_curve`), with the `items`, `bases`,
  `srus` and `settings` sheets above.

Several LRU types, each with its own SRUs, are not covered here.
