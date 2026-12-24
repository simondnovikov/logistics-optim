# Model 7: a finite fleet with finite repair channels at the base and the depot

A fleet of `number_of_systems` (M) systems, each with one repairable LRU
installed (or `quantity_per_system` of them, which the model takes as one:
see the range below), `y` spare LRUs, and two workshops with a finite number of repair
channels each: `c_B` at the base, `c_D` at the depot. A failed LRU goes to
the base workshop or straight to the depot; the base sends on those it
cannot fix. A system whose LRU has failed is down until a spare is
available. Spares and channels both cost money, so a *design* is a choice
of `(y, c_B, c_D)`, and the model finds the designs that buy the most
availability for their cost. This file documents the code in this
directory: how to use the schemas and what each function computes.

Source: Gross, D., Miller, D. R. and Soland, R. M., *A Closed Queueing
Network Model for Multi-Echelon Repairable Item Provisioning*, technical
report T-446, The George Washington University, 1981. Section and page
numbers below are the report's.

Unlike Models 1 to 5, the fleet is finite (a system that is down generates
no failures) and repair capacity is finite (an LRU can wait for a free
channel), so the number of LRUs in repair is not Poisson. The equations
the code implements are the source's; this file only names them.

## Final input (`schema.py`)

`FiniteFleetRepairChannelsInput`, every rate and time in one time unit
(days, after `resolve()`). Every number is finite.

| Field | Type / allowed values | Meaning |
|---|---|---|
| `number_of_systems` | int, above 0 | M, the systems that should be operating. |
| `failure_rate` | float, above 0 | `mu_U`, the failure rate of the LRU on one operating system, all its `quantity_per_system` units together. A system that is down does not fail. |
| `share_to_base_repair` | float, 0 to 1 | `alpha`, the share of failed LRUs sent to the base workshop; `1 - alpha` go straight to the depot. |
| `share_base_repair_to_depot` | float, 0 to 1 | `beta`, the share of those sent to the base that it cannot fix and sends on to the depot after its own repair time. |
| `base_mean_repair_time` | float, above 0 | `1 / mu_B`, the mean time one base channel takes over one LRU. |
| `depot_mean_repair_time` | float, above 0 | `1 / mu_D`, the mean time one depot channel takes over one LRU. |
| `unit_cost` | float, above 0 | `k_y`, the cost of one spare. |
| `base_channel_cost` | float, above 0 | `k_B`, the cost of one base channel. |
| `depot_channel_cost` | float, above 0 | `k_D`, the cost of one depot channel. |
| `max_stock_level` | int, at least 0 | The box's bound on `y`. |
| `max_base_channels` | int, above 0 | The box's bound on `c_B`. |
| `max_depot_channels` | int, above 0 | The box's bound on `c_D`. |
| `start_at_pipeline_mean` | bool, default `False` | Whether the table starts at the mean of each of its pipelines, rounded down, instead of at no spares (see the range below). |
| `item_name` | text, default `item` | The LRU's label in tables and plots. |

Times are exponential; transport is not modelled. A design costs `k_y y +
k_B c_B + k_D c_D` (the objective (1)). The three bounds are the box of
designs searched: `0 <= y <= max_stock_level`, `1 <= c_B <=
max_base_channels`, `1 <= c_D <= max_depot_channels`.

## Raw input (`raw_schema.py`)

`FiniteFleetRepairChannelsRawInput` + `resolve()`: one row (sheet `items`)
with the same columns as the final input, except:

- the failure rate is given in any of Model 1's four ways (`INPUT_PATHS`,
  the same: `arrival_rate`, or `utilization_per_system` with
  `mtbr_hours`, or `mtbr_calendar_time`, or `utilization_per_system` with
  `removals_per_1000_hours`). Each gives the fleet's rate while every
  system operates; `failure_rate` is that over `number_of_systems`, which
  is required here;
- each repair time has its own `_unit`;
- the three bounds may be left out (`default_bounds`, below).

A time unit is one of `hour`, `day`, `week`, `month`, `year`, `day` when
blank.

| Sheet | Column | Meaning | Unit |
|---|---|---|---|
| `items` | `item_name` | The LRU's label; `item` when blank. | — |
| `items` | `number_of_systems` | Systems that should be operating, each with `quantity_per_system` of this LRU installed (required). | systems |
| `items` | `arrival_rate` | Failures across the fleet while every system operates, if already known. | per `arrival_rate_time_unit` |
| `items` | `arrival_rate_time_unit` | Time unit of `arrival_rate`. | time unit |
| `items` | `utilization_per_system` | Operating/flight hours per operating system. | hours per `utilization_time_unit` |
| `items` | `utilization_time_unit` | Time unit of `utilization_per_system`. | time unit |
| `items` | `mtbr_hours` | Mean time between removals, in operating hours. | operating hours |
| `items` | `mtbr_calendar_time` | Mean calendar time between removals on one operating system. | `mtbr_calendar_time_unit` |
| `items` | `mtbr_calendar_time_unit` | Time unit of `mtbr_calendar_time`. | time unit |
| `items` | `removals_per_1000_hours` | Removals per 1,000 operating hours. | per 1,000 operating hours |
| `items` | `quantity_per_system` | Units of the LRU installed on each system; 1 when blank. It changes neither the rate nor the availability (see the range). | units |
| `items` | `share_to_base_repair` | Share of failed LRUs sent to the base workshop, 0 to 1 (required). | fraction |
| `items` | `share_base_repair_to_depot` | Share of the LRUs sent to the base workshop that it cannot fix and sends on to the depot, 0 to 1 (required). | fraction |
| `items` | `base_mean_repair_time` | Expected repair time of one LRU in one base repair channel (required). | `base_mean_repair_time_unit` |
| `items` | `base_mean_repair_time_unit` | Its time unit. | time unit |
| `items` | `depot_mean_repair_time` | Expected repair time of one LRU in one depot repair channel (required). | `depot_mean_repair_time_unit` |
| `items` | `depot_mean_repair_time_unit` | Its time unit. | time unit |
| `items` | `unit_cost` | Cost per spare LRU (required). | cost |
| `items` | `base_channel_cost` | Cost per repair channel at the base (required). | cost, as `unit_cost` |
| `items` | `depot_channel_cost` | Cost per repair channel at the depot (required). | cost, as `unit_cost` |
| `items` | `max_stock_level` | Most spares a design may hold; when blank, see `default_bounds`. | stock level |
| `items` | `max_base_channels` | Most base repair channels a design may have; when blank, see `default_bounds`. | channels |
| `items` | `max_depot_channels` | Most depot repair channels a design may have; when blank, see `default_bounds`. | channels |
| `items` | `start_at_pipeline_mean` | TRUE to start the table at the mean number of units in each of its pipelines, rounded down, and buy that stock; FALSE when blank (see the range). | — |

`INPUT_PATHS` (Model 1's), each giving the fleet's failure rate while
every system operates:

| Target field | Path | Columns |
|---|---|---|
| `arrival_rate` (the fleet's; `failure_rate` is it over `number_of_systems`) | `direct` | `arrival_rate` |
| `arrival_rate` | `derived` | `utilization_per_system`, `mtbr_hours`, `number_of_systems` |
| `arrival_rate` | `calendar` | `mtbr_calendar_time`, `number_of_systems` |
| `arrival_rate` | `removal_rate` | `utilization_per_system`, `removals_per_1000_hours`, `number_of_systems` |

Every path gives the LRU's removals as the repair shop receives them, all
installed units together: `quantity_per_system` does not enter the rate.
Models 8 and 9 read their `mtbr_hours` and `removals_per_1000_hours`
(Model 8 also `mtbr_calendar_time`) per installed unit, as their sources
define them, so where a part has more than one unit per system (Model 8's
`qpa`, Model 9's `quantity_per_system`) the same column means a different
rate to them.

`raw.precompute_checks()` — Model 1's record of which failure-rate path
was used (and a warning for another complete path more than 1% away
or that cannot be computed), then
one `info` check for each bound that was left out, with its value and why.

### `default_bounds(raw)`

Returns the three bounds: those given, and for each one left out sets `max_stock_level` to Model 1's
horizon (`default_max_stock_level`, `load + 10 sqrt(load) + 10`) on the
repair pipeline, and each workshop's channel bound to the same horizon on
its load, but at most `number_of_systems + max_stock_level`, and 1 for a
workshop no LRU is routed to (`share_to_base_repair` 0 for the base, `1 -
alpha + alpha beta` 0 for the depot; a load that underflows to 0 gets the
horizon, 10). A workshop whose load is infinite in doubles gets
`number_of_systems + max_stock_level`, and its `info` check says so. A
bound that is given needs no load, so an input with every bound given
resolves whatever its loads; one leaving `max_stock_level` out with a
pipeline that is not finite raises `ValueError`. A workshop's load is the
mean number of LRUs in repair there with every system operating and a
channel free for every LRU: base `M mu_U alpha / mu_B`, depot `M mu_U (1 -
alpha + alpha beta) / mu_D`; the pipeline is their sum.

### `resolve(raw)`

Gives the final input with every rate and time in days and the bounds left
out set by `default_bounds`. `resolve()` raises `ValueError`, naming the
item and the field, when a repair time is not a positive finite number
once in days (`1e308` years overflows, `5e-324` hours underflows), and
naming the item and the columns of the path used when one system's failure
rate per day is not.

## Computation (`compute.py`)

Reading the result:

- The core table's designs are not nested: a dearer efficient design can
  have fewer channels at one workshop than a cheaper one, when spending
  shifts between spares and repair capacity.
- Near the top of the box the expected backorders keep falling by amounts
  of no practical meaning (`1e-21` and below); those rows are still
  efficient in the model's terms.
- The availability targets and the source's `prob_all_operating` targets
  usually pick different designs: the first asks for systems operating on
  average, the second for the whole fleet operating at once.

### `box(params)`

The bounds searched: `max_stock_level`, and each channel bound lowered to
`M + max_stock_level` where it is above (a workshop never has more LRUs
than that to repair). Every function below works on this box, so a channel
bound above it costs neither time nor memory.

### `log_relative_utilizations(params)`

The logarithms of the source's `x_U`, `x_B`, `x_D` (its solution of the
traffic equations (6), p. 10), which weigh the network's states; `-inf`
for an x of 0. `x_D` is 0 when no LRU reaches the depot
(`share_to_base_repair` 1, `share_base_repair_to_depot` 0). With
`share_to_base_repair` 0 the source's solution, normalized to `x_B = 1`,
does not exist; the function returns another solution of (6), with `x_B =
0` (the probabilities do not depend on which), and the result is the limit
of a small share.

### `expectations(params, weights, *, raised_precision=False)`

For every design of the box, `E[w(n_U)]` under the source's steady-state
distribution (3) for each named weight `w` (an array of non-negative
integers over `n_U = 0..M + max_stock_level`), where `n_U` is the number of
LRUs installed and operating or on the shelf. The arrays have shape (stock
levels, base channels, depot channels) of the box; a design with more
channels at a workshop than `M + y` is NaN. The normalizing constant is
computed with Buzen's convolution algorithm, U with D for each number of
depot channels, then that with B for each number of base channels and each
`y`.

- In double precision every factor and partial sum is carried as its
  natural logarithm and each sum is taken as its largest term times a sum
  of ratios (log-sum-exp), so no term over- or underflows at any fleet
  size, where plain doubles would. The results agree with 50-digit decimal
  arithmetic to about 13 significant digits at fleets of 400 and 1,000.
  Every sum is of positive terms, the source's probabilities and the
  backorders they give, and none is subtracted from a larger value, so the
  expected backorders keep those digits however small they are (the
  example's go down to `2e-21`).
- The sums run in blocks of at most `BLOCK_SIZE` (1,000,000) terms, so
  memory grows with `M + max_stock_level` (and the size of the box), not
  with its square: a box of 2,501 stock levels with one channel each took
  about 50 MB above the interpreter, 2,500 to 10,000 systems with no spares
  about 40 MB.
- The normalizing constant is formed as the sum over `n_U < M` plus the sum
  over `n_U >= M`, so the share of the second is at most 1 as computed.
- With `raised_precision=True` the same convolution runs in
  `DECIMAL_DIGITS` (50) decimal digits, with the results rounded to
  doubles; it is about 5 to 50 times slower, and more for a box with many
  base channels and no spares, where the exponentials are most of the run:
  over repeated measurements of version 0.29.0, about 65 to 95 times at
  1,000 systems with 100 to 150 base channels and one or two depot
  channels, and, with as many base channels as systems, about 90 to 310
  times at 100 and 200 systems with one to three depot channels and about
  230 to 420 times at 320 to 800 systems with one to eight (the run in
  doubles takes milliseconds there, and its time varies by half from one
  measurement to another). Each factor is carried as its
  logarithm and exponentiated once, as it enters the sums, whose terms are
  products of factors (Python's `Decimal` holds their range, which a double
  does not). An exponential of 50 digits costs some 80 products, and one
  per term, as in doubles, would take some 50 times as long for the same
  digits. The base's factors are kept from one number of depot channels to
  the next up to `KEPT_FACTORS` (100,000) of them, about 10 MB, and
  computed again for each beyond, so memory too grows with `M +
  max_stock_level` and the size of the box.

### `design_costs(params)`

The objective (1) for every design of the box.

### `design_table(params, *, raised_precision=False)`

One row per design of the box (with at most `M + y` channels at each
workshop): `item`, `stock_level` (`y`), `base_channels`, `depot_channels`,
`cumulative_cost`, `expected_backorders` (`E[(M - n_U)+]`, the systems
down for want of an LRU), `availability` (`1 - expected_backorders / M`,
`logistics_optim.availability.single_lru_availability`: the expected share
of the fleet operating) and `prob_all_operating` (`P(n_U >= M)`, the
source's A1, which it calls the availability).

### `efficient_designs(designs)`

The core table: the designs whose expected backorders are below those of
every design costing no more, in order of cost, index `design` from 0. Of
designs equal in both, the one with the fewest spares, then base channels,
is kept. It takes a table of designs, not the schema, so the same function
runs on designs evaluated another way (a simulation). A design whose
expected backorders are NaN is kept and is not taken to beat any other, so
a failed computation reaches `postcheck`'s NaN warning instead of dropping
that design and every dearer one.

### `analytic_efficient_designs(params, *, raised_precision=False)`

`efficient_designs(design_table(params))`, with `start_at_pipeline_mean` of
the designs from the start on; this is `SPEC.core_table`.

### `cheapest_designs(params, targets, *, systems_operating=None, also_required=None, raised_precision=False)`

The source's own problem (1)-(2), for several targets at once, one row per
target: the cheapest design of the box with
`P(n_U >= systems_operating) >= target` (M by default: A1) and `P(n_U >= k) >= A` for every `k: A` in
`also_required` (for example `{math.ceil(0.9 * M): 0.98}`). A `k` equal to
`systems_operating` raises `ValueError`: give that requirement as a
target. The box is searched whole rather than with the source's
Lawler-Bell implicit enumeration; the optimum is the same, and of designs
equal in cost the one most likely to have `systems_operating` operating is
returned. These designs need not be in the core table: it is efficient in
expected backorders, which this probability does not follow.

### `basket_for_availability_targets(table, availability_targets)`

The cheapest efficient design reaching each availability target, one row
per target, from the table's `availability` column.

## Range, precision and checks

With `start_at_pipeline_mean` on, the designs have at least as many spares as
the mean number of LRUs in repair at both workshops together, with every
system operating and a channel free for every LRU, rounded down. Channels
start at 1 as without it.

That stock is bought: `cumulative_cost` counts it in every row. The rows are
the efficient designs among those; the whole box is computed either way.
Solutions with less stock at any place are not listed, and one of them may
meet a target for less: where the first row already meets one,
`logistics_optim.pipeline_start.restart_below_start` gives the input to
compute the table again from without the option.

It does not notice a target met further down. The first row has one channel
in each workshop, so its availability can be far below every target, while a
design with fewer spares than the start and more channels reaches one for
less: compare with the table without the option where channels are cheap
against spares.

Where the start is above `max_stock_level`, the designs start at no spares as
with the option off. `precompute` then records a `warning` naming the limit,
and otherwise an `info` check with the number of spares bought for the start
and their cost. `table_rows` counts from the start, `work` the whole box.

With a `quantity_per_system` Q above 1, `failure_rate` is that of a
system's Q units together, as the rate columns give it. The model takes a
system that is down not to fail, so while it waits for a spare its other
Q-1 units do not fail either, and a system is never missing two units: the
units missing are at most M, each is one system down, and the fleet fails
at the operating systems' rate. That is this model with one LRU per
system, so `availability` is exactly the share of systems with all their
units installed, under that assumption: the column changes nothing in the
model, and no check is needed.

The arithmetic, double precision in logarithms or 50-digit decimals, is
under `expectations` above.

### `check_computable(params)`

Raises `ValueError`, naming the item, when the box's arrays cannot exist:
the network's `M + max_stock_level + 1` states, or the box's designs, take
more than `ARRAY_BYTES_LIMIT` bytes (8 a value), `sys.maxsize // 2`: numpy
refuses an array from a little below `sys.maxsize` bytes without naming
the item, and half of it is far beyond what any machine maps. A large load
with the bounds left out can get there (a workshop load of `1e300` sets
`max_stock_level` to about `1e300`); `work` is `inf` for such an input. A
box within that but beyond the machine's memory raises `MemoryError`
instead, so check `table_rows` first. `expectations`, `design_table`,
`cheapest_designs` and `precompute` call it first.

### `precompute(raw, params, *, raised_precision=False)`

The raw input's `precompute_checks()` when there is a raw input; the
checks of the start at the pipeline's mean; the `x`
used, and when `share_to_base_repair` is 0 why it is not the source's (the
base's channels then change nothing, so every efficient design has one);
an `info` check when a channel bound exceeds M, saying that designs with
more than `M + y` channels at a workshop are left out and bounds above
`M + max_stock_level` lowered to it (the extra channels are never busy, so
the same design with `M + y` costs less: the source's bound, p. 14); an
`info` check when no LRU reaches the depot; and the arithmetic.
`ValueError` for a box that cannot be held (`check_computable`); every
other input is computed, and its own checks are all `info` (only
another complete failure-rate path that disagrees or cannot be computed, and
a start above `max_stock_level`, are
a warning): the log-domain arithmetic has
no range to run out of.

### `postcheck(params, table, *, raised_precision=False)`

`warning`s for: a column holding NaN (the computation failed there;
nothing to suggest but reporting the input); a column outside its range
(`expected_backorders` in `[0, M]`, `availability` and
`prob_all_operating` in `[0, 1]`); and `prob_all_operating` above
`availability` by more than `ROUNDING_TOLERANCE` (1e-12), which the math
rules out (every system operating is at most the expected share
operating). The last two suggest raised precision when computed in
doubles. At raised precision a value out of range is read as its bound,
but `prob_all_operating` above `availability` is a failed computation
(50-digit arithmetic resolves the difference): nothing to suggest but
reporting the input. Otherwise one `info` check. As computed,
`prob_all_operating` cannot exceed 1; the others can only by rounding,
when nearly the whole fleet is down.

### `table_rows(params, *, raised_precision=False)`

The number of designs in the box, from the start on, `sum over y of min(c_B max, M + y) *
min(c_D max, M + y)`, in closed form, which is the most rows the core
table can have.

### `work(params, *, raised_precision=False)`

An upper bound, up to constants measured on one machine, on the steps of
`analytic_efficient_designs`, in Model 1's unit: `sum_terms(params)` (the
terms of the convolutions,
`3 c_D max ((N + 1)^2 + c_B max (N + 1)(y max + 1))` with `N = M + y max` and the channel bounds of `box`: three
distinct sums per design, the two halves of the normalizing constant and
the backorders) at `LOG_TERM_WORK` (0.012), or `DECIMAL_TERM_WORK` (0.2)
at raised precision with `DECIMAL_FACTOR_WORK` (6) for each factor
exponentiated (`decimal_factors(params)`), plus `DESIGN_WORK` (0.5) per design of the box,
`DEPOT_CHANNEL_WORK` (160) per number of depot channels and
`CHANNEL_PAIR_WORK` (12) per pair of numbers of base and depot channels
(each costs a few array operations, however few its terms), and `RUN_WORK`
(2,000). At 2.5 microseconds a unit the bound was about 0.6 to 4.5 times
the measured run: below 1 (0.61 at worst, a unit taking about 4.1
microseconds) for large fleets with as many base channels, one to three
depot channels and up to three spares, where each base channel's cost
does not shrink with the spares; about 4.5 for square boxes without
spares. At raised precision, measured for version 0.29.0 without spares, each
run time an average of 10 runs, it was about 0.59 to 0.80 with as many base
channels as systems (100 to 400 of each, one to three depot channels; a
unit taking up to about 4.3 microseconds), and about 0.79 to 0.91 at 1,000
systems with 100 to 150 base channels (one or two depot channels; up to
about 3.2 microseconds). These runs are mostly exponentials.

## Plots, example, registry

`plots.py`:

### `plot_efficient_curve(table)`

Model 1's, re-exported: cost vs. expected backorders.

### `plot_designs(table)`

Spares, base channels and depot channels of each efficient design vs. its
cost.

### `plot_availability(table)`

Availability and the probability that every system operates vs. cost.

The rest:

- `example.py` — `EXAMPLE`: 24 aircraft, some 6.7 LRUs in repair with
  ample channels; the one in `examples/finite_fleet_repair_channels.xlsx`,
  and `SPEC.example`.
- `__init__.py` — `SPEC`: `core_table` is `analytic_efficient_designs`;
  the raw input is one sheet, `items`, with a single row.

The tests: `tests/test_finite_fleet_repair_channels.py` checks every
design of small boxes, including no base repair and no depot repair,
against the network's balance equations solved directly (without the
product form), the traffic equations, Section 5's monotonicity theorem on
every design, the efficient set and `cheapest_designs` against brute
force, and the double-precision results against 50-digit decimals.
