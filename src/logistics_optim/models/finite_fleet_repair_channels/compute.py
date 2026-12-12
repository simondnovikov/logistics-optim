"""Model 7: the closed queueing network of a finite fleet, its spares and
the repair channels at the base and the depot; the efficient designs and
the source's cheapest design for a service level.

Reference: Gross, Miller & Soland (1981), Sections 4-7, problem (1)-(2)
and equations (3)-(6).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from decimal import Decimal, localcontext

import numpy as np
import pandas as pd

from ...checks import Check, out_of_range
from ..single_base_single_lru.compute import (
    DECIMAL_DIGITS,
    as_work,
    decimal_context,
    finite_or_inf,
)
from .schema import FiniteFleetRepairChannelsInput

DESIGN_COLUMNS = ["stock_level", "base_channels", "depot_channels"]

# the most doubles in one block of the log-domain sums, so a large box is
# summed in blocks rather than all at once
BLOCK_SIZE = 2_000_000


def check_computable(params: FiniteFleetRepairChannelsInput) -> None:
    """`ValueError` if the source's solution of (6) does not exist for this
    input: it divides by the share sent to base repair."""
    if params.share_to_base_repair == 0:
        raise ValueError(
            f"{params.item_name}: share_to_base_repair is 0. The source's solution of its traffic equations (6), "
            "x_U = mu_B / (mu_U alpha), divides by it, so this model is not defined when no failed LRU goes to "
            "the base workshop"
        )


def log_relative_utilizations(params: FiniteFleetRepairChannelsInput) -> dict[str, float]:
    """The logarithms of the source's x_U, x_B, x_D (page 10): its solution
    of (6) with x_B = 1, taken from the logarithms of the inputs so that no
    ratio over- or underflows; `-inf` for an x of 0."""
    check_computable(params)
    log_alpha = math.log(params.share_to_base_repair)
    log_base_time = math.log(params.base_mean_repair_time)
    to_depot = 1 - params.share_to_base_repair + params.share_to_base_repair * params.share_base_repair_to_depot
    return {
        "U": -math.log(params.failure_rate) - log_alpha - log_base_time,
        "B": 0.0,
        "D": (math.log(to_depot) + math.log(params.depot_mean_repair_time) - log_alpha - log_base_time)
        if to_depot > 0
        else -math.inf,
    }


def _log_factors(log_x: float, channels: int, n_max: int) -> np.ndarray:
    """log(x^n / A(n)) for n = 0..n_max, A from equation (5)."""
    n = np.arange(n_max + 1)
    log_factorial = np.array([math.lgamma(k + 1) for k in range(n_max + 1)])
    log_a = np.where(n < channels, log_factorial, math.lgamma(channels + 1) + (n - channels) * math.log(channels))
    with np.errstate(invalid="ignore"):
        powers = np.where(n == 0, 0.0, n * log_x)
    return powers - log_a


def _decimal_factors(x: Decimal, channels: int, n_max: int) -> list[Decimal]:
    """x^n / A(n) for n = 0..n_max, A from equation (5): A(n) / A(n - 1) is
    n up to the number of channels and the number of channels above."""
    factors = [Decimal(1)]
    for n in range(1, n_max + 1):
        factors.append(factors[-1] * x / min(n, channels))
    return factors


def _logsumexp(terms: np.ndarray, axis: int) -> np.ndarray:
    """log(sum(exp(terms))) along `axis`, each sum scaled by its largest
    term; `-inf` for a sum of no terms."""
    largest = np.max(terms, axis=axis, keepdims=True)
    largest = np.where(np.isfinite(largest), largest, 0.0)
    with np.errstate(divide="ignore"):
        return np.squeeze(largest, axis) + np.log(np.sum(np.exp(terms - largest), axis=axis))


def _valid(params: FiniteFleetRepairChannelsInput) -> np.ndarray:
    """Which designs of the box are kept, shape (stock levels, base channels,
    depot channels): those with at most M + y channels at each workshop,
    more of which can never all be busy."""
    systems = params.number_of_systems
    stock = np.arange(params.max_stock_level + 1)[:, None, None]
    base = np.arange(1, params.max_base_channels + 1)[None, :, None]
    depot = np.arange(1, params.max_depot_channels + 1)[None, None, :]
    return (base <= systems + stock) & (depot <= systems + stock)


def _log_sums(
    params: FiniteFleetRepairChannelsInput, log_weights: dict[tuple[int, ...], np.ndarray]
) -> dict[tuple[int, ...], np.ndarray]:
    """For every design of the box, log of the sum over the network's states
    of weight(n_U) times the state's unnormalized probability, (3) with the
    x of `log_relative_utilizations`: Buzen's convolution of the three
    nodes' factors, first U with D, then the result with B, every sum
    computed from its terms' logarithms."""
    systems, stock = params.number_of_systems, params.max_stock_level
    n_max = systems + stock
    log_x = log_relative_utilizations(params)
    log_up = _log_factors(log_x["U"], systems, n_max)
    log_base = np.stack([_log_factors(log_x["B"], c, n_max) for c in range(1, params.max_base_channels + 1)])
    states = np.arange(n_max + 1)
    # at_t_n[t, n] = t - n, the units at the depot when n are up and t are at the two
    at_t_n = states[:, None] - states[None, :]
    # the units at U and D for each units at B and total M + y
    at_b_y = systems + np.arange(stock + 1)[None, :] - states[:, None]
    block = max(1, BLOCK_SIZE // ((n_max + 1) * (stock + 1)))
    sums = {name: np.empty((stock + 1, params.max_base_channels, params.max_depot_channels)) for name in log_weights}
    for depot_channels in range(1, params.max_depot_channels + 1):
        log_depot = np.append(_log_factors(log_x["D"], depot_channels, n_max), -np.inf)
        depot_terms = log_depot[np.where(at_t_n < 0, n_max + 1, at_t_n)]
        for name, log_weight in log_weights.items():
            log_up_depot = np.append(_logsumexp((log_up + log_weight)[None, :] + depot_terms, axis=1), -np.inf)
            hankel = log_up_depot[np.where(at_b_y < 0, n_max + 1, at_b_y)]
            for start in range(0, len(log_base), block):
                terms = log_base[start : start + block, :, None] + hankel[None, :, :]
                sums[name][:, start : start + block, depot_channels - 1] = _logsumexp(terms, axis=1).T
    return sums


def _decimal_sums(
    params: FiniteFleetRepairChannelsInput, weights: dict[tuple[int, ...], list[int]]
) -> dict[tuple[int, ...], np.ndarray]:
    """`_log_sums` in `DECIMAL_DIGITS`-digit decimal arithmetic, as the
    sums themselves rather than their logarithms (the range of `Decimal`
    holds them), with the source's x_B = 1."""
    systems, stock = params.number_of_systems, params.max_stock_level
    n_max = systems + stock
    shape = (stock + 1, params.max_base_channels, params.max_depot_channels)
    sums = {name: np.empty(shape, dtype=object) for name in weights}
    with localcontext(decimal_context()):
        alpha, beta = Decimal(params.share_to_base_repair), Decimal(params.share_base_repair_to_depot)
        base_time = Decimal(params.base_mean_repair_time)
        x_up = 1 / (Decimal(params.failure_rate) * alpha * base_time)
        x_depot = (1 - alpha + alpha * beta) * Decimal(params.depot_mean_repair_time) / (alpha * base_time)
        up = _decimal_factors(x_up, systems, n_max)
        bases = [_decimal_factors(Decimal(1), c, n_max) for c in range(1, params.max_base_channels + 1)]
        for depot_channels in range(1, params.max_depot_channels + 1):
            depot = _decimal_factors(x_depot, depot_channels, n_max)
            for name, weight in weights.items():
                weighted = [w * u if w else None for w, u in zip(weight, up, strict=True)]
                up_depot = [
                    sum((weighted[n] * depot[t - n] for n in range(t + 1) if weighted[n] is not None), Decimal(0))
                    for t in range(n_max + 1)
                ]
                for c, base in enumerate(bases):
                    for y in range(stock + 1):
                        total = systems + y
                        sums[name][y, c, depot_channels - 1] = sum(
                            (base[b] * up_depot[total - b] for b in range(total + 1)), Decimal(0)
                        )
    return sums


def expectations(
    params: FiniteFleetRepairChannelsInput, weights: Mapping[str, np.ndarray], *, raised_precision: bool = False
) -> dict[str, np.ndarray]:
    """E[weight(n_U)] under the steady-state distribution (3) of every design
    in the box, for each of `weights` (non-negative integers over n_U = 0..M
    + max_stock_level), shape (stock levels, base channels, depot channels);
    NaN for a design left out of the box (`_valid`). The normalizing
    constant G(N) is the sum of the states with n_U below M and those with
    n_U at least M, so the share of the latter is at most 1 as computed."""
    systems = params.number_of_systems
    states = np.arange(systems + params.max_stock_level + 1)
    # each distinct weight is summed once: P(n_U >= M) is also half of G
    distinct = {
        tuple(int(w) for w in weight): weight
        for weight in [(states < systems).astype(int), (states >= systems).astype(int), *weights.values()]
    }
    keys = {name: tuple(int(w) for w in weight) for name, weight in weights.items()}
    below, at_least = list(distinct)[:2]
    if raised_precision:
        sums = _decimal_sums(params, {key: list(key) for key in distinct})
        with localcontext(decimal_context()):
            total = sums[below] + sums[at_least]
            ratios = {name: (sums[key] / total).astype(float) for name, key in keys.items()}
    else:
        with np.errstate(divide="ignore"):
            log_sums = _log_sums(params, {key: np.log(np.asarray(key, dtype=float)) for key in distinct})
        log_total = np.logaddexp(log_sums[below], log_sums[at_least])
        ratios = {name: np.exp(log_sums[key] - log_total) for name, key in keys.items()}
    valid = _valid(params)
    return {name: np.where(valid, ratio, np.nan) for name, ratio in ratios.items()}


def _core_weights(params: FiniteFleetRepairChannelsInput) -> dict[str, np.ndarray]:
    systems = params.number_of_systems
    states = np.arange(systems + params.max_stock_level + 1)
    return {"expected_backorders": np.maximum(systems - states, 0), "prob_all_operating": (states >= systems).astype(int)}


def design_costs(params: FiniteFleetRepairChannelsInput) -> np.ndarray:
    """k_y y + k_B c_B + k_D c_D, the objective (1), for every design of the box."""
    stock = np.arange(params.max_stock_level + 1)[:, None, None]
    base = np.arange(1, params.max_base_channels + 1)[None, :, None]
    depot = np.arange(1, params.max_depot_channels + 1)[None, None, :]
    return params.unit_cost * stock + params.base_channel_cost * base + params.depot_channel_cost * depot


def design_table(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Every design (y, c_B, c_D) of the box with at most M + y channels at
    each workshop, one row each, in order of y, then c_B, then c_D: its cost,
    expected backorders E[(M - n_U)+] (systems waiting for an LRU),
    `availability` 1 - expected backorders / M (the expected share of the
    fleet operating) and `prob_all_operating` P(n_U >= M), the source's
    A1. `ValueError`, before anything is computed, if the input cannot be
    (`check_computable`)."""
    check_computable(params)
    values = expectations(params, _core_weights(params), raised_precision=raised_precision)
    valid = _valid(params)
    stock, base, depot = np.nonzero(valid)
    backorders = values["expected_backorders"][valid]
    return pd.DataFrame(
        {
            "item": params.item_name,
            "stock_level": stock,
            "base_channels": base + 1,
            "depot_channels": depot + 1,
            "cumulative_cost": design_costs(params)[valid].astype(float),
            "expected_backorders": backorders,
            "availability": 1 - backorders / params.number_of_systems,
            "prob_all_operating": values["prob_all_operating"][valid],
        }
    )


def efficient_designs(designs: pd.DataFrame) -> pd.DataFrame:
    """The designs no other design beats: every design whose expected
    backorders are below those of every design costing no more, in order of
    cost (index `design`, from 0). Of designs equal in cost and expected
    backorders, the one with the fewest spares, then base channels, is kept.

    Takes a table of designs (`design_table`'s columns), not the schema, so
    the same function runs on designs evaluated any other way."""
    order = np.lexsort(
        (
            designs["depot_channels"].to_numpy(),
            designs["base_channels"].to_numpy(),
            designs["stock_level"].to_numpy(),
            designs["expected_backorders"].to_numpy(dtype=float),
            designs["cumulative_cost"].to_numpy(dtype=float),
        )
    )
    ordered = designs.iloc[order]
    backorders = ordered["expected_backorders"].to_numpy(dtype=float)
    best_before = np.minimum.accumulate(np.concatenate([[np.inf], backorders[:-1]]))
    efficient = ordered[backorders < best_before].reset_index(drop=True)
    efficient.index.name = "design"
    return efficient


def analytic_efficient_designs(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`efficient_designs(design_table(params))`, at raised precision if asked."""
    return efficient_designs(design_table(params, raised_precision=raised_precision))


def cheapest_designs(
    params: FiniteFleetRepairChannelsInput,
    targets: list[float],
    *,
    systems_operating: int | None = None,
    also_required: Mapping[int, float] | None = None,
    raised_precision: bool = False,
) -> pd.DataFrame:
    """The source's problem (1)-(2) for several service levels at once, one
    row per target: the cheapest design of the box with P(at least
    `systems_operating` systems operating) >= target (M by default, the
    source's A1), and P(at least k operating) >= A for every k: A in
    `also_required` (Section 7's A2 is {ceil(0.9 M): 0.98}). The box is
    searched whole, so the result is the problem's optimum within it. Of
    designs equal in cost, the one most likely to have `systems_operating`
    operating is returned. Columns: the design, its cost, expected
    backorders and availability, and `prob_at_least_<k>_operating` for
    every k named."""
    systems = params.number_of_systems
    required = {systems if systems_operating is None else systems_operating: None} | dict(also_required or {})
    for k, level in required.items():
        if not 1 <= k <= systems:
            raise ValueError(f"systems operating {k} must be between 1 and number_of_systems ({systems})")
        if level is not None and not 0 < level <= 1:
            raise ValueError(f"required probability {level!r} must be in (0, 1]")
    if not targets:
        raise ValueError("provide at least one target")
    check_computable(params)
    states = np.arange(systems + params.max_stock_level + 1)
    columns = {k: f"prob_at_least_{k}_operating" for k in required}
    weights = {columns[k]: (states >= k).astype(int) for k in required} | {
        "expected_backorders": np.maximum(systems - states, 0)
    }
    values = expectations(params, weights, raised_precision=raised_precision)
    valid = _valid(params)
    costs = design_costs(params).astype(float)
    target_column = columns[next(iter(required))]
    records = []
    for target in targets:
        if not 0 < target <= 1:
            raise ValueError(f"target {target!r} must be in (0, 1]")
        feasible = valid.copy()
        for k, level in required.items():
            feasible &= values[columns[k]] >= (target if level is None else level)
        if not feasible.any():
            raise ValueError(f"no design within the bounds meets target {target!r}; raise the bounds")
        stock, base, depot = np.nonzero(feasible)
        best = np.lexsort((depot, base, stock, -values[target_column][feasible], costs[feasible]))[0]
        at = (stock[best], base[best], depot[best])
        backorders = float(values["expected_backorders"][at])
        records.append(
            {
                "target": target,
                "stock_level": int(stock[best]),
                "base_channels": int(base[best]) + 1,
                "depot_channels": int(depot[best]) + 1,
                "cumulative_cost": float(costs[at]),
                "expected_backorders": backorders,
                "availability": 1 - backorders / systems,
            }
            | {columns[k]: float(values[columns[k]][at]) for k in required}
        )
    return pd.DataFrame.from_records(records).set_index("target")


def basket_for_availability_targets(
    table: pd.DataFrame, number_of_systems: int, availability_targets: list[float]
) -> pd.DataFrame:
    """The cheapest efficient design reaching each availability target, one
    row per target. Reads the table's `availability` column, the expected
    share of the fleet operating, which already holds the fleet size:
    `number_of_systems` is only checked to be positive."""
    if number_of_systems <= 0:
        raise ValueError("number_of_systems must be positive")
    if not availability_targets:
        raise ValueError("provide at least one availability target")
    records = []
    for target in availability_targets:
        if not 0 < target < 1:
            raise ValueError(f"availability target {target!r} must be in (0, 1)")
        reaching = table[table["availability"] >= target]
        if reaching.empty:
            raise ValueError(f"no design within the bounds reaches an availability of {target!r}; raise the bounds")
        row = reaching.iloc[0]
        records.append(
            row.to_dict()
            | {"availability_target": target, "achieved_availability": row["availability"], "design": int(row.name)}
        )
    return pd.DataFrame.from_records(records).set_index("availability_target")


def table_rows(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> int:
    """The number of designs `design_table` holds, the most rows
    `analytic_efficient_designs` can have, known without computing them:
    the sum over y of min(max_base_channels, M + y) * min(max_depot_channels,
    M + y), in closed form."""
    systems, stock = params.number_of_systems, params.max_stock_level
    low, high = sorted((params.max_base_channels, params.max_depot_channels))

    def sum_of(power: int, first: int, last: int) -> int:
        # the sum of t**power for t = first..last, 0 if last < first
        if last < first:
            return 0
        totals = {
            1: lambda n: n * (n + 1) // 2,
            2: lambda n: n * (n + 1) * (2 * n + 1) // 6,
        }[power]
        return totals(last) - totals(first - 1)

    # t = M + y runs over M..M + stock; below `low` both workshops are capped by t
    last = systems + stock
    return (
        sum_of(2, systems, min(last, low - 1))
        + low * sum_of(1, max(systems, low), min(last, high - 1))
        + low * high * max(0, last - max(systems, high) + 1)
    )


# The work, in the unit of Model 1's `work`, of one term of the log-domain
# sums and of one decimal multiplication, and of each design and of a run
# however small, measured on one machine
LOG_TERM_WORK = 0.012
DECIMAL_TERM_WORK = 0.2
DESIGN_WORK = 0.5
RUN_WORK = 2000.0


def sum_terms(params: FiniteFleetRepairChannelsInput) -> float:
    """At most how many terms `_log_sums` adds for `design_table`: for each
    number of depot channels and each of its three distinct weights (the
    two halves of G, and the backorders), the convolution of U with D over
    every pair of totals, and for each number of base channels a sum over
    n_B for every stock level."""
    n = as_work(params.number_of_systems + params.max_stock_level + 1)
    depot, base, stock = (as_work(v) for v in (params.max_depot_channels, params.max_base_channels, params.max_stock_level + 1))
    return finite_or_inf(3 * depot * (n * n + base * n * stock))


def work(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_designs(params,
    raised_precision=raised_precision)` takes, known without running it:
    `sum_terms` at `LOG_TERM_WORK`, or at `DECIMAL_TERM_WORK` at raised
    precision, and `DESIGN_WORK` per design of the box."""
    per_term = DECIMAL_TERM_WORK if raised_precision else LOG_TERM_WORK
    designs = as_work(table_rows(params))
    return finite_or_inf(RUN_WORK + per_term * sum_terms(params) + DESIGN_WORK * designs)


def precompute(raw: object, params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: the raw
    input's paths and defaults, the source's x, the designs left out and
    the arithmetic. `ValueError` if it cannot be computed at all
    (`check_computable`)."""
    check_computable(params)
    checks = raw.precompute_checks() if hasattr(raw, "precompute_checks") else []
    log_x = log_relative_utilizations(params)
    shown = ", ".join(f"x_{node} = {math.exp(value):.6g}" if value < 700 else f"log x_{node} = {value:.6g}" for node, value in log_x.items())
    checks.append(
        Check(
            "precompute",
            params.item_name,
            f"The source's solution of its traffic equations (6), with x_B = 1: {shown}.",
            "These weigh the states of the network in its product form (3).",
            "info",
        )
    )
    systems = params.number_of_systems
    if max(params.max_base_channels, params.max_depot_channels) > systems:
        checks.append(
            Check(
                "precompute",
                params.item_name,
                f"A workshop's channels may exceed number_of_systems + stock level ({systems} + y), the most LRUs "
                "that can ever be in repair at once.",
                "Such designs are left out: the extra channels are never busy, so the design with "
                f"{systems} + y channels there has the same distribution at a lower cost (the source's bound, p. 14).",
                "info",
            )
        )
    if log_x["D"] == -math.inf:
        checks.append(
            Check(
                "precompute",
                params.item_name,
                "Every failed LRU is repaired at the base (share_to_base_repair 1, share_base_repair_to_depot 0): "
                "none reaches the depot.",
                "The depot's channels change nothing, so every efficient design has one.",
                "info",
            )
        )
    if raised_precision:
        arithmetic = Check(
            "precompute",
            params.item_name,
            "Raised precision was requested.",
            f"Buzen's convolution is computed in {DECIMAL_DIGITS}-digit decimal arithmetic, whose range holds every "
            "term, and its results rounded to doubles.",
            "info",
        )
    else:
        arithmetic = Check(
            "precompute",
            params.item_name,
            "No raised precision was requested.",
            "Buzen's convolution is computed in double precision with every term carried as its logarithm, so no "
            "term over- or underflows whatever the fleet size.",
            "info",
        )
    return [*checks, arithmetic]


def postcheck(
    params: FiniteFleetRepairChannelsInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    outside their valid range, with what would remove them."""
    findings = out_of_range(
        table,
        {
            "expected_backorders": (0.0, float(params.number_of_systems)),
            "availability": (0.0, 1.0),
            "prob_all_operating": (0.0, 1.0),
        },
    )
    if not findings:
        return [Check("postcheck", params.item_name, "Every value is within its valid range.", "", "info")]
    if raised_precision:
        decision = f"These lie below what {DECIMAL_DIGITS}-digit arithmetic resolves; read them as their bound."
        return [Check("postcheck", params.item_name, finding, decision, "warning") for finding in findings]
    decision = (
        "This is rounding residue of double-precision arithmetic where the true value is close to its bound. "
        f"Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
    )
    return [Check("postcheck", params.item_name, finding, decision, "warning", True) for finding in findings]
