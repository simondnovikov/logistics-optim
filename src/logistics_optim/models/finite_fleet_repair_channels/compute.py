"""Model 7: the closed queueing network of a finite fleet, its spares and
the repair channels at the base and the depot; the efficient designs and
the source's cheapest design for a service level.

Reference: Gross, Miller & Soland (1981), Sections 4-7, problem (1)-(2)
and equations (3)-(6).
"""

from __future__ import annotations

import math
import sys
from collections.abc import Mapping
from decimal import Decimal, localcontext
from functools import lru_cache

import numpy as np
import pandas as pd

from ...availability import single_lru_availability
from ...checks import Check, out_of_range
from ...pipeline_start import ItemStart, PipelineStart, start_checks, starting_stocks
from ...poisson import decimal_log_integers
from ...precision import DECIMAL_DIGITS, decimal_context
from ..single_base_single_lru.compute import (
    as_work,
    finite_or_inf,
)
from .schema import FiniteFleetRepairChannelsInput

# the most doubles in one block of the log-domain sums: a large box is summed
# block by block, so that memory grows with M + y, not with its square
BLOCK_SIZE = 1_000_000

# the most of the base's 50-digit factors kept from one number of depot channels
# to the next, about 10 MB; a wider box exponentiates them again for each
KEPT_FACTORS = 100_000


def box(params: FiniteFleetRepairChannelsInput) -> tuple[int, int, int]:
    """The bounds searched: max_stock_level, and each workshop's channel
    bound at most M + max_stock_level, beyond which every design is left
    out (`_valid`)."""
    ceiling = params.number_of_systems + params.max_stock_level
    return params.max_stock_level, min(params.max_base_channels, ceiling), min(params.max_depot_channels, ceiling)


def pipeline_mean(params: FiniteFleetRepairChannelsInput) -> float:
    """The mean number of LRUs in repair at both workshops with every system
    operating and a channel free for every LRU: `repair_loads` added up."""
    failures = params.failure_rate * as_work(params.number_of_systems)
    alpha, beta = params.share_to_base_repair, params.share_base_repair_to_depot
    at_base = failures * alpha * params.base_mean_repair_time
    return at_base + failures * (1 - alpha + alpha * beta) * params.depot_mean_repair_time


def pipeline_start(params: FiniteFleetRepairChannelsInput) -> PipelineStart:
    """Where the designs start (`logistics_optim.pipeline_start`): the least
    spares of one, from `pipeline_mean`. Channels start at 1 whatever it is."""
    name = params.item_name
    return starting_stocks(
        [
            ItemStart(
                name,
                on=params.start_at_pipeline_mean,
                means={name: pipeline_mean(params)},
                unit_costs={name: params.unit_cost},
                max_stock_level=params.max_stock_level,
            )
        ]
    )


def _least_spares(params: FiniteFleetRepairChannelsInput) -> int:
    return pipeline_start(params).stocks[params.item_name][params.item_name]


# numpy refuses an array from a little below sys.maxsize bytes ("array is too
# big"); half of that is far beyond what any machine maps
ARRAY_BYTES_LIMIT = sys.maxsize // 2


def _count(n: int) -> str:
    return f"{n:.3g}" if n <= sys.float_info.max else f"over {sys.float_info.max:.3g}"


def check_computable(params: FiniteFleetRepairChannelsInput) -> None:
    """`ValueError` if the arrays of this input's box cannot exist: more
    than `ARRAY_BYTES_LIMIT` bytes (8 a value), near which numpy refuses them
    without naming the item. A box within that but beyond the machine's
    memory raises `MemoryError` instead; check `table_rows` first."""
    systems = params.number_of_systems
    if (systems + 1) * 8 > ARRAY_BYTES_LIMIT:
        raise ValueError(
            f"{params.item_name}: number_of_systems ({_count(systems)}) is more than an array of the "
            "network's states can hold"
        )
    stock, base, depot = box(params)
    too_large = []
    if (systems + stock + 1) * 8 > ARRAY_BYTES_LIMIT:
        too_large.append(
            f"the network's {_count(systems + stock + 1)} states (number_of_systems + max_stock_level + 1)"
        )
    if (stock + 1) * base * depot * 8 > ARRAY_BYTES_LIMIT:
        too_large.append(
            f"the box's {_count((stock + 1) * base * depot)} designs (max_stock_level + 1 times its base and "
            "depot channel bounds, each at most number_of_systems + max_stock_level)"
        )
    if too_large:
        raise ValueError(
            f"{params.item_name}: {' and '.join(too_large)} are more than an array can hold; give lower bounds "
            "of the design (max_stock_level, max_base_channels, max_depot_channels)"
        )


def log_relative_utilizations(params: FiniteFleetRepairChannelsInput) -> dict[str, float]:
    """The logarithms of x_U, x_B, x_D, a solution of the traffic equations
    (6), taken from the logarithms of the inputs so that no ratio over- or
    underflows; `-inf` for an x of 0. With LRUs going to the base, the
    source's solution with x_B = 1 (p. 10). With none (share_to_base_repair
    0) (6) forces x_B = 0, so x_B = 1 cannot be taken; x_U = 1 / mu_U, x_D =
    1 / mu_D is used instead, as the source's x_B = 1 is an arbitrary
    normalization of a solution that the probabilities (3) do not depend on."""
    if params.share_to_base_repair == 0:
        return {"U": -math.log(params.failure_rate), "B": -math.inf, "D": math.log(params.depot_mean_repair_time)}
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


def _log_factorials(n_max: int) -> np.ndarray:
    return np.array([math.lgamma(k + 1) for k in range(n_max + 1)])


def _log_factors(log_x: float, channels: int, log_factorial: np.ndarray) -> np.ndarray:
    """log(x^n / A(n)) for n = 0..n_max, A from equation (5), given log(n!)
    for n = 0..n_max."""
    n = np.arange(len(log_factorial))
    log_a = np.where(n < channels, log_factorial, math.lgamma(channels + 1) + (n - channels) * math.log(channels))
    with np.errstate(invalid="ignore"):
        powers = np.where(n == 0, 0.0, n * log_x)
    return powers - log_a


def _log_base_factors(log_x: float, first: int, last: int, log_factorial: np.ndarray) -> np.ndarray:
    """`_log_factors` for every number of channels from `first` to `last`
    at once, one row each: the same values in a few array operations."""
    channels = np.arange(first, last + 1)[:, None]
    n = np.arange(len(log_factorial))[None, :]
    log_channels = np.array([math.log(c) for c in range(first, last + 1)])[:, None]
    log_a = np.where(n < channels, log_factorial[n], log_factorial[channels] + (n - channels) * log_channels)
    with np.errstate(invalid="ignore"):
        powers = np.where(n == 0, 0.0, n * log_x)
    return powers - log_a


def _decimal_log_factors(x: Decimal, channels: int, log_integers: list[Decimal]) -> list[Decimal]:
    """log(x^n / A(n)) for n = 0..n_max, A from equation (5), given log(n)
    for n = 0..n_max (`decimal_log_integers`): A(n) / A(n - 1) is n up to
    the number of channels and the number of channels above. Minus infinity
    past n = 0 for an x of 0."""
    log_x = x.ln() if x else Decimal("-Infinity")
    log_factors = [Decimal(0)]
    for n in range(1, len(log_integers)):
        log_factors.append(log_factors[-1] + log_x - log_integers[min(n, channels)])
    return log_factors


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
    stock_max, base_max, depot_max = box(params)
    stock = np.arange(stock_max + 1)[:, None, None]
    base = np.arange(1, base_max + 1)[None, :, None]
    depot = np.arange(1, depot_max + 1)[None, None, :]
    return (base <= systems + stock) & (depot <= systems + stock)


def _log_sums(
    params: FiniteFleetRepairChannelsInput, log_weights: dict[tuple[int, ...], np.ndarray]
) -> dict[tuple[int, ...], np.ndarray]:
    """For every design of the box, log of the sum over the network's states
    of weight(n_U) times the state's unnormalized probability, (3) with the
    x of `log_relative_utilizations`: Buzen's convolution of the three
    nodes' factors, first U with D, then the result with B, every sum
    computed from its terms' logarithms, in blocks of at most `BLOCK_SIZE`
    terms: the factors themselves leave the range of a double at large
    fleets."""
    systems = params.number_of_systems
    stock, base_channels, depot_channels = box(params)
    n_max = systems + stock
    log_x = log_relative_utilizations(params)
    log_factorial = _log_factorials(n_max)
    log_up = _log_factors(log_x["U"], systems, log_factorial)
    states = np.arange(n_max + 1)
    rows = max(1, BLOCK_SIZE // (n_max + 1))
    sums = {key: np.empty((stock + 1, base_channels, depot_channels)) for key in log_weights}
    for depot_channel in range(1, depot_channels + 1):
        log_depot = np.append(_log_factors(log_x["D"], depot_channel, log_factorial), -np.inf)
        # U with D: for t at the two together, the sum over n at U, with t - n at D
        up_depot = {key: np.full(n_max + 2, -np.inf) for key in log_weights}
        for first in range(0, n_max + 1, rows):
            last = min(first + rows, n_max + 1)
            at_depot = states[first:last, None] - states[None, :]
            depot_terms = log_depot[np.where(at_depot < 0, n_max + 1, at_depot)]
            for key, log_weight in log_weights.items():
                up_depot[key][first:last] = _logsumexp((log_up + log_weight)[None, :] + depot_terms, axis=1)
        # then with B: for M + y in all, the sum over n_B at B, with the rest at U and D
        for first in range(0, stock + 1, rows):
            last = min(first + rows, stock + 1)
            at_up_depot = systems + np.arange(first, last)[None, :] - states[:, None]
            index = np.where(at_up_depot < 0, n_max + 1, at_up_depot)
            per_block = max(1, BLOCK_SIZE // ((n_max + 1) * (last - first)))
            for low in range(0, base_channels, per_block):
                high = min(low + per_block, base_channels)
                log_base = _log_base_factors(log_x["B"], low + 1, high, log_factorial)
                for key in log_weights:
                    terms = log_base[:, :, None] + up_depot[key][index][None, :, :]
                    sums[key][first:last, low:high, depot_channel - 1] = _logsumexp(terms, axis=1).T
    return sums


def _decimal_sums(
    params: FiniteFleetRepairChannelsInput, weights: dict[tuple[int, ...], list[int]]
) -> dict[tuple[int, ...], np.ndarray]:
    """`_log_sums` in `DECIMAL_DIGITS`-digit decimal arithmetic, as the
    sums themselves rather than their logarithms, with the x of
    `log_relative_utilizations`: each node's factors are carried as
    logarithms and exponentiated once each, as they enter the sums, whose
    terms are products of them (the range of `Decimal` holds them). An
    exponential costs some 80 products, so one per term would take some 50
    times as long, for the same digits."""
    systems = params.number_of_systems
    stock, base_channels, depot_channels = box(params)
    n_max = systems + stock
    sums = {name: np.empty((stock + 1, base_channels, depot_channels), dtype=object) for name in weights}
    with localcontext(decimal_context()):
        alpha, beta = Decimal(params.share_to_base_repair), Decimal(params.share_base_repair_to_depot)
        base_time, depot_time = Decimal(params.base_mean_repair_time), Decimal(params.depot_mean_repair_time)
        if alpha:
            x_up, x_base = 1 / (Decimal(params.failure_rate) * alpha * base_time), Decimal(1)
            x_depot = (1 - alpha + alpha * beta) * depot_time / (alpha * base_time)
        else:
            x_up, x_base, x_depot = 1 / Decimal(params.failure_rate), Decimal(0), depot_time
        log_integers = decimal_log_integers(n_max + 1)

        def factors(x: Decimal, channels: int) -> list[Decimal]:
            return [log.exp() for log in _decimal_log_factors(x, channels, log_integers)]

        base_factors = factors
        if base_channels * (n_max + 1) <= KEPT_FACTORS:
            base_factors = lru_cache(maxsize=None)(factors)
        up = factors(x_up, systems)
        for depot_channel in range(1, depot_channels + 1):
            depot = factors(x_depot, depot_channel)
            up_depots = {}
            for name, weight in weights.items():
                weighted = [w * u if w else None for w, u in zip(weight, up, strict=True)]
                up_depots[name] = [
                    sum((weighted[n] * depot[t - n] for n in range(t + 1) if weighted[n] is not None), Decimal(0))
                    for t in range(n_max + 1)
                ]
            for c in range(base_channels):
                base = base_factors(x_base, c + 1)
                for name, up_depot in up_depots.items():
                    for y in range(stock + 1):
                        total = systems + y
                        sums[name][y, c, depot_channel - 1] = sum(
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
    n_U at least M, so the share of the latter is at most 1 as computed.
    `ValueError` if the box cannot be held (`check_computable`)."""
    check_computable(params)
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
    stock_max, base_max, depot_max = box(params)
    stock = np.arange(stock_max + 1)[:, None, None]
    base = np.arange(1, base_max + 1)[None, :, None]
    depot = np.arange(1, depot_max + 1)[None, None, :]
    return params.unit_cost * stock + params.base_channel_cost * base + params.depot_channel_cost * depot


def design_table(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """Every design (y, c_B, c_D) of the box with at most M + y channels at
    each workshop, one row each, in order of y, then c_B, then c_D: its cost,
    expected backorders E[(M - n_U)+] (systems waiting for an LRU),
    `availability` 1 - expected backorders / M (the expected share of the
    fleet operating) and `prob_all_operating` P(n_U >= M), the source's
    A1."""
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
            "availability": single_lru_availability(pd.Series(backorders), params.number_of_systems).to_numpy(),
            "prob_all_operating": values["prob_all_operating"][valid],
        }
    )


def efficient_designs(designs: pd.DataFrame) -> pd.DataFrame:
    """The designs no other design beats: every design whose expected
    backorders are below those of every design costing no more, in order of
    cost (index `design`, from 0). Of designs equal in cost and expected
    backorders, the one with the fewest spares, then base channels, is kept.
    A design whose expected backorders are NaN is kept too, and beats no
    other, so that a failed computation shows in the table (`postcheck`).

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
    # fmin skips NaN, where minimum would carry it on and drop every costlier design
    best_before = np.fmin.accumulate(np.concatenate([[np.inf], backorders[:-1]]))
    efficient = ordered[(backorders < best_before) | np.isnan(backorders)].reset_index(drop=True)
    efficient.index.name = "design"
    return efficient


def analytic_efficient_designs(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> pd.DataFrame:
    """`efficient_designs(design_table(params))`, at raised precision if
    asked, and with `start_at_pipeline_mean` of the designs with at least
    `pipeline_start`'s spares."""
    designs = design_table(params, raised_precision=raised_precision)
    least = _least_spares(params)
    return efficient_designs(designs[designs["stock_level"] >= least] if least else designs)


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
    `also_required` ({ceil(0.9 M): 0.98} asks for 90% of the fleet operating
    with probability 0.98), every k other than `systems_operating`. The box is
    searched whole, so the result is the problem's optimum within it. Of
    designs equal in cost, the one most likely to have `systems_operating`
    operating is returned. Columns: the design, its cost, expected
    backorders and availability, and `prob_at_least_<k>_operating` for
    every k named."""
    check_computable(params)
    systems = params.number_of_systems
    operating = systems if systems_operating is None else systems_operating
    also_required = dict(also_required or {})
    if operating in also_required:
        raise ValueError(
            f"also_required names {operating} systems operating, which the targets already require; "
            "give that requirement as a target"
        )
    required = {operating: None} | also_required
    for k, level in required.items():
        if not 1 <= k <= systems:
            raise ValueError(f"systems operating {k} must be between 1 and number_of_systems ({systems})")
        if level is not None and not 0 < level <= 1:
            raise ValueError(f"required probability {level!r} must be in (0, 1]")
    if not targets:
        raise ValueError("provide at least one target")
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


def basket_for_availability_targets(table: pd.DataFrame, availability_targets: list[float]) -> pd.DataFrame:
    """The cheapest efficient design reaching each availability target, one
    row per target, from the table's `availability` column, the expected
    share of the fleet operating."""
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
    """The number of designs `design_table` holds, from `pipeline_start`'s
    spares on, the most rows
    `analytic_efficient_designs` can have, known without computing them:
    the sum over y of min(max_base_channels, M + y) * min(max_depot_channels,
    M + y), in closed form."""
    return _designs(params, _least_spares(params))


def _designs(params: FiniteFleetRepairChannelsInput, least: int) -> int:
    """The designs of the box with at least `least` spares."""
    first = params.number_of_systems + least
    stock, *channels = box(params)
    low, high = sorted(channels)

    def sum_of(power: int, first: int, last: int) -> int:
        # the sum of t**power for t = first..last, 0 if last < first
        if last < first:
            return 0
        totals = {
            1: lambda n: n * (n + 1) // 2,
            2: lambda n: n * (n + 1) * (2 * n + 1) // 6,
        }[power]
        return totals(last) - totals(first - 1)

    # t = M + y runs over first..M + stock; below `low` both workshops are capped by t
    last = params.number_of_systems + stock
    return (
        sum_of(2, first, min(last, low - 1))
        + low * sum_of(1, max(first, low), min(last, high - 1))
        + low * high * max(0, last - max(first, high) + 1)
    )


# The work, in the unit of Model 1's `work`, of one term of the log-domain
# sums and of one decimal multiplication, and of each design and of a run
# however small, measured on one machine
LOG_TERM_WORK = 0.012
DECIMAL_TERM_WORK = 0.2
# one factor at raised precision: its logarithm and its exponential
DECIMAL_FACTOR_WORK = 6.0
DESIGN_WORK = 0.5
# each number of depot channels, and each pair of numbers of base and depot
# channels, costs a few array operations, however few its terms
DEPOT_CHANNEL_WORK = 160.0
CHANNEL_PAIR_WORK = 12.0
RUN_WORK = 2000.0


def sum_terms(params: FiniteFleetRepairChannelsInput) -> float:
    """At most how many terms `_log_sums` adds for `design_table`: for each
    number of depot channels and each of its three distinct weights (the
    two halves of G, and the backorders), the convolution of U with D over
    every pair of totals, and for each number of base channels a sum over
    n_B for every stock level."""
    stock_max, base_max, depot_max = box(params)
    n = as_work(params.number_of_systems + stock_max + 1)
    depot, base, stock = (as_work(v) for v in (depot_max, base_max, stock_max + 1))
    return finite_or_inf(3 * depot * (n * n + base * n * stock))


def decimal_factors(params: FiniteFleetRepairChannelsInput) -> float:
    """How many factors `_decimal_sums` exponentiates: M + y max + 1 for U,
    for each number of depot channels, and for each number of base
    channels, once or, beyond `KEPT_FACTORS`, for each number of depot
    channels."""
    stock_max, base_max, depot_max = box(params)
    n = as_work(params.number_of_systems + stock_max + 1)
    base, depot = as_work(base_max), as_work(depot_max)
    return finite_or_inf(n * (1 + depot + base * (1 if base * n <= KEPT_FACTORS else depot)))


def work(params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> float:
    """An upper bound, up to the constants measured for it, on the
    elementary steps `analytic_efficient_designs(params,
    raised_precision=raised_precision)` takes, known without running it:
    `sum_terms` at `LOG_TERM_WORK`, or at raised precision at
    `DECIMAL_TERM_WORK` with `decimal_factors` at `DECIMAL_FACTOR_WORK`,
    `DESIGN_WORK` per design of the box, `DEPOT_CHANNEL_WORK`
    per number of depot channels and `CHANNEL_PAIR_WORK` per pair of
    numbers of base and depot channels."""
    if raised_precision:
        sums = DECIMAL_TERM_WORK * sum_terms(params) + DECIMAL_FACTOR_WORK * decimal_factors(params)
    else:
        sums = LOG_TERM_WORK * sum_terms(params)
    # the whole box is computed, whatever spares the table starts from
    designs = as_work(_designs(params, 0))
    _, base_max, depot_max = box(params)
    pairs = as_work(base_max) * as_work(depot_max)
    return finite_or_inf(
        RUN_WORK
        + sums
        + DESIGN_WORK * designs
        + DEPOT_CHANNEL_WORK * as_work(depot_max)
        + CHANNEL_PAIR_WORK * pairs
    )


def precompute(raw: object, params: FiniteFleetRepairChannelsInput, *, raised_precision: bool = False) -> list[Check]:
    """How this input's table will be computed, as a record: the raw
    input's paths and defaults, the start at the pipeline's mean
    (`start_checks`), the x weighing the states, the designs left
    out and the arithmetic. `ValueError` if the box cannot be held
    (`check_computable`); every other input can be computed."""
    check_computable(params)
    checks = raw.precompute_checks() if hasattr(raw, "precompute_checks") else []
    checks += start_checks(pipeline_start(params), params.item_name)
    log_x = log_relative_utilizations(params)

    def shown(node: str, value: float) -> str:
        if value == -math.inf:
            return f"x_{node} = 0"
        return f"x_{node} = {math.exp(value):.6g}" if abs(value) < 700 else f"log x_{node} = {value:.6g}"

    values = ", ".join(shown(node, value) for node, value in log_x.items())
    if params.share_to_base_repair == 0:
        checks.append(
            Check(
                "precompute",
                params.item_name,
                "No failed LRU goes to the base (share_to_base_repair 0), so the traffic equations (6) give x_B = 0 "
                f"and the source's normalization x_B = 1 cannot be taken. Another solution of (6) is: {values}.",
                "The probabilities (3) do not depend on which solution weighs the states. The base's channels "
                "change nothing, so every efficient design has one.",
                "info",
            )
        )
    else:
        checks.append(
            Check(
                "precompute",
                params.item_name,
                f"The source's solution of its traffic equations (6), with x_B = 1: {values}.",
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
                "Such designs are left out, and bounds above "
                f"{systems + params.max_stock_level} (number_of_systems + max_stock_level) are lowered to it: the "
                f"extra channels are never busy, so the design with {systems} + y channels there has the same "
                "distribution at a lower cost (the source's bound, p. 14).",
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


# how far P(every system operating) may exceed availability by rounding alone
ROUNDING_TOLERANCE = 1e-12


def postcheck(
    params: FiniteFleetRepairChannelsInput, table: pd.DataFrame, *, raised_precision: bool = False
) -> list[Check]:
    """What the computed table shows that its reader has to know: values
    that are missing (NaN), outside their valid range, or a probability of
    every system operating above the availability (the share operating is
    at least that probability), with what would remove them."""
    columns = {
        "expected_backorders": (0.0, float(params.number_of_systems)),
        "availability": (0.0, 1.0),
        "prob_all_operating": (0.0, 1.0),
    }
    findings = [
        f"{column} is NaN in {int(missing.sum())} of {len(table)} rows, the first at "
        f"{table.index.name or 'row'} {missing.idxmax()}."
        for column in columns
        if (missing := table[column].isna()).any()
    ]
    rounding = out_of_range(table, columns)
    above = table["prob_all_operating"] > table["availability"] + ROUNDING_TOLERANCE
    exceeding = []
    if above.any():
        finding = (
            f"prob_all_operating is above availability by more than {ROUNDING_TOLERANCE:g} in {int(above.sum())} of "
            f"{len(table)} rows, the first at {table.index.name or 'row'} {above.idxmax()}."
        )
        (exceeding if raised_precision else rounding).append(finding)
    checks = [
        Check(
            "postcheck",
            params.item_name,
            finding,
            "These rows hold no result; the computation failed for them. Report the input.",
            "warning",
        )
        for finding in findings
    ]
    checks += [
        Check(
            "postcheck",
            params.item_name,
            finding,
            f"The share of systems operating is at least this probability, and {DECIMAL_DIGITS}-digit arithmetic "
            "resolves the difference; the computation failed for these rows. Report the input.",
            "warning",
        )
        for finding in exceeding
    ]
    if raised_precision:
        decision = f"These lie below what {DECIMAL_DIGITS}-digit arithmetic resolves; read them as their bound."
        checks += [Check("postcheck", params.item_name, finding, decision, "warning") for finding in rounding]
    else:
        decision = (
            "This is rounding residue of double-precision arithmetic where the true value is close to its bound. "
            f"Computing this model at raised precision ({DECIMAL_DIGITS} digits) removes it."
        )
        checks += [Check("postcheck", params.item_name, finding, decision, "warning", True) for finding in rounding]
    return checks or [Check("postcheck", params.item_name, "Every value is within its valid range.", "", "info")]
