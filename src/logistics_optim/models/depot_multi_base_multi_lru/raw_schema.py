"""Organization-facing input for Model 10, and its resolution into the
model-ready `DepotMultiBaseMultiLRUInput`.

Five sheets: `items` (one row per LRU: name, price, repair time, its
reliability figures and its stock at the depot), `bases` (one row per base:
its fleet and its operating hours), `demand_rates` (optional: one row per LRU and
base whose demand rate is known), `base_stocks` (optional: one row per LRU
and base that holds spares of it) and `settings` (transit times, cost cap, approximation, fleet
size). Each time carries its own unit; `resolve()` converts them all via
`logistics_optim.units`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, ClassVar, Protocol

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from logistics_optim.checks import Check
from logistics_optim.input_paths import complete_paths, demand_rate_path_checks
from logistics_optim.names import (
    above_horizon,
    default_cost_cap,
    refuse_repeated,
    refuse_reserved,
)
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.precision import rounded_sum
from logistics_optim.units import TimeUnit, days

from ..depot_multi_base_single_lru.schema import (
    DEPOT,
    DEPOT_TURNAROUND_DESCRIPTION,
    TRANSIT_TO_BASE_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
    Approximation,
)
from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import (
    DEMAND_RATE_FIELDS,
    MTBR_CALENDAR_TIME_DESCRIPTION,
    MTBR_HOURS_DESCRIPTION,
    REMOVALS_PER_1000_HOURS_DESCRIPTION,
    SingleBaseSingleLRURawInput,
    demand_rate_from_path,
)
from ..single_base_single_lru.schema import REMOVALS_COUNTED
from .schema import (
    DepotMultiBaseMultiLRUInput,
    shared_column_message,
    shared_stock_columns,
)

_FLEET = "bases.number_of_systems"
_OPERATING_HOURS = "bases.operating_hours_per_system"


class ItemRawInput(BaseModel):
    """One LRU, as a row of the `items` sheet. Its demand rate at every
    base comes from one of `INPUT_PATHS`, the first that is complete: a
    `demand_rates` row for every base, or one of its own reliability figures
    with the columns of `bases`. A row alone cannot tell; the whole input
    is checked by `DepotMultiBaseMultiLRURawInput`."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "demand_rate": {
            "direct": ("demand_rates.demand_rate",),
            "derived": ("mtbr_hours", _OPERATING_HOURS, _FLEET),
            "calendar": ("mtbr_calendar_time", _FLEET),
            "removal_rate": ("removals_per_1000_hours", _OPERATING_HOURS, _FLEET),
        }
    }

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare, the same at the depot and every base.")
    repair_turnaround_time: float = Field(
        gt=0, description=f"{DEPOT_TURNAROUND_DESCRIPTION} In repair_turnaround_time_unit."
    )
    repair_turnaround_time_unit: TimeUnit = Field(default="day", description="Time unit of repair_turnaround_time.")
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    mtbr_hours: float | None = Field(default=None, gt=0, description=MTBR_HOURS_DESCRIPTION)
    mtbr_calendar_time: float | None = Field(default=None, gt=0, description=MTBR_CALENDAR_TIME_DESCRIPTION)
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description=REMOVALS_PER_1000_HOURS_DESCRIPTION
    )
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description=(
            "The most spares of this LRU to consider, at the depot and the bases together; if omitted, enough to "
            "cover its pipelines with a wide margin, on top of its existing quantity."
        ),
    )
    depot_existing_quantity: int = Field(
        default=0,
        ge=0,
        description=(
            "Spares of this LRU already owned at the depot; the list starts from them, and those of the base_stocks "
            "sheet, and buys more."
        ),
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)


class BaseRawInput(BaseModel):
    """One base, as a row of the `bases` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    base_name: str = Field(description="Label for this base, used in output tables and plots.")
    number_of_systems: int | None = Field(default=None, gt=0, description="Systems operating from this base.")
    operating_hours_per_system: float | None = Field(
        default=None, gt=0, description="Operating hours per system per operating_hours_time_unit."
    )
    operating_hours_time_unit: TimeUnit = Field(default="day", description="Time unit of operating_hours_per_system.")


class DemandRateRawInput(BaseModel):
    """The known demand rate of one LRU at one base, as a row of the
    `demand_rates` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="The LRU, as on the items sheet.")
    base_name: str = Field(description="The base, as on the bases sheet.")
    demand_rate: float = Field(
        gt=0,
        description=(
            "Removals of this LRU at this base per demand_rate_time_unit, all installed units together. Used when the LRU "
            f"has a row for every base. {REMOVALS_COUNTED}"
        ),
    )
    demand_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of demand_rate.")


class BaseStockRawInput(BaseModel):
    """The spares of one LRU held at one base, as a row of the
    `base_stocks` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="The LRU, as on the items sheet.")
    base_name: str = Field(description="The base, as on the bases sheet.")
    existing_quantity: int = Field(
        default=0,
        ge=0,
        description=(
            "Spares of this LRU already owned at this base; the list starts from them and buys more. An LRU and base "
            "without a row hold none."
        ),
    )


# an LRU's `demand_rates` rows by base
DemandRates = dict[str, DemandRateRawInput]


def demand_rate_at(item: ItemRawInput, base: BaseRawInput, demand_rates: DemandRates, path: str) -> float:
    """The LRU's demand rate per day at one base, from one complete path, by
    Model 1's formula for it (`demand_rate_from_path`)."""
    columns: dict[str, Any] = {}
    for row in (item, base, demand_rates.get(base.base_name)):
        if row is not None:
            columns |= row.model_dump(include=set(DEMAND_RATE_FIELDS))
    # its repair time and price are placeholders, not used
    model_1 = SingleBaseSingleLRURawInput(
        **columns, repair_turnaround_time=1.0, unit_price=1.0, item_name=f"{item.item_name} at {base.base_name}"
    )
    return demand_rate_from_path(model_1, path)


class DepotMultiBaseMultiLRURawInput(BaseModel):
    """Raw organization input for Model 10."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=2)
    bases: list[BaseRawInput] = Field(min_length=1)
    demand_rates: list[DemandRateRawInput] = Field(default_factory=list)
    base_stocks: list[BaseStockRawInput] = Field(default_factory=list)
    transit_time_base_to_depot: float = Field(
        ge=0, description=f"{TRANSIT_TO_DEPOT_DESCRIPTION} In its _unit."
    )
    transit_time_base_to_depot_unit: TimeUnit = Field(
        default="day", description="Time unit of transit_time_base_to_depot."
    )
    transit_time_depot_to_base: float = Field(
        ge=0, description=f"{TRANSIT_TO_BASE_DESCRIPTION} In its _unit."
    )
    transit_time_depot_to_base_unit: TimeUnit = Field(
        default="day", description="Time unit of transit_time_depot_to_base."
    )
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description=(
            "C^max, for what is bought; if omitted, the cost of buying every LRU from its existing quantity up to its "
            "max_stock_level."
        ),
    )
    approximation: Approximation = Field(
        default="vari-metric",
        description="vari-metric (negative binomial base pipelines when the depot holds stock) or metric (Poisson).",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size across all bases, for availability targets; if omitted, the bases' added up.",
    )

    @field_validator("approximation", mode="before")
    @classmethod
    def _approximation_in_any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("items")
    @classmethod
    def _item_names(cls, items: list[ItemRawInput]) -> list[ItemRawInput]:
        refuse_repeated([item.item_name for item in items], "item_name", "items")
        return items

    @field_validator("bases")
    @classmethod
    def _base_names(cls, bases: list[BaseRawInput]) -> list[BaseRawInput]:
        names = [base.base_name for base in bases]
        refuse_repeated(names, "base_name", "bases")
        refuse_reserved(names, "base_name", "base", {DEPOT: "depot"})
        return bases

    @model_validator(mode="after")
    def _sheets_agree(self) -> DepotMultiBaseMultiLRURawInput:
        errors = [
            *self._shared_columns(),
            *demand_rate_errors(self),
            *pathless_errors(self),
            *base_stock_errors(self),
            *self._above_horizon(),
        ]
        if errors:
            # pydantic keeps these locations, each a row of one of the sheets
            raise ValidationError.from_exception_data(type(self).__name__, errors)
        return self

    def _shared_columns(self) -> list[InitErrorDetails]:
        position = {item.item_name: i for i, item in enumerate(self.items)}
        shared = shared_stock_columns(position, [base.base_name for base in self.bases])
        return [
            input_error("shared_stock_column", ("items", position[stock[0]], "item_name"), shared_column_message(stock, other), stock[0])
            for stock, other in shared.items()
        ]

    def _above_horizon(self) -> list[InitErrorDetails]:
        at_bases = base_stocks_by_item(self)
        errors = []
        for i, item in enumerate(self.items):
            if item.max_stock_level is None:
                continue
            held = item.depot_existing_quantity + sum(at_bases[item.item_name].values())
            message = above_horizon(item.item_name, held, item.max_stock_level)
            if message:
                errors.append(input_error("stock_above_horizon", ("items", i), message, item))
        return errors

    def demand_rates_by_item(self) -> dict[str, DemandRates]:
        """Each LRU's `demand_rates` rows by base."""
        return demand_rates_by_item(self)

    def paths(self, item: ItemRawInput, demand_rates: DemandRates) -> list[str]:
        """The LRU's complete paths, the first of them the one used:
        `direct` only when its `demand_rates` cover every base."""
        return lru_paths(self, item, demand_rates)

    def path_checks(self) -> list[Check]:
        """Per LRU, which path gave its demand rates, and per base a warning
        for each other complete path more than 1% away or not computable."""
        return lru_path_checks(self)


class LRUSheets(Protocol):
    """The sheets an LRU's demand rate at each base comes from: `items`,
    rows with `ItemRawInput`'s `INPUT_PATHS` and demand-rate columns, and
    `bases` and `demand_rates` as here; and `base_stocks`. Model 10's raw input,
    and any other with these four sheets."""

    items: Sequence[Any]
    bases: Sequence[BaseRawInput]
    demand_rates: Sequence[DemandRateRawInput]
    base_stocks: Sequence[BaseStockRawInput]


def demand_rates_by_item(raw: LRUSheets) -> dict[str, DemandRates]:
    """Each LRU's `demand_rates` rows by base."""
    rows: dict[str, DemandRates] = {item.item_name: {} for item in raw.items}
    for row in raw.demand_rates:
        rows.setdefault(row.item_name, {})[row.base_name] = row
    return rows


def base_stocks_by_item(raw: LRUSheets) -> dict[str, dict[str, int]]:
    """Each LRU's existing quantity by base, where the `base_stocks` sheet gives some."""
    stocks: dict[str, dict[str, int]] = {item.item_name: {} for item in raw.items}
    for row in raw.base_stocks:
        if row.existing_quantity:
            stocks.setdefault(row.item_name, {})[row.base_name] = row.existing_quantity
    return stocks


def lru_paths(raw: LRUSheets, item: Any, demand_rates: DemandRates) -> list[str]:
    """The LRU's complete paths, the first of them the one used: `direct`
    only when its `demand_rates` cover every base."""
    covered = all(base.base_name in demand_rates for base in raw.bases)
    sheets = {"bases": raw.bases, "demand_rates": list(demand_rates.values()) if covered else []}
    return complete_paths(item, "demand_rate", sheets)


def lru_path_checks(raw: LRUSheets) -> list[Check]:
    """Per LRU, which path gave its demand rates, and per base a warning for
    each other complete path more than 1% away or not computable."""
    demand_rates = demand_rates_by_item(raw)
    checks = []
    for item in raw.items:
        given = demand_rates[item.item_name]
        paths = lru_paths(raw, item, given)

        def rate_at(base: BaseRawInput, path: str, item=item, given=given) -> float:
            return demand_rate_at(item, base, given, path)

        def fleet_rate(path: str, rate_at=rate_at) -> float:
            return rounded_sum([rate_at(base, path) for base in raw.bases])

        chosen, *_ = demand_rate_path_checks(f"{item.item_name}, all bases", paths, fleet_rate)
        checks.append(chosen)
        if len(paths) == 1:
            continue
        for base in raw.bases:
            _, *others = demand_rate_path_checks(
                f"{item.item_name} at {base.base_name}", paths, lambda path, base=base, rate_at=rate_at: rate_at(base, path)
            )
            checks += others
    return checks


def demand_rate_errors(raw: LRUSheets) -> list[InitErrorDetails]:
    """The `demand_rates` rows naming an LRU or a base the other sheets do not
    have, and those repeating a pair, each at its row."""
    return _pair_errors(raw, "demand_rates", "repeated_demand_rate")


def base_stock_errors(raw: LRUSheets) -> list[InitErrorDetails]:
    """The same of the `base_stocks` rows."""
    return _pair_errors(raw, "base_stocks", "repeated_base_stock")


def _pair_errors(raw: LRUSheets, sheet: str, repeated: str) -> list[InitErrorDetails]:
    names = {
        "item_name": ("items", {item.item_name for item in raw.items}),
        "base_name": ("bases", {base.base_name for base in raw.bases}),
    }
    errors, seen = [], set()
    for i, row in enumerate(getattr(raw, sheet)):
        for column, (listed, known) in names.items():
            name = getattr(row, column)
            if name not in known:
                message = f"{name} is not on the {listed} sheet"
                errors.append(input_error(f"unknown_{sheet}_name", (sheet, i, column), message, name))
        pair = (row.item_name, row.base_name)
        if pair in seen:
            message = f"{row.item_name} at {row.base_name} has more than one row"
            errors.append(input_error(repeated, (sheet, i), message, row))
        seen.add(pair)
    return errors


def pathless_errors(raw: LRUSheets) -> list[InitErrorDetails]:
    """The LRUs with no complete path, each at its row of `items`, naming the
    bases its `demand_rates` lack and the other paths."""
    demand_rates = demand_rates_by_item(raw)
    # `TabularLayout.missing_inputs` reports an LRU without a path itself, unless the demand_rates sheet has rows:
    # it then counts that path as given for every LRU
    kind = "uncovered_demand_rate" if raw.demand_rates else "missing_input_path"
    errors = []
    for i, item in enumerate(raw.items):
        given = demand_rates[item.item_name]
        if lru_paths(raw, item, given):
            continue
        others = [path for name, path in type(item).INPUT_PATHS["demand_rate"].items() if name != "direct"]
        ways = ", or ".join(" + ".join(path) for path in others)
        lacking = ", ".join(base.base_name for base in raw.bases if base.base_name not in given)
        message = (
            f"{item.item_name}: give its demand_rate on the demand_rates sheet for every base (it has none for "
            f"{lacking}), or {ways}"
        )
        errors.append(input_error(kind, ("items", i), message, item))
    return errors


def input_error(kind: str, loc: tuple[int | str, ...], message: str, value: Any) -> InitErrorDetails:
    """A validation error of `kind` at `loc`, a row or cell of a sheet."""
    return {"type": PydanticCustomError(kind, message), "loc": loc, "input": value}


def resolve(raw: DepotMultiBaseMultiLRURawInput) -> DepotMultiBaseMultiLRUInput:
    """Derive the model-ready input with every rate and time in days. If
    omitted, an LRU's `max_stock_level` is Model 1's default horizon for its
    whole fleet's pipeline with no stock at the depot (Model 3's default)
    plus its existing quantity: the horizon is one number for the depot and all
    bases, and stock at one place is no spare at another. `cost_cap` is the
    cost of buying every LRU from its existing quantity up to its horizon, and
    `number_of_systems` the bases' added up when each base gives one."""
    to_depot = days(raw.transit_time_base_to_depot, raw.transit_time_base_to_depot_unit)
    to_base = days(raw.transit_time_depot_to_base, raw.transit_time_depot_to_base_unit)
    demand_rates, base_stocks = demand_rates_by_item(raw), base_stocks_by_item(raw)
    items, to_buy = [], []
    for item in raw.items:
        name, given = item.item_name, demand_rates[item.item_name]
        path = lru_paths(raw, item, given)[0]
        rates = {base.base_name: demand_rate_at(item, base, given, path) for base in raw.bases}
        for base_name, rate in rates.items():
            _check_positive(rate, f"{name} at {base_name}: its demand rate per day, from the {path} path,")
        repair_turnaround_time = days(item.repair_turnaround_time, item.repair_turnaround_time_unit)
        _check_positive(repair_turnaround_time, f"{name}: repair_turnaround_time, in days,")
        pipeline = rounded_sum(list(rates.values())) * (to_base + to_depot + repair_turnaround_time)
        if not math.isfinite(pipeline):
            raise ValueError(
                f"{name}: its demand rates at the bases times the transit and repair times are not a finite "
                "number once converted to a common time unit"
            )
        at_bases = base_stocks[name]
        held = item.depot_existing_quantity + sum(at_bases.values())
        max_stock_level = item.max_stock_level
        if max_stock_level is None:
            max_stock_level = default_max_stock_level(pipeline) + held
        to_buy.append((name, max_stock_level - held, item.unit_price))
        items.append(
            {
                "item_name": name,
                "unit_price": item.unit_price,
                "repair_turnaround_time": repair_turnaround_time,
                "bases": [{"base_name": base_name, "demand_rate": rate} for base_name, rate in rates.items()],
                "max_stock_level": max_stock_level,
                "depot_existing_quantity": item.depot_existing_quantity,
                "start_at_pipeline_mean": item.start_at_pipeline_mean,
                "base_stocks": [
                    {"base_name": base_name, "existing_quantity": stock} for base_name, stock in at_bases.items()
                ],
            }
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        # at least one unit's price, for LRUs that start at their horizon
        cost_cap = default_cost_cap(to_buy) or min(item.unit_price for item in raw.items)
    number_of_systems = raw.number_of_systems
    if number_of_systems is None and all(base.number_of_systems is not None for base in raw.bases):
        number_of_systems = sum(base.number_of_systems for base in raw.bases)
    return DepotMultiBaseMultiLRUInput(
        items=items,
        transit_time_base_to_depot=to_depot,
        transit_time_depot_to_base=to_base,
        cost_cap=cost_cap,
        approximation=raw.approximation,
        number_of_systems=number_of_systems,
    )


def _check_positive(value: float, what: str) -> None:
    if not 0 < value < math.inf:
        raise ValueError(f"{what} comes out as {value:g}, not a finite number above 0")
