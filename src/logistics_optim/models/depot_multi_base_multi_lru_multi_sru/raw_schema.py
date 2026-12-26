"""Organization-facing input for Model 11, and its resolution into the
model-ready `DepotMultiBaseMultiLRUMultiSRUInput`.

Six sheets: Model 10's `items` (one row per LRU: name, price, repair time,
its reliability figures, the most to spend on it and its stock at the
depot), `bases` (one row per base: its fleet and its operating hours),
`demand_rates` (optional: one row per LRU and base whose demand rate is known)
and `base_stocks` (optional: one row per LRU and base that holds spares of
it); Model 5's `srus`, with the LRU each SRU belongs to and its stock (one
row per SRU, its demand rate given directly
or as its share of its LRU's); and `settings` (transit times, cost cap,
fleet size). Each time carries its own unit; `resolve()` converts them all
via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import InitErrorDetails, PydanticCustomError

from logistics_optim.checks import Check
from logistics_optim.input_paths import complete_path
from logistics_optim.names import refuse_repeated, refuse_reserved
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.precision import rounded_sum
from logistics_optim.units import TimeUnit, days

from ..depot_multi_base_multi_lru.raw_schema import (
    BaseRawInput,
    BaseStockRawInput,
    DemandRateRawInput,
    base_stock_errors,
    base_stocks_by_item,
    demand_rate_at,
    demand_rate_errors,
    demand_rates_by_item,
    input_error,
    lru_path_checks,
    lru_paths,
    pathless_errors,
)
from ..depot_multi_base_multi_lru.raw_schema import ItemRawInput as _Model10ItemRawInput
from ..depot_multi_base_single_lru.schema import (
    DEPOT,
    TRANSIT_TO_BASE_DESCRIPTION,
    TRANSIT_TO_DEPOT_DESCRIPTION,
)
from ..depot_multi_base_single_lru_multi_sru.raw_schema import (
    SRURawInput as _Model5SRURawInput,
)
from ..depot_multi_base_single_lru_multi_sru.schema import DEPOT_LRU_REPAIR_DESCRIPTION
from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import (
    MTBR_CALENDAR_TIME_DESCRIPTION,
    MTBR_HOURS_DESCRIPTION,
    REMOVALS_PER_1000_HOURS_DESCRIPTION,
)
from .schema import (
    DepotMultiBaseMultiLRUMultiSRUInput,
    shared_column_message,
    shared_stock_columns,
)


class ItemRawInput(BaseModel):
    """One LRU, as a row of the `items` sheet: Model 10's, with the most to
    spend on its family instead of its most spares. Its demand rate at
    every base comes from one of Model 10's `INPUT_PATHS`, the first that
    is complete; the whole input is checked by
    `DepotMultiBaseMultiLRUMultiSRURawInput`."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = _Model10ItemRawInput.INPUT_PATHS

    item_name: str = Field(description="Label for this LRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare LRU, the same at the depot and every base.")
    repair_turnaround_time_sru_in_stock: float = Field(
        ge=0,
        description=f"{DEPOT_LRU_REPAIR_DESCRIPTION} In repair_turnaround_time_sru_in_stock_unit; may be 0.",
    )
    repair_turnaround_time_sru_in_stock_unit: TimeUnit = Field(
        default="day", description="Time unit of repair_turnaround_time_sru_in_stock."
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    mtbr_hours: float | None = Field(default=None, gt=0, description=MTBR_HOURS_DESCRIPTION)
    mtbr_calendar_time: float | None = Field(default=None, gt=0, description=MTBR_CALENDAR_TIME_DESCRIPTION)
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description=REMOVALS_PER_1000_HOURS_DESCRIPTION
    )
    max_item_cost: float | None = Field(
        default=None,
        gt=0,
        description=(
            "The most to spend on this LRU and its SRUs; if omitted, the cost of enough spare LRUs to cover all its "
            "pipelines with no stock anywhere. It does not count the existing quantity."
        ),
    )
    depot_existing_quantity: int = Field(
        default=0,
        ge=0,
        description=(
            "Spares of this LRU already owned at the depot; the list starts from them, those of the base_stocks "
            "sheet and those of its SRUs, and buys more."
        ),
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)


class SRURawInput(_Model5SRURawInput):
    """One SRU, as a row of the `srus` sheet: Model 5's, with the LRU it
    belongs to and its existing quantity."""

    share_of_lru_removals: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Fraction of its LRU's removals in which this SRU is the one to replace; the LRU's rate is its rates at the bases "
            "added up."
        ),
    )
    item_name: str = Field(description="The LRU this SRU belongs to, as on the items sheet.")
    existing_quantity: int = Field(
        default=0,
        ge=0,
        description="Spares of this SRU already owned, at the depot; the list starts from them and buys more.",
    )


class DepotMultiBaseMultiLRUMultiSRURawInput(BaseModel):
    """Raw organization input for Model 11."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=2)
    bases: list[BaseRawInput] = Field(min_length=1)
    demand_rates: list[DemandRateRawInput] = Field(default_factory=list)
    base_stocks: list[BaseStockRawInput] = Field(default_factory=list)
    srus: list[SRURawInput] = Field(min_length=1)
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
        default=None, gt=0, description="C^max, for what is bought; if omitted, every LRU's max_item_cost added up."
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size across all bases, for availability targets; if omitted, the bases' added up.",
    )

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

    @field_validator("srus")
    @classmethod
    def _sru_names(cls, srus: list[SRURawInput], info: ValidationInfo) -> list[SRURawInput]:
        names = [sru.sru_name for sru in srus]
        refuse_repeated(names, "sru_name", "SRUs")
        refuse_reserved(names, "sru_name", "SRU", {DEPOT: "depot"})
        bases = info.data.get("bases")
        shared = sorted(set(names) & {base.base_name for base in bases or []})
        if shared:
            raise PydanticCustomError(
                "sru_named_as_base", "no SRU may have a base's name; shared: {names}", {"names": ", ".join(shared)}
            )
        return srus

    @model_validator(mode="after")
    def _sheets_agree(self) -> DepotMultiBaseMultiLRUMultiSRURawInput:
        errors = [
            *self._shared_columns(),
            *demand_rate_errors(self),
            *pathless_errors(self),
            *base_stock_errors(self),
            *self._unknown_lrus(),
            *self._without_srus(),
        ]
        if errors:
            # pydantic keeps these locations, each a row of one of the sheets
            raise ValidationError.from_exception_data(type(self).__name__, errors)
        return self

    def _shared_columns(self) -> list[InitErrorDetails]:
        position = {item.item_name: i for i, item in enumerate(self.items)}
        srus = self.srus_by_item()
        bases = [base.base_name for base in self.bases]
        places = {name: [DEPOT, *bases, *(sru.sru_name for sru in srus[name])] for name in position}
        sru_names = [sru.sru_name for sru in self.srus]
        return [
            input_error(
                "shared_stock_column",
                ("items", position[stock[0]], "item_name"),
                shared_column_message(stock, other, sru_names),
                stock[0],
            )
            for stock, other in shared_stock_columns(places).items()
        ]

    def _unknown_lrus(self) -> list[InitErrorDetails]:
        known = {item.item_name for item in self.items}
        return [
            input_error(
                "unknown_sru_item",
                ("srus", i, "item_name"),
                f"{sru.sru_name}: its item_name, {sru.item_name}, is not on the items sheet",
                sru.item_name,
            )
            for i, sru in enumerate(self.srus)
            if sru.item_name not in known
        ]

    def _without_srus(self) -> list[InitErrorDetails]:
        srus = self.srus_by_item()
        return [
            input_error(
                "lru_without_srus",
                ("items", i),
                f"{item.item_name}: no row of the srus sheet names it; give each LRU at least one SRU",
                item.item_name,
            )
            for i, item in enumerate(self.items)
            if not srus[item.item_name]
        ]

    def srus_by_item(self) -> dict[str, list[SRURawInput]]:
        """Each LRU's rows of the `srus` sheet, in their order there."""
        rows: dict[str, list[SRURawInput]] = {item.item_name: [] for item in self.items}
        for sru in self.srus:
            rows.setdefault(sru.item_name, []).append(sru)
        return rows

    def lru_demand_rates(self) -> dict[str, float]:
        """Each LRU's demand rate per day, its rates at the bases added up,
        by its first complete path."""
        demand_rates = demand_rates_by_item(self)
        rates = {}
        for item in self.items:
            given = demand_rates[item.item_name]
            path = lru_paths(self, item, given)[0]
            rates[item.item_name] = rounded_sum([demand_rate_at(item, base, given, path) for base in self.bases])
        return rates

    def path_checks(self) -> list[Check]:
        """Model 10's checks of the LRUs' paths (`lru_path_checks`), then
        Model 4's of each SRU's, under `<sru_name> of <item_name>`."""
        rates = self.lru_demand_rates()
        checks = lru_path_checks(self)
        for sru in self.srus:
            for check in sru.path_checks(rates[sru.item_name]):
                checks.append(replace(check, item=f"{sru.sru_name} of {sru.item_name}"))
        return checks


def resolve(raw: DepotMultiBaseMultiLRUMultiSRURawInput) -> DepotMultiBaseMultiLRUMultiSRUInput:
    """Derive the model-ready input with every rate and time in days. An
    SRU's share is of its LRU's rates at the bases added up. If omitted, an
    LRU's `max_item_cost` is Model 5's default `cost_cap` for that family
    alone: the cost of Model 1's default horizon of spare LRUs for its whole
    fleet's pipeline with no stock anywhere; `cost_cap` every LRU's
    `max_item_cost` added up, so that every family's curve is followed to its
    end; and `number_of_systems` the bases' added up when each base gives
    one."""
    to_depot = days(raw.transit_time_base_to_depot, raw.transit_time_base_to_depot_unit)
    to_base = days(raw.transit_time_depot_to_base, raw.transit_time_depot_to_base_unit)
    demand_rates, base_stocks = demand_rates_by_item(raw), base_stocks_by_item(raw)
    srus = raw.srus_by_item()
    items = []
    for item in raw.items:
        name, given = item.item_name, demand_rates[item.item_name]
        path = lru_paths(raw, item, given)[0]
        rates = {base.base_name: demand_rate_at(item, base, given, path) for base in raw.bases}
        for base_name, rate in rates.items():
            _check_positive(rate, f"{name} at {base_name}: its demand rate per day, from the {path} path,")
        lru_rate = rounded_sum(list(rates.values()))
        repair_time = days(item.repair_turnaround_time_sru_in_stock, item.repair_turnaround_time_sru_in_stock_unit)
        if not math.isfinite(repair_time):
            raise ValueError(f"{name}: repair_turnaround_time_sru_in_stock, in days, is not a finite number")
        family_srus = []
        for sru in srus[name]:
            sru_path = complete_path(sru, "demand_rate")
            rate = sru.demand_rate_per_day(sru_path, lru_rate)
            _check_positive(rate, f"{sru.sru_name} of {name}: its demand rate per day, from the {sru_path} path,")
            time = days(sru.repair_turnaround_time, sru.repair_turnaround_time_unit)
            _check_positive(time, f"{sru.sru_name} of {name}: repair_turnaround_time, in days,")
            family_srus.append(
                {
                    "sru_name": sru.sru_name,
                    "demand_rate": rate,
                    "repair_turnaround_time": time,
                    "unit_price": sru.unit_price,
                }
            )
        pipeline = lru_rate * (to_base + to_depot + repair_time) + math.fsum(
            sru["demand_rate"] * sru["repair_turnaround_time"] for sru in family_srus
        )
        if not math.isfinite(pipeline):
            raise ValueError(
                f"{name}: its demand rates times the transit and repair times are not a finite number once "
                "converted to a common time unit"
            )
        max_item_cost = item.max_item_cost
        if max_item_cost is None:
            try:
                max_item_cost = item.unit_price * default_max_stock_level(pipeline)
            except OverflowError:
                max_item_cost = math.inf
            if not math.isfinite(max_item_cost):
                raise ValueError(
                    f"{name}: max_item_cost is left blank, and its default, the cost of enough spare LRUs to cover "
                    "all its pipelines, is not a finite number; give max_item_cost"
                )
        items.append(
            {
                "item_name": name,
                "unit_price": item.unit_price,
                "repair_turnaround_time_sru_in_stock": repair_time,
                "bases": [{"base_name": base_name, "demand_rate": rate} for base_name, rate in rates.items()],
                "srus": family_srus,
                "max_item_cost": max_item_cost,
                "depot_existing_quantity": item.depot_existing_quantity,
                "start_at_pipeline_mean": item.start_at_pipeline_mean,
                "base_stocks": [
                    {"base_name": base_name, "existing_quantity": stock}
                    for base_name, stock in base_stocks[name].items()
                ],
                "sru_stocks": [
                    {"sru_name": sru.sru_name, "existing_quantity": sru.existing_quantity}
                    for sru in srus[name]
                    if sru.existing_quantity
                ],
            }
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = rounded_sum([item["max_item_cost"] for item in items])
        if not math.isfinite(cost_cap):
            raise ValueError(
                "cost_cap is left blank, and its default, every LRU's max_item_cost added up, is not a finite number; "
                "give cost_cap"
            )
    number_of_systems = raw.number_of_systems
    if number_of_systems is None and all(base.number_of_systems is not None for base in raw.bases):
        number_of_systems = sum(base.number_of_systems for base in raw.bases)
    return DepotMultiBaseMultiLRUMultiSRUInput(
        items=items,
        transit_time_base_to_depot=to_depot,
        transit_time_depot_to_base=to_base,
        cost_cap=cost_cap,
        number_of_systems=number_of_systems,
    )


def _check_positive(value: float, what: str) -> None:
    if not 0 < value < math.inf:
        raise ValueError(f"{what} comes out as {value:g}, not a finite number above 0")
