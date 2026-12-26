"""Organization-facing input for Model 4, and its resolution into the
model-ready `SingleSiteSingleLRUMultiSRUInput`.

Three sheets: `items` (the one LRU: name, price, repair time, and optionally
its demand rate in any of Model 1's ways), `srus` (one row per SRU, its
demand rate given directly or as its share of the LRU's) and `settings`
(cost cap, approximation, fleet size). Each time carries its own unit;
`resolve()` converts them all via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from logistics_optim.checks import Check
from logistics_optim.input_paths import (
    check_input_paths,
    complete_path,
    complete_paths,
    demand_rate_path_checks,
)
from logistics_optim.names import refuse_repeated
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.units import TimeUnit, days, per_day

from ..single_site_single_lru.compute import default_max_stock_level
from ..single_site_single_lru.raw_schema import (
    MTBR_CALENDAR_TIME_DESCRIPTION,
    MTBR_HOURS_DESCRIPTION,
    REMOVALS_PER_1000_HOURS_DESCRIPTION,
    SingleSiteSingleLRURawInput,
    demand_rate_columns,
    demand_rate_from_path,
)
from ..single_site_single_lru.schema import REMOVALS_COUNTED
from .schema import (
    LRU_REPAIR_DESCRIPTION,
    SRU_TURNAROUND_DESCRIPTION,
    Approximation,
    SingleSiteSingleLRUMultiSRUInput,
)


class ItemRawInput(BaseModel):
    """The one LRU, as a row of the `items` sheet. Its demand rate is
    optional, in any of Model 1's ways: it is needed only when an SRU gives
    its share of the LRU's removals instead of its own rate."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(default="item", description="Label used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare LRU.")
    repair_turnaround_time_sru_in_stock: float = Field(
        ge=0,
        description=f"{LRU_REPAIR_DESCRIPTION} In repair_turnaround_time_sru_in_stock_unit; may be 0.",
    )
    repair_turnaround_time_sru_in_stock_unit: TimeUnit = Field(
        default="day", description="Time unit of repair_turnaround_time_sru_in_stock."
    )
    demand_rate: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Removals of the LRU per demand_rate_time_unit, all installed units together; needed only for SRUs given by "
            f"share_of_lru_removals. {REMOVALS_COUNTED}"
        ),
    )
    demand_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of demand_rate.")
    operating_hours_per_system: float | None = Field(
        default=None, gt=0, description="Operating hours per system per operating_hours_time_unit."
    )
    operating_hours_time_unit: TimeUnit = Field(default="day", description="Time unit of operating_hours_per_system.")
    mtbr_hours: float | None = Field(default=None, gt=0, description=MTBR_HOURS_DESCRIPTION)
    mtbr_calendar_time: float | None = Field(default=None, gt=0, description=MTBR_CALENDAR_TIME_DESCRIPTION)
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None, gt=0, description=REMOVALS_PER_1000_HOURS_DESCRIPTION
    )
    quantity_per_system: int = Field(default=1, ge=1, description="Units installed on each system.")
    number_of_systems: int | None = Field(default=None, gt=0, description="Fleet size the LRU is installed across.")
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    def gives_demand_rate(self) -> bool:
        """Whether one of Model 1's ways of giving the demand rate is complete."""
        paths = SingleSiteSingleLRURawInput.INPUT_PATHS["demand_rate"].values()
        return any(all(getattr(self, field) is not None for field in path) for path in paths)

    def as_model_1(self) -> SingleSiteSingleLRURawInput:
        """The LRU's demand-rate columns as Model 1's raw input
        (`demand_rate_columns`); only when `gives_demand_rate()`."""
        return demand_rate_columns(self, self.item_name)

    def demand_rate_per_day(self) -> float | None:
        """The LRU's demand rate per day from its first complete path, or
        None when it gives none."""
        if not self.gives_demand_rate():
            return None
        model_1 = self.as_model_1()
        return demand_rate_from_path(model_1, complete_path(model_1, "demand_rate"))


class SRURawInput(BaseModel):
    """One SRU, as a row of the `srus` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "demand_rate": {"direct": ("demand_rate",), "share": ("share_of_lru_removals",)}
    }

    sru_name: str = Field(description="Label for this SRU, used in output tables and plots.")
    unit_price: float = Field(gt=0, description="Price of one spare of this SRU.")
    repair_turnaround_time: float = Field(
        gt=0, description=f"{SRU_TURNAROUND_DESCRIPTION} In repair_turnaround_time_unit."
    )
    repair_turnaround_time_unit: TimeUnit = Field(default="day", description="Time unit of repair_turnaround_time.")
    demand_rate: float | None = Field(
        default=None,
        gt=0,
        description=f"Removals of this SRU from the LRU per demand_rate_time_unit, if known. {REMOVALS_COUNTED}",
    )
    demand_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of demand_rate.")
    share_of_lru_removals: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description=(
            "Fraction of the LRU's removals in which this SRU is the one to replace; needs the LRU's demand rate on items."
        ),
    )

    def demand_rate_per_day(self, path: str, lru_rate: float | None) -> float:
        """This SRU's demand rate per day from one complete path, given the
        LRU's rate per day (None when the LRU gives none)."""
        if path == "direct":
            return per_day(self.demand_rate, self.demand_rate_time_unit)
        if lru_rate is None:
            raise ValueError("the items sheet gives no demand rate for the LRU")
        return self.share_of_lru_removals * lru_rate

    def path_checks(self, lru_rate: float | None) -> list[Check]:
        """Which path gave the demand rate, and a warning for the other
        complete path when it is more than 1% away or cannot be computed."""
        paths = complete_paths(self, "demand_rate")
        return demand_rate_path_checks(self.sru_name, paths, lambda path: self.demand_rate_per_day(path, lru_rate))

    @model_validator(mode="after")
    def _check_input_paths(self) -> SRURawInput:
        check_input_paths(self)
        return self


class SingleSiteSingleLRUMultiSRURawInput(BaseModel):
    """Raw organization input for Model 4."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1, max_length=1)
    srus: list[SRURawInput] = Field(min_length=1)
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="C^max; if omitted, the cost of enough spare LRUs to cover its pipeline with no SRU stock.",
    )
    approximation: Approximation = Field(
        default="vari-metric",
        description="vari-metric (negative binomial LRU pipeline when any SRU is stocked) or metric (Poisson).",
    )
    number_of_systems: int | None = Field(
        default=None,
        gt=0,
        description="Fleet size, for availability targets; if omitted, the items sheet's.",
    )

    @field_validator("approximation", mode="before")
    @classmethod
    def _approximation_in_any_case(cls, value: Any) -> Any:
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("srus")
    @classmethod
    def _srus(cls, srus: list[SRURawInput], info: ValidationInfo) -> list[SRURawInput]:
        names = [sru.sru_name for sru in srus]
        refuse_repeated(names, "sru_name", "SRUs")
        items = info.data.get("items")
        if items is None:
            return srus
        (item,) = items
        if item.item_name in names:
            raise PydanticCustomError(
                "sru_named_as_lru", "no SRU may have the LRU's item_name, {name}", {"name": item.item_name}
            )
        by_share = [sru.sru_name for sru in srus if complete_path(sru, "demand_rate") == "share"]
        if by_share and not item.gives_demand_rate():
            raise PydanticCustomError(
                "missing_lru_demand_rate",
                "{names} give share_of_lru_removals, which needs the LRU's demand rate on the items sheet",
                {"names": ", ".join(by_share)},
            )
        return srus


def sru_demand_rates(raw: SingleSiteSingleLRUMultiSRURawInput) -> dict[str, float]:
    """Each SRU's demand rate per day, from its first complete path."""
    lru_rate = raw.items[0].demand_rate_per_day()
    return {
        sru.sru_name: sru.demand_rate_per_day(complete_path(sru, "demand_rate"), lru_rate) for sru in raw.srus
    }


def resolve(raw: SingleSiteSingleLRUMultiSRURawInput) -> SingleSiteSingleLRUMultiSRUInput:
    """Derive the model-ready input with every rate and time in days. If
    omitted, `cost_cap` is the cost of Model 1's default horizon of spare
    LRUs for the LRU's pipeline with no SRU stock, and `number_of_systems`
    the items sheet's."""
    (item,) = raw.items
    rates = sru_demand_rates(raw)
    lru_time = days(item.repair_turnaround_time_sru_in_stock, item.repair_turnaround_time_sru_in_stock_unit)
    sru_times = {sru.sru_name: days(sru.repair_turnaround_time, sru.repair_turnaround_time_unit) for sru in raw.srus}

    pipeline = math.fsum(rates.values()) * lru_time + math.fsum(rates[name] * sru_times[name] for name in rates)
    if not math.isfinite(pipeline):
        raise ValueError(
            f"{item.item_name}: the SRUs' demand rates times the repair times are not a finite number once "
            "converted to a common time unit"
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        cost_cap = item.unit_price * default_max_stock_level(pipeline)

    return SingleSiteSingleLRUMultiSRUInput(
        item_name=item.item_name,
        unit_price=item.unit_price,
        repair_turnaround_time_sru_in_stock=lru_time,
        srus=[
            {
                "sru_name": sru.sru_name,
                "demand_rate": rates[sru.sru_name],
                "repair_turnaround_time": sru_times[sru.sru_name],
                "unit_price": sru.unit_price,
            }
            for sru in raw.srus
        ],
        cost_cap=cost_cap,
        approximation=raw.approximation,
        number_of_systems=raw.number_of_systems if raw.number_of_systems is not None else item.number_of_systems,
        start_at_pipeline_mean=item.start_at_pipeline_mean,
    )
