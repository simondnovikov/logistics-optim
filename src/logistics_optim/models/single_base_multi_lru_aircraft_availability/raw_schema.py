"""Organization-facing input for Model 8, and its resolution into the
model-ready `AircraftAvailabilityInput`.

Four sheets: `items` (one row per item: its arrival rate in one of four
ways, repair time, cost, stock on hand), `subtypes` (one row per subtype:
its aircraft and, optionally, their flying hours), `applications` (which
item is installed how many times on which share of which subtype; an item
without a row is installed once on every aircraft) and `settings` (the
cost cap). Each time carries its own unit; `resolve()` converts them all
via `logistics_optim.units`.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import ClassVar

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
from logistics_optim.input_paths import check_input_paths, complete_path, complete_paths
from logistics_optim.units import TimeUnit, convert_duration, convert_rate

from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import PATHS_AGREE_WITHIN
from .schema import AircraftAvailabilityInput

_RESOLUTION_TIME_UNIT: TimeUnit = "day"

# the paths that count an item's failures per flying hour: its backorders fall on the
# subtypes in proportion to the hours they fly (use factors)
PER_HOUR_PATHS = ("derived", "removal_rate")
_UTILIZATION = "subtypes.utilization_per_system"


class ItemRawInput(BaseModel):
    """One item, as a row of the `items` sheet. Provide at least one of
    (the first complete one is used): `arrival_rate`; `mtbr_hours` of one
    installed unit, with `utilization_per_system` on every subtype (the
    hours its installed units fly); `mtbr_calendar_time` of one installed
    unit; `removals_per_1000_hours` of one installed unit, with the same
    utilization. Per installed unit: with qpa 1, per system, as in Models
    1-5."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "arrival_rate": {
            "direct": ("arrival_rate",),
            "derived": ("mtbr_hours", _UTILIZATION),
            "calendar": ("mtbr_calendar_time",),
            "removal_rate": ("removals_per_1000_hours", _UTILIZATION),
        }
    }

    item_name: str = Field(description="Label for this item, used in output tables and plots.")
    arrival_rate: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Defect arrivals over the fleet per arrival_rate_time_unit, if known; taken as not driven by flying "
            "hours (use factor 1) unless the mtbr_hours or removals_per_1000_hours path is also complete (with "
            "utilization_per_system on every subtype)."
        ),
    )
    arrival_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of arrival_rate.")
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Mean time between removals of one installed unit (with qpa 1, of one system), in flying hours; "
            "needs utilization_per_system on every subtype."
        ),
    )
    mtbr_calendar_time: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Mean calendar time between removals of one installed unit (with qpa 1, of one system), in "
            "mtbr_calendar_time_unit."
        ),
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Removals per 1,000 flying hours of one installed unit (with qpa 1, of one system): "
            "1000 / mtbr_hours; needs utilization_per_system on every subtype."
        ),
    )
    mean_repair_time: float = Field(gt=0, description="Expected repair time per unit, in mean_repair_time_unit.")
    mean_repair_time_unit: TimeUnit = Field(default="day", description="Time unit of mean_repair_time.")
    unit_cost: float = Field(gt=0, description="Cost per spare unit.")
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description="Tabulation horizon; auto-computed from the resolved arrival rate/repair time if omitted.",
    )
    stock_on_hand: int = Field(
        default=0, ge=0, description="Spares already owned; the shopping list starts from them and buys more."
    )

    @model_validator(mode="after")
    def _check(self) -> ItemRawInput:
        check_input_paths(self)
        if self.max_stock_level is not None and self.stock_on_hand > self.max_stock_level:
            raise PydanticCustomError(
                "stock_above_horizon", "stock_on_hand must be at most max_stock_level when that is given"
            )
        return self


class SubtypeRawInput(BaseModel):
    """One subtype of the aircraft type (O'Malley's MDS), as a row of the
    `subtypes` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    subtype_name: str = Field(description="Label for this subtype.")
    number_of_systems: int = Field(gt=0, description="Aircraft of this subtype.")
    utilization_per_system: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Flying hours per aircraft per utilization_time_unit. Given for every subtype or none; with it, a unit "
            "on a subtype flying more is more likely to be missing (use factors)."
        ),
    )
    utilization_time_unit: TimeUnit = Field(default="day", description="Time unit of utilization_per_system.")


class ApplicationRawInput(BaseModel):
    """One item installed on one subtype, as a row of the `applications` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="The item installed, as on the items sheet.")
    subtype_name: str = Field(description="The subtype it is installed on, as on the subtypes sheet.")
    qpa: int = Field(default=1, ge=1, description="Units installed per aircraft that carries the item.")
    application_share: float = Field(
        default=1.0, gt=0, le=1, description="Share of the subtype's aircraft that carry the item."
    )


def _repeated(names: list[str]) -> list[str]:
    return sorted(name for name, count in Counter(names).items() if count > 1)


def per_flying_hour(item: ItemRawInput, sheets: dict[str, list] | None = None) -> bool:
    """Whether any complete path for the item's arrival rate counts it per
    flying hour, whichever path gives the rate: the data then says that its
    demand follows flying hours."""
    return any(path in PER_HOUR_PATHS for path in complete_paths(item, "arrival_rate", sheets))


class AircraftAvailabilityRawInput(BaseModel):
    """Raw organization input for Model 8."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1)
    subtypes: list[SubtypeRawInput] = Field(min_length=1)
    applications: list[ApplicationRawInput] = Field(default_factory=list)
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="Stop the shopping list at this cumulative cost; if omitted, the cost of every item's horizon.",
    )

    @property
    def number_of_systems(self) -> int:
        """Aircraft of every subtype."""
        return sum(subtype.number_of_systems for subtype in self.subtypes)

    @field_validator("items")
    @classmethod
    def _items(cls, items: list[ItemRawInput]) -> list[ItemRawInput]:
        repeated = _repeated([item.item_name for item in items])
        if repeated:
            raise PydanticCustomError(
                "repeated_item_name",
                "item_name must differ between items; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        return items

    @field_validator("subtypes")
    @classmethod
    def _subtypes(cls, subtypes: list[SubtypeRawInput], info: ValidationInfo) -> list[SubtypeRawInput]:
        repeated = _repeated([subtype.subtype_name for subtype in subtypes])
        if repeated:
            raise PydanticCustomError(
                "repeated_subtype_name",
                "subtype_name must differ between subtypes; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        if len({subtype.utilization_per_system is None for subtype in subtypes}) > 1:
            raise PydanticCustomError(
                "partial_utilization", "give utilization_per_system for every subtype or for none"
            )
        # the items' paths again, now that the subtypes they may read are known
        incomplete = [
            item.item_name
            for item in info.data.get("items", [])
            if not complete_paths(item, "arrival_rate", {"subtypes": subtypes})
        ]
        if incomplete:
            ways = ", or ".join(" + ".join(path) for path in ItemRawInput.INPUT_PATHS["arrival_rate"].values())
            raise PydanticCustomError(
                "missing_input_path", "{names}: give {ways}", {"names": ", ".join(incomplete), "ways": ways}
            )
        return subtypes

    @field_validator("applications")
    @classmethod
    def _applications(
        cls, applications: list[ApplicationRawInput], info: ValidationInfo
    ) -> list[ApplicationRawInput]:
        repeated = _repeated([f"{a.item_name} on {a.subtype_name}" for a in applications])
        if repeated:
            raise PydanticCustomError(
                "repeated_application",
                "an item may be applied to a subtype only once; repeated: {names}",
                {"names": ", ".join(repeated)},
            )
        if "items" in info.data and "subtypes" in info.data:
            items = {item.item_name for item in info.data["items"]}
            subtypes = {subtype.subtype_name for subtype in info.data["subtypes"]}
            unknown = sorted(
                {a.item_name for a in applications if a.item_name not in items}
                | {a.subtype_name for a in applications if a.subtype_name not in subtypes}
            )
            if unknown:
                raise PydanticCustomError(
                    "unknown_application_name",
                    "{names} are not on the items or subtypes sheet",
                    {"names": ", ".join(unknown)},
                )
        return applications

    def sheets(self) -> dict[str, list[SubtypeRawInput]]:
        """The sheets an item's input path may read besides its own row."""
        return {"subtypes": self.subtypes}

    def installations(self) -> dict[str, list[tuple[SubtypeRawInput, int, float]]]:
        """Per item, the subtypes it is installed on with its qpa and
        application_share; an item without an applications row is
        installed once on every aircraft of every subtype."""
        subtypes = {subtype.subtype_name: subtype for subtype in self.subtypes}
        given: dict[str, list[tuple[SubtypeRawInput, int, float]]] = {}
        for a in self.applications:
            given.setdefault(a.item_name, []).append((subtypes[a.subtype_name], a.qpa, a.application_share))
        return {
            item.item_name: given.get(item.item_name, [(subtype, 1, 1.0) for subtype in self.subtypes])
            for item in self.items
        }

    def arrival_rate_from_path(self, item: ItemRawInput, path: str) -> float:
        """The item's arrival rate per day over the fleet, from one complete path."""
        if path == "direct":
            return convert_rate(item.arrival_rate, from_unit=item.arrival_rate_time_unit, to_unit=_RESOLUTION_TIME_UNIT)
        installations = self.installations()[item.item_name]
        if path == "calendar":
            installed = math.fsum(qpa * share * subtype.number_of_systems for subtype, qpa, share in installations)
            mtbr = convert_duration(
                item.mtbr_calendar_time, from_unit=item.mtbr_calendar_time_unit, to_unit=_RESOLUTION_TIME_UNIT
            )
            if mtbr == 0:
                raise ValueError(f"{item.item_name}: mtbr_calendar_time is zero once converted to {_RESOLUTION_TIME_UNIT}s")
            return installed / mtbr
        # the flying hours its installed units receive per day
        item_program = math.fsum(
            qpa
            * share
            * subtype.number_of_systems
            * convert_rate(
                subtype.utilization_per_system, from_unit=subtype.utilization_time_unit, to_unit=_RESOLUTION_TIME_UNIT
            )
            for subtype, qpa, share in installations
        )
        if path == "derived":
            return item_program / item.mtbr_hours
        return item_program * item.removals_per_1000_hours / 1000

    def path_checks(self) -> list[Check]:
        """Per item, which path gave the arrival rate, and a warning for
        each other complete path more than 1% away or not computable."""
        checks = []
        for item in self.items:
            used, *others = complete_paths(item, "arrival_rate", self.sheets())
            rate = self.arrival_rate_from_path(item, used)
            checks.append(
                Check(
                    "precompute",
                    item.item_name,
                    f"The arrival rate can be computed from: {', '.join([used, *others])}.",
                    f"It is taken from the {used} path: {rate:g} per {_RESOLUTION_TIME_UNIT}.",
                    "info",
                )
            )
            hourly = [path for path in (used, *others) if path in PER_HOUR_PATHS]
            if hourly and used not in PER_HOUR_PATHS:
                checks.append(
                    Check(
                        "precompute",
                        item.item_name,
                        f"The {used} path gives the arrival rate, and the {', '.join(hourly)} path counts it per "
                        "flying hour.",
                        "Its demand is taken as driven by flying hours: its backorders fall on the subtypes by the "
                        "hours they fly (use factors).",
                        "info",
                    )
                )
            for other in others:
                try:
                    other_rate = self.arrival_rate_from_path(item, other)
                    if other_rate == 0 or not math.isfinite(other_rate):
                        raise ArithmeticError(f"it comes out as {other_rate:g}")
                except (ValueError, ArithmeticError) as error:
                    checks.append(
                        Check(
                            "precompute",
                            item.item_name,
                            f"The {other} path's arrival rate cannot be computed: {error}.",
                            f"The {used} path's value is used; check the {other} path's inputs.",
                            "warning",
                        )
                    )
                    continue
                if abs(other_rate - rate) > PATHS_AGREE_WITHIN * rate:
                    checks.append(
                        Check(
                            "precompute",
                            item.item_name,
                            f"The {other} path gives an arrival rate of {other_rate:g} per {_RESOLUTION_TIME_UNIT}, "
                            f"more than {PATHS_AGREE_WITHIN:.0%} away from the {used} path's {rate:g}.",
                            f"The {used} path's value is used; check which of the two inputs is right.",
                            "warning",
                        )
                    )
        return checks


def resolve(raw: AircraftAvailabilityRawInput) -> AircraftAvailabilityInput:
    """Derive the model-ready input with every rate and time in days, and
    every application explicit. If omitted, an item's `max_stock_level` is
    Model 1's default horizon (at least its stock on hand), and `cost_cap`
    the cost of buying every item up to it."""
    items = []
    for item in raw.items:
        path = complete_path(item, "arrival_rate", raw.sheets())
        arrival_rate = raw.arrival_rate_from_path(item, path)
        mean_repair_time = convert_duration(
            item.mean_repair_time, from_unit=item.mean_repair_time_unit, to_unit=_RESOLUTION_TIME_UNIT
        )
        lam_t = arrival_rate * mean_repair_time
        if not math.isfinite(lam_t):
            raise ValueError(
                f"{item.item_name}: arrival_rate * mean_repair_time is not a finite number "
                "once converted to a common time unit"
            )
        max_stock_level = item.max_stock_level
        if max_stock_level is None:
            max_stock_level = max(default_max_stock_level(lam_t), item.stock_on_hand)
        items.append(
            {
                "item_name": item.item_name,
                "arrival_rate": arrival_rate,
                "mean_repair_time": mean_repair_time,
                "unit_cost": item.unit_cost,
                "max_stock_level": max_stock_level,
                "stock_on_hand": item.stock_on_hand,
                "demand_per_flying_hour": per_flying_hour(item, raw.sheets()),
            }
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        # at least one unit's cost, for items that start at their horizon
        cost_cap = math.fsum((i["max_stock_level"] - i["stock_on_hand"]) * i["unit_cost"] for i in items) or min(
            i["unit_cost"] for i in items
        )
    return AircraftAvailabilityInput(
        items=items,
        subtypes=[
            {
                "subtype_name": subtype.subtype_name,
                "number_of_systems": subtype.number_of_systems,
                "utilization_per_system": None
                if subtype.utilization_per_system is None
                else convert_rate(
                    subtype.utilization_per_system,
                    from_unit=subtype.utilization_time_unit,
                    to_unit=_RESOLUTION_TIME_UNIT,
                ),
            }
            for subtype in raw.subtypes
        ],
        applications=[
            {"item_name": name, "subtype_name": subtype.subtype_name, "qpa": qpa, "application_share": share}
            for name, installations in raw.installations().items()
            for subtype, qpa, share in installations
        ],
        cost_cap=cost_cap,
    )
