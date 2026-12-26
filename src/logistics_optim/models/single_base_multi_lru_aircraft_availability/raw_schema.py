"""Organization-facing input for Model 8, and its resolution into the
model-ready `AircraftAvailabilityInput`.

Four sheets: `items` (one row per item: its demand rate in one of four ways,
repair time, price, existing quantity), `product_variants` (one row per product
variant: its aircraft and, optionally, their operating hours), `applications`
(which item is installed how many times on which share of which product
variant; an item without a row is installed once on every aircraft) and
`settings` (the cost cap). Each time carries its own unit; `resolve()` converts
them all via `logistics_optim.units`. """

from __future__ import annotations

import math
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
from logistics_optim.input_paths import (
    check_input_paths,
    complete_path,
    complete_paths,
    demand_rate_path_checks,
)
from logistics_optim.names import default_cost_cap, refuse_repeated, repeated
from logistics_optim.pipeline_start import START_DESCRIPTION
from logistics_optim.units import TimeUnit, days, per_day

from ..single_base_single_lru.compute import default_max_stock_level
from ..single_base_single_lru.raw_schema import NOT_MTBF
from ..single_base_single_lru.schema import REMOVALS_COUNTED, TURNAROUND_DESCRIPTION
from .schema import AircraftAvailabilityInput

# the paths that count an item's removals per operating hour: its backorders fall on the
# product variants in proportion to the hours they operate (use factors)
PER_HOUR_PATHS = ("derived", "removal_rate")
_OPERATING_HOURS = "product_variants.operating_hours_per_system"


class ItemRawInput(BaseModel):
    """One item, as a row of the `items` sheet. Provide at least one of (the
    first complete one is used): `demand_rate`; `mtbr_hours` of one installed
    unit, with `operating_hours_per_system` on every product variant (the hours
    its installed units operate); `mtbr_calendar_time` of one installed unit;
    `removals_per_1000_hours` of one installed unit, with the same hours. Per
    installed unit: with quantity_per_system 1, per system, as in Models 1-7
    and 10, which read these columns per system, all installed units together,
    so at a quantity_per_system above 1 the same value means a different
    rate."""

    model_config = ConfigDict(allow_inf_nan=False)

    INPUT_PATHS: ClassVar[dict[str, dict[str, tuple[str, ...]]]] = {
        "demand_rate": {
            "direct": ("demand_rate",),
            "derived": ("mtbr_hours", _OPERATING_HOURS),
            "calendar": ("mtbr_calendar_time",),
            "removal_rate": ("removals_per_1000_hours", _OPERATING_HOURS),
        }
    }

    item_name: str = Field(description="Label for this item, used in output tables and plots.")
    demand_rate: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Removals over the fleet per demand_rate_time_unit, if known; taken as not driven by operating "
            "hours (use factor 1) unless the mtbr_hours or removals_per_1000_hours path is also complete (with "
            f"operating_hours_per_system on every product variant). {REMOVALS_COUNTED}"
        ),
    )
    demand_rate_time_unit: TimeUnit = Field(default="day", description="Time unit of demand_rate.")
    mtbr_hours: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Mean time between removals (MTBR) of one installed unit (with quantity_per_system 1, of one system), in "
            "operating hours; needs operating_hours_per_system on every product variant. "
            f"{REMOVALS_COUNTED} {NOT_MTBF}"
        ),
    )
    mtbr_calendar_time: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Mean time between removals (MTBR) of one installed unit (with quantity_per_system 1, of one system), in "
            f"calendar time, in mtbr_calendar_time_unit. {REMOVALS_COUNTED} {NOT_MTBF}"
        ),
    )
    mtbr_calendar_time_unit: TimeUnit = Field(default="day", description="Time unit of mtbr_calendar_time.")
    removals_per_1000_hours: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Removals per 1,000 operating hours of one installed unit (with quantity_per_system 1, of one system): "
            f"1000 / mtbr_hours; needs operating_hours_per_system on every product variant. {REMOVALS_COUNTED}"
        ),
    )
    repair_turnaround_time: float = Field(
        gt=0, description=f"{TURNAROUND_DESCRIPTION} In repair_turnaround_time_unit."
    )
    repair_turnaround_time_unit: TimeUnit = Field(default="day", description="Time unit of repair_turnaround_time.")
    unit_price: float = Field(gt=0, description="Price of one spare.")
    max_stock_level: int | None = Field(
        default=None,
        ge=0,
        description="Tabulation horizon; auto-computed from the resolved demand rate and repair turnaround time if omitted.",
    )
    existing_quantity: int = Field(
        default=0, ge=0, description="Spares already owned; the shopping list starts from them and buys more."
    )
    start_at_pipeline_mean: bool = Field(default=False, description=START_DESCRIPTION)

    @model_validator(mode="after")
    def _check(self) -> ItemRawInput:
        check_input_paths(self)
        if self.max_stock_level is not None and self.existing_quantity > self.max_stock_level:
            raise PydanticCustomError(
                "stock_above_horizon", "existing_quantity must be at most max_stock_level when that is given"
            )
        return self


class ProductVariantRawInput(BaseModel):
    """One product variant of the aircraft type (O'Malley's MDS), as a row of the
    `product_variants` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    product_variant_name: str = Field(description="Label for this product variant.")
    number_of_systems: int = Field(gt=0, description="Aircraft of this product variant.")
    operating_hours_per_system: float | None = Field(
        default=None,
        gt=0,
        description=(
            "Operating hours per aircraft per operating_hours_time_unit. Given for every product variant or none; with it, a "
            "unit on a product variant that operates more is more likely to be missing (use factors)."
        ),
    )
    operating_hours_time_unit: TimeUnit = Field(default="day", description="Time unit of operating_hours_per_system.")


class ApplicationRawInput(BaseModel):
    """One item installed on one product variant, as a row of the `applications` sheet."""

    model_config = ConfigDict(allow_inf_nan=False)

    item_name: str = Field(description="The item installed, as on the items sheet.")
    product_variant_name: str = Field(
        description="The product variant it is installed on, as on the product_variants sheet."
    )
    quantity_per_system: int = Field(
        default=1,
        ge=1,
        description=(
            "Units installed per aircraft that carries the item. Model 8 reads it here, by product variant, and not on "
            "the items sheet, where other models have a column of this name."
        ),
    )
    application_share: float = Field(
        default=1.0, gt=0, le=1, description="Share of the product variant's aircraft that carry the item."
    )


def per_operating_hour(item: ItemRawInput, sheets: dict[str, list] | None = None) -> bool:
    """Whether any complete path for the item's demand rate counts it per
    operating hour, whichever path gives the rate: the data then says that its
    demand follows operating hours."""
    return any(path in PER_HOUR_PATHS for path in complete_paths(item, "demand_rate", sheets))


class AircraftAvailabilityRawInput(BaseModel):
    """Raw organization input for Model 8."""

    model_config = ConfigDict(allow_inf_nan=False)

    items: list[ItemRawInput] = Field(min_length=1)
    product_variants: list[ProductVariantRawInput] = Field(min_length=1)
    applications: list[ApplicationRawInput] = Field(default_factory=list)
    cost_cap: float | None = Field(
        default=None,
        gt=0,
        description="Stop the shopping list at this cumulative cost; if omitted, the cost of every item's horizon.",
    )

    @property
    def number_of_systems(self) -> int:
        """Aircraft of every product variant."""
        return sum(product_variant.number_of_systems for product_variant in self.product_variants)

    @field_validator("items")
    @classmethod
    def _items(cls, items: list[ItemRawInput]) -> list[ItemRawInput]:
        refuse_repeated([item.item_name for item in items], "item_name", "items")
        return items

    @field_validator("product_variants")
    @classmethod
    def _product_variants(
        cls, product_variants: list[ProductVariantRawInput], info: ValidationInfo
    ) -> list[ProductVariantRawInput]:
        refuse_repeated(
            [product_variant.product_variant_name for product_variant in product_variants],
            "product_variant_name",
            "product_variants",
        )
        if len({product_variant.operating_hours_per_system is None for product_variant in product_variants}) > 1:
            raise PydanticCustomError(
                "partial_operating_hours", "give operating_hours_per_system for every product variant or for none"
            )
        # the items' paths again, now that the product variants they may read are known
        incomplete = [
            item.item_name
            for item in info.data.get("items", [])
            if not complete_paths(item, "demand_rate", {"product_variants": product_variants})
        ]
        if incomplete:
            ways = ", or ".join(" + ".join(path) for path in ItemRawInput.INPUT_PATHS["demand_rate"].values())
            raise PydanticCustomError(
                "missing_input_path", "{names}: give {ways}", {"names": ", ".join(incomplete), "ways": ways}
            )
        return product_variants

    @field_validator("applications")
    @classmethod
    def _applications(
        cls, applications: list[ApplicationRawInput], info: ValidationInfo
    ) -> list[ApplicationRawInput]:
        again = repeated([f"{a.item_name} on {a.product_variant_name}" for a in applications])
        if again:
            raise PydanticCustomError(
                "repeated_application",
                "an item may be applied to a product variant only once; repeated: {names}",
                {"names": ", ".join(again)},
            )
        if "items" in info.data and "product_variants" in info.data:
            items = {item.item_name for item in info.data["items"]}
            product_variants = {
                product_variant.product_variant_name for product_variant in info.data["product_variants"]
            }
            unknown = sorted(
                {a.item_name for a in applications if a.item_name not in items}
                | {a.product_variant_name for a in applications if a.product_variant_name not in product_variants}
            )
            if unknown:
                raise PydanticCustomError(
                    "unknown_application_name",
                    "{names} are not on the items or product_variants sheet",
                    {"names": ", ".join(unknown)},
                )
        return applications

    def sheets(self) -> dict[str, list[ProductVariantRawInput]]:
        """The sheets an item's input path may read besides its own row."""
        return {"product_variants": self.product_variants}

    def installations(self) -> dict[str, list[tuple[ProductVariantRawInput, int, float]]]:
        """Per item, the product variants it is installed on with its
        quantity_per_system and application_share; an item without an
        applications row is installed once on every aircraft of every product
        variant."""
        product_variants = {
            product_variant.product_variant_name: product_variant for product_variant in self.product_variants
        }
        given: dict[str, list[tuple[ProductVariantRawInput, int, float]]] = {}
        for a in self.applications:
            given.setdefault(a.item_name, []).append(
                (product_variants[a.product_variant_name], a.quantity_per_system, a.application_share)
            )
        return {
            item.item_name: given.get(
                item.item_name, [(product_variant, 1, 1.0) for product_variant in self.product_variants]
            )
            for item in self.items
        }

    def demand_rate_from_path(self, item: ItemRawInput, path: str) -> float:
        """The item's demand rate per day over the fleet, from one complete path."""
        if path == "direct":
            return per_day(item.demand_rate, item.demand_rate_time_unit)
        installations = self.installations()[item.item_name]
        if path == "calendar":
            installed = math.fsum(
                quantity_per_system * share * product_variant.number_of_systems
                for product_variant, quantity_per_system, share in installations
            )
            mtbr = days(item.mtbr_calendar_time, item.mtbr_calendar_time_unit)
            if mtbr == 0:
                raise ValueError(f"{item.item_name}: mtbr_calendar_time is zero once converted to days")
            return installed / mtbr
        # the operating hours its installed units receive per day
        item_program = math.fsum(
            quantity_per_system
            * share
            * product_variant.number_of_systems
            * per_day(product_variant.operating_hours_per_system, product_variant.operating_hours_time_unit)
            for product_variant, quantity_per_system, share in installations
        )
        if path == "derived":
            return item_program / item.mtbr_hours
        return item_program * item.removals_per_1000_hours / 1000

    def path_checks(self) -> list[Check]:
        """Per item, which path gave the demand rate, and a warning for
        each other complete path more than 1% away or not computable."""
        checks = []
        for item in self.items:
            paths = complete_paths(item, "demand_rate", self.sheets())
            used = paths[0]
            chosen, *others = demand_rate_path_checks(
                item.item_name, paths, lambda path, item=item: self.demand_rate_from_path(item, path)
            )
            checks.append(chosen)
            hourly = [path for path in paths if path in PER_HOUR_PATHS]
            if hourly and used not in PER_HOUR_PATHS:
                checks.append(
                    Check(
                        "precompute",
                        item.item_name,
                        f"The {used} path gives the demand rate, and the {', '.join(hourly)} path counts it per "
                        "operating hour.",
                        "Its demand is taken as driven by operating hours: its backorders fall on the product variants by "
                        "the hours they operate (use factors).",
                        "info",
                    )
                )
            checks += others
        return checks


def resolve(raw: AircraftAvailabilityRawInput) -> AircraftAvailabilityInput:
    """Derive the model-ready input with every rate and time in days, and
    every application explicit. If omitted, an item's `max_stock_level` is
    Model 1's default horizon (at least its existing quantity), and `cost_cap`
    the cost of buying every item up to it."""
    items = []
    for item in raw.items:
        path = complete_path(item, "demand_rate", raw.sheets())
        demand_rate = raw.demand_rate_from_path(item, path)
        repair_turnaround_time = days(item.repair_turnaround_time, item.repair_turnaround_time_unit)
        lam_t = demand_rate * repair_turnaround_time
        if not math.isfinite(lam_t):
            raise ValueError(
                f"{item.item_name}: demand_rate * repair_turnaround_time is not a finite number "
                "once converted to a common time unit"
            )
        max_stock_level = item.max_stock_level
        if max_stock_level is None:
            max_stock_level = max(default_max_stock_level(lam_t), item.existing_quantity)
        items.append(
            {
                "item_name": item.item_name,
                "demand_rate": demand_rate,
                "repair_turnaround_time": repair_turnaround_time,
                "unit_price": item.unit_price,
                "max_stock_level": max_stock_level,
                "existing_quantity": item.existing_quantity,
                "start_at_pipeline_mean": item.start_at_pipeline_mean,
                "demand_per_operating_hour": per_operating_hour(item, raw.sheets()),
            }
        )
    cost_cap = raw.cost_cap
    if cost_cap is None:
        # at least one unit's price, for items that start at their horizon
        cost_cap = default_cost_cap(
            [(i["item_name"], i["max_stock_level"] - i["existing_quantity"], i["unit_price"]) for i in items]
        ) or min(i["unit_price"] for i in items)
    return AircraftAvailabilityInput(
        items=items,
        product_variants=[
            {
                "product_variant_name": product_variant.product_variant_name,
                "number_of_systems": product_variant.number_of_systems,
                "operating_hours_per_system": None
                if product_variant.operating_hours_per_system is None
                else per_day(product_variant.operating_hours_per_system, product_variant.operating_hours_time_unit),
            }
            for product_variant in raw.product_variants
        ],
        applications=[
            {
                "item_name": name,
                "product_variant_name": product_variant.product_variant_name,
                "quantity_per_system": quantity_per_system,
                "application_share": share,
            }
            for name, installations in raw.installations().items()
            for product_variant, quantity_per_system, share in installations
        ],
        cost_cap=cost_cap,
    )
