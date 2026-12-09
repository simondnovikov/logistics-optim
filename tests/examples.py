"""One valid raw input per model, keyed by model name, for the registry and
tabular tests. `test_registry.py` fails if a model has no entry here."""

from pydantic import BaseModel

from logistics_optim.models.single_base_multi_lru import SingleBaseMultiLRURawInput
from logistics_optim.models.single_base_single_lru import SingleBaseSingleLRURawInput


def _item(name: str, mtbr_hours: float, mean_repair_time: float, unit_cost: float) -> SingleBaseSingleLRURawInput:
    return SingleBaseSingleLRURawInput(
        number_of_systems=40,
        utilization_per_system=6.0,
        mtbr_hours=mtbr_hours,
        mean_repair_time=mean_repair_time,
        unit_cost=unit_cost,
        item_name=name,
    )


RAW_EXAMPLES: dict[str, BaseModel] = {
    "single_base_single_lru": _item("hydraulic_pump", 120.0, 10.0, 8500.0),
    "single_base_multi_lru": SingleBaseMultiLRURawInput(
        items=[
            _item("hydraulic_pump", 120.0, 10.0, 8500.0),
            _item("avionics_module", 240.0, 5.0, 3000.0),
            SingleBaseSingleLRURawInput(
                arrival_rate=21.0,
                arrival_rate_time_unit="week",
                mean_repair_time=48.0,
                mean_repair_time_unit="hour",
                unit_cost=500.0,
                item_name="sensor_pod",
            ),
        ],
        cost_cap=500_000.0,
        number_of_systems=40,
    ),
}
