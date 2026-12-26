"""Time-unit conversion for raw (organization-facing) schema resolution.

Organizations report rates and durations in whatever unit they track (operating
hours, days, months, ...). Each model's `raw_schema.resolve()` uses these
helpers to normalize everything to a common time unit before computing the
model-ready inputs.
"""

from __future__ import annotations

from typing import Literal

TimeUnit = Literal["hour", "day", "week", "month", "year"]

_HOURS_PER_UNIT: dict[TimeUnit, float] = {
    "hour": 1.0,
    "day": 24.0,
    "week": 24.0 * 7,
    "month": 24.0 * 30.4375,  # average Gregorian month
    "year": 24.0 * 365.25,
}


def convert_duration(value: float, *, from_unit: TimeUnit, to_unit: TimeUnit) -> float:
    """Convert a duration (e.g. a repair time) from one time unit to another."""
    return value * _HOURS_PER_UNIT[from_unit] / _HOURS_PER_UNIT[to_unit]


def convert_rate(value: float, *, from_unit: TimeUnit, to_unit: TimeUnit) -> float:
    """Convert a "per from_unit" rate (e.g. removals/day) to "per to_unit"."""
    return value * _HOURS_PER_UNIT[to_unit] / _HOURS_PER_UNIT[from_unit]


def days(value: float, unit: TimeUnit) -> float:
    """A duration in `unit`, in days: the time unit every `resolve()` uses."""
    return convert_duration(value, from_unit=unit, to_unit="day")


def per_day(value: float, unit: TimeUnit) -> float:
    """A rate per `unit`, per day."""
    return convert_rate(value, from_unit=unit, to_unit="day")
