"""What several of Model 2's test files use."""

import math

import pytest

from logistics_optim.models.single_site_multi_lru import (
    LRUItem,
    SingleSiteMultiLRUInput,
    compute,
)


@pytest.fixture
def params() -> SingleSiteMultiLRUInput:
    return SingleSiteMultiLRUInput(
        items=[
            LRUItem(item_name="engine", demand_rate=2.0, repair_turnaround_time=1.5, unit_price=100.0, max_stock_level=20),
            LRUItem(item_name="pump", demand_rate=0.5, repair_turnaround_time=3.0, unit_price=250.0, max_stock_level=15),
            LRUItem(item_name="sensor", demand_rate=4.0, repair_turnaround_time=0.5, unit_price=20.0, max_stock_level=20),
        ],
        cost_cap=2000.0,
    )


@pytest.fixture(params=["sorted", "in turn", "by size"])
def way(request, monkeypatch):
    """Both ways `marginal_allocation` finds the purchases, and its own choice."""
    if request.param != "by size":
        monkeypatch.setattr(compute, "SORTED_FROM", 0 if request.param == "sorted" else math.inf)
