"""What several of Model 1's test files use."""

import math
from decimal import Decimal, localcontext

import pandas as pd
import pytest

from logistics_optim.models.single_site_single_lru import SingleSiteSingleLRUInput


@pytest.fixture
def params() -> SingleSiteSingleLRUInput:
    return SingleSiteSingleLRUInput(
        demand_rate=2.0,
        repair_turnaround_time=1.5,
        unit_price=100.0,
        max_stock_level=20,
        item_name="engine",
    )


def paper_recursion(lam_t: float, s_max: int) -> pd.DataFrame:
    """Recursions (1.5), (1.7), (1.11) and (1.18) as printed, in 80-digit arithmetic so that
    neither exp(-lambda*T) nor the repeated subtractions lose anything."""
    with localcontext() as context:
        context.prec = 80
        lam = Decimal(lam_t)
        p = [(-lam).exp()]
        r = [1 - p[0]]
        ebo = [lam]
        vbo = [lam]
        for s in range(s_max):
            p.append(lam * p[s] / (s + 1))
            r.append(r[s] - p[s + 1])
            ebo.append(ebo[s] - r[s])
            vbo.append(vbo[s] - (ebo[s] + ebo[s + 1]) * (1 - r[s]))
        columns = {"p": p, "backorder_prob": r, "expected_backorders": ebo, "backorder_variance": vbo}
        return pd.DataFrame({name: [float(v) for v in values] for name, values in columns.items()})


def beyond_doubles(lam_t: float, max_stock_level: int | None = None) -> SingleSiteSingleLRUInput:
    if max_stock_level is None:
        max_stock_level = math.ceil(lam_t + 10 * math.sqrt(lam_t) + 10)
    return SingleSiteSingleLRUInput(
        demand_rate=lam_t, repair_turnaround_time=1.0, unit_price=1.0, max_stock_level=max_stock_level, item_name="pump"
    )
