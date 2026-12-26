import sys

import pandas as pd
import pytest
from pandas.core.generic import NDFrame

from logistics_optim import tails
from logistics_optim.models import (
    depot_multi_site_multi_lru,
    depot_multi_site_multi_lru_multi_sru,
    depot_multi_site_single_lru,
    depot_multi_site_single_lru_multi_sru,
)


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize(
    "model",
    [
        depot_multi_site_single_lru,
        depot_multi_site_single_lru_multi_sru,
        depot_multi_site_multi_lru,
        depot_multi_site_multi_lru_multi_sru,
    ],
)
def test_the_pandas_objects_a_core_table_builds_do_not_grow_with_its_loops(monkeypatch, model, raised):
    """Every loop runs over more depot stocks, SRU solutions or allocations with a larger budget."""
    spec = model.SPEC
    params = spec.resolve(spec.example)
    counts = []
    original = NDFrame.__init__

    def counted(self, *args, **keywords):
        counts[-1] += 1
        original(self, *args, **keywords)

    monkeypatch.setattr(NDFrame, "__init__", counted)
    rows = []
    for share in (0.2, 0.4):
        counts.append(0)
        rows.append(len(spec.core_table(params.model_copy(update={"cost_cap": params.cost_cap * share}), raised_precision=raised)))

    assert rows[1] > rows[0] > 1
    assert counts[0] == counts[1] > 0


@pytest.mark.parametrize(
    ("model", "shares"),
    [
        (depot_multi_site_single_lru, (0.2, 0.4)),
        (depot_multi_site_single_lru_multi_sru, (0.2, 0.4)),
        (depot_multi_site_multi_lru, (0.2, 0.4)),
        # once a depot stock gains nothing, a family computes one more group of tables, the least its later ones can
        # have: at 0.2 of the budget only one of the two families comes to that, from 0.4 on both do
        (depot_multi_site_multi_lru_multi_sru, (0.4, 0.8)),
    ],
)
def test_the_calls_that_compute_backorder_tables_do_not_grow_with_the_loops(monkeypatch, model, shares):
    """In doubles, the tables of every depot stock and SRU solution are computed together."""
    spec = model.SPEC
    params = spec.resolve(spec.example).model_copy(update={"number_of_systems": None})
    counts = []

    def counted(function):
        def call(*arguments, **keywords):
            counts[-1] += 1
            return function(*arguments, **keywords)

        return call

    # wherever a module of the package holds one of them, `tails` itself for the first alone, which the models
    # reach through `grouped_backorders`
    monkeypatch.setattr(tails, "pipeline_backorders", counted(tails.pipeline_backorders))
    for name in ("poisson_backorder_moments", "negative_binomial_backorder_moments", "backorder_moments"):
        original = getattr(tails, name)
        for module in [module for path, module in sys.modules.items() if path.startswith("logistics_optim.")]:
            if module is not tails and getattr(module, name, None) is original:
                monkeypatch.setattr(module, name, counted(original))
    rows = []
    for share in shares:
        counts.append(0)
        rows.append(len(spec.core_table(params.model_copy(update={"cost_cap": params.cost_cap * share}))))

    assert rows[1] > rows[0] > 1
    assert counts[0] == counts[1] > 0


@pytest.mark.parametrize("raised", [False, True])
@pytest.mark.parametrize("model", [depot_multi_site_single_lru, depot_multi_site_single_lru_multi_sru])
def test_systems_down_has_a_plain_index_of_the_tables_labels(model, raised):
    spec = model.SPEC
    params = spec.resolve(spec.example)
    params = params.model_copy(update={"cost_cap": params.cost_cap * 0.2})
    table = spec.core_table(params).reset_index(drop=True).rename_axis("row")

    index = model.systems_down(params, table, raised_precision=raised).index

    assert type(table.index) is pd.RangeIndex and type(index) is pd.Index
    assert index.tolist() == table.index.tolist() and index.name == "row"
