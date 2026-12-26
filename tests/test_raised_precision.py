import pytest

from logistics_optim.registry import get_model

# each model's example bought far past its pipelines, where a depot's or an SRU's backorders, and with them
# the excess of a negative binomial pipeline's variance over its mean, fall to 1e-40 and below
DEEP = {
    "single_site_multi_lru": {"cost_cap": 1e9},
    "depot_multi_site_single_lru": {"cost_cap": 1_150_000.0},
    "depot_multi_site_single_lru_lateral": {"cost_cap": 1_150_000.0},
    "depot_multi_site_multi_lru": {"max_stock_level": 100, "cost_cap": 1e9},
    "single_site_single_lru_multi_sru": {"cost_cap": 2_500_000.0},
    "depot_multi_site_single_lru_multi_sru": {"cost_cap": 3_500_000.0},
    "depot_single_site_multi_lru_operating_program": {"max_stock_level": 70, "cost_cap": 1e9},
    "depot_multi_site_multi_lru_multi_sru": {"max_item_cost": 3e6, "cost_cap": 4.5e6},
}


@pytest.mark.parametrize("name", list(DEEP))
def test_raised_precision_gives_the_values_of_doubles_however_deep_the_stock(name):
    spec = get_model(name)
    params = spec.resolve(spec.example)
    update = dict(DEEP[name])
    for horizon in ("max_stock_level", "max_item_cost"):
        if horizon in update:
            top = update.pop(horizon)
            update["items"] = [item.model_copy(update={horizon: top}) for item in params.items]
    params = params.model_copy(update=update)

    doubles = spec.core_table(params)
    raised = spec.core_table(params, raised_precision=True)

    # far past the pipelines the decimals' residue decides what is bought: the stocks both tables have
    stock = [column for column in doubles.columns if column.startswith(("stock_level", "depot_stock"))]
    values = ["expected_backorders", "availability"]
    both = doubles[[*stock, *values]].merge(raised[[*stock, *values]], on=stock, suffixes=("", "_raised"))
    assert len(both) > 0.4 * len(doubles)
    for column in values:
        known = both[column].notna()
        assert both[f"{column}_raised"][known].tolist() == pytest.approx(both[column][known].tolist(), rel=1e-12, abs=1e-13)
    assert (raised["expected_backorders"] > -1e-40).all()
    if name != "depot_multi_site_single_lru_lateral":
        assert (raised["availability"].dropna() <= 1).all()
