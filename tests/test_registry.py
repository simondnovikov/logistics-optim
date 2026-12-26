import importlib
import pkgutil

import pytest
from matplotlib.figure import Figure
from pydantic import ValidationError
from raw_examples import RAW_EXAMPLES

import logistics_optim.models
from logistics_optim.registry import get_model, list_models

SPECS = {spec.name: spec for spec in list_models()}


def test_every_model_subpackage_is_registered_under_its_own_name():
    subpackages = {m.name for m in pkgutil.iter_modules(logistics_optim.models.__path__) if m.ispkg}
    assert set(SPECS) == subpackages
    assert set(RAW_EXAMPLES) == subpackages


def test_get_model_returns_the_spec_and_rejects_unknown_names():
    assert get_model("single_site_single_lru") is SPECS["single_site_single_lru"]
    with pytest.raises(KeyError, match="unknown model"):
        get_model("no_such_model")


@pytest.mark.parametrize(
    "name",
    [
        "single_base_single_lru",
        "single_base_multi_lru",
        "single_base_single_lru_multi_sru",
        "single_base_multi_lru_aircraft_availability",
        "depot_multi_base_single_lru",
        "depot_multi_base_single_lru_lateral",
        "depot_multi_base_single_lru_multi_sru",
        "depot_multi_base_multi_lru",
        "depot_multi_base_multi_lru_multi_sru",
        "depot_single_base_multi_lru_flying_program",
    ],
)
def test_the_names_the_packages_had_before_version_0_33_0_are_gone(name):
    with pytest.raises(KeyError, match="unknown model"):
        get_model(name)
    # a module of the package, since a folder that git left behind for its `__pycache__` can itself be imported
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"logistics_optim.models.{name}.schema")


def test_title_is_the_readme_heading():
    assert SPECS["single_site_single_lru"].title == "Model 1: single site, single LRU"
    assert SPECS["single_site_multi_lru"].title == "Model 2: one site, several LRU"
    assert SPECS["depot_multi_site_single_lru"].title == "Model 3: a central depot and several sites, one LRU"
    assert SPECS["single_site_single_lru_multi_sru"].title == "Model 4: one site, one LRU, several SRU"
    assert SPECS["depot_multi_site_single_lru_multi_sru"].title == (
        "Model 5: a central depot and several sites, one LRU, several SRU"
    )
    assert SPECS["depot_single_site_multi_lru_operating_program"].title == (
        "Model 9: readiness on day T under a time-varying operating program"
    )
    assert SPECS["depot_multi_site_single_lru_lateral"].title == (
        "Model 6: a central depot and several sites, one LRU, lateral supply between sites"
    )
    assert SPECS["finite_fleet_repair_channels"].title == (
        "Model 7: a finite fleet with finite repair channels at the site and the depot"
    )
    assert SPECS["single_site_multi_lru_aircraft_availability"].title == (
        "Model 8: aircraft availability over several LRU (the Aircraft Availability Model)"
    )
    assert SPECS["depot_multi_site_multi_lru"].title == "Model 10: a central depot and several sites, several LRU"
    assert SPECS["depot_multi_site_multi_lru_multi_sru"].title == (
        "Model 11: a central depot and several sites, several LRU, each with its SRUs"
    )


@pytest.mark.parametrize("name", sorted(SPECS))
def test_spec_pointers_run_the_model_end_to_end(name):
    spec = SPECS[name]
    raw = RAW_EXAMPLES[name]
    assert isinstance(raw, spec.raw_input)

    params = spec.resolve(raw)
    assert isinstance(params, spec.final_input)

    precomputed = spec.precompute(raw, params)
    table = spec.core_table(params)
    assert {"cumulative_cost", "expected_backorders", "availability"} <= set(table.columns)
    # a model whose computation needs the fleet size (Model 7's and Model 9's) cannot leave it out; Model 8's fleet is
    # its product variants' aircraft, a property that is always given
    fields = spec.final_input.model_fields
    if "number_of_systems" in fields and not fields["number_of_systems"].is_required():
        assert "availability" not in spec.core_table(params.model_copy(update={"number_of_systems": None})).columns
    assert len(table) <= spec.table_rows(params)
    assert precomputed and all(check.stage == "precompute" for check in precomputed)
    postchecked = spec.postcheck(params, table)
    assert postchecked and all(check.stage == "postcheck" for check in postchecked)

    raised = spec.core_table(params, raised_precision=True)
    checks = spec.postcheck(params, raised, raised_precision=True)
    # Model 6's 1 - EBO / N can fall below 0 (its backorders are unbounded), and its example's cheapest row
    # does; Model 9's 1 - ENMCS / N can too (down to -1 / N), but its example does not
    below_zero = [check for check in checks if check.finding.startswith("availability is below 0")]
    assert [check.level for check in checks if check not in below_zero] == ["info"]
    assert (len(below_zero) == 1) == (raised["availability"] < 0).any()
    assert (len(below_zero) == 1) == (name == "depot_multi_site_single_lru_lateral")

    baskets = spec.availability_baskets(table, [0.80, 0.90, 0.95])
    assert list(baskets.index) == [0.80, 0.90, 0.95]
    assert (baskets["achieved_availability"] >= baskets.index).all()

    assert spec.plots
    for plot in spec.plots.values():
        assert isinstance(plot(table), Figure)


def test_input_paths_match_what_the_validator_accepts():
    raw_input = SPECS["single_site_single_lru"].raw_input
    required = {"repair_turnaround_time": 10.0, "unit_price": 8500.0}
    values = {
        "demand_rate": 2.0,
        "operating_hours_per_system": 6.0,
        "mtbr_hours": 120.0,
        "number_of_systems": 40,
        "mtbr_calendar_time": 20.0,
        "removals_per_1000_hours": 8.0,
    }

    (paths,) = raw_input.INPUT_PATHS.values()
    for columns in paths.values():
        raw_input(**required, **{column: values[column] for column in columns})
        for dropped in columns:
            with pytest.raises(ValidationError):
                raw_input(**required, **{c: values[c] for c in columns if c != dropped})
    # every path complete is accepted too: the first one is used
    raw_input(**required, **values)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_table_rows_takes_the_precision_and_bounds_the_examples_table_at_it(name):
    spec = SPECS[name]
    params = spec.resolve(spec.example)

    for raised_precision in (False, True):
        rows = spec.table_rows(params, raised_precision=raised_precision)
        assert len(spec.core_table(params, raised_precision=raised_precision)) <= rows
