import pandas as pd
import pytest
from raw_examples import RAW_EXAMPLES

from logistics_optim.eligibility import check_eligibility, read_frames
from logistics_optim.registry import get_model, list_models
from logistics_optim.tabular import MissingInput, TabularInputError

MODEL_2 = get_model("single_site_multi_lru").tabular


def by_model(frames: dict[str, pd.DataFrame]) -> dict:
    return {result.model.name: result for result in check_eligibility(frames)}


def three_items() -> pd.DataFrame:
    return MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])["items"]


def test_one_complete_item_runs_model_1_but_not_model_2():
    results = by_model({"items": three_items().iloc[:1]})

    assert results["single_site_single_lru"].can_run
    multi = results["single_site_multi_lru"]
    assert not multi.can_run
    assert multi.missing == ()
    assert [(p.sheet, p.row, p.kind) for p in multi.problems] == [("items", None, "too_short")]
    assert str(multi.problems[0]) == "items: expected at least 2 rows, found 1"


def test_several_complete_items_run_model_2_but_not_model_1():
    results = by_model({"items": three_items()})

    assert results["single_site_multi_lru"].can_run
    single = results["single_site_single_lru"]
    assert single.missing == ()
    assert [p.kind for p in single.problems] == ["row_count"]


def test_incomplete_input_path_lists_what_each_alternative_still_needs():
    items = three_items()
    items.loc[1, "mtbr_hours"] = None
    items.loc[0, ["mtbr_hours", "number_of_systems"]] = None

    multi = by_model({"items": items})["single_site_multi_lru"]

    assert not multi.can_run
    assert multi.problems == ()
    assert multi.missing == (
        MissingInput(
            "items",
            "demand_rate",
            (
                ("demand_rate",),
                ("mtbr_hours", "number_of_systems"),
                ("mtbr_calendar_time", "number_of_systems"),
                ("removals_per_1000_hours", "number_of_systems"),
            ),
            (0,),
        ),
        # number_of_systems is there: one more column completes a path
        MissingInput(
            "items",
            "demand_rate",
            (("demand_rate",), ("mtbr_hours",), ("mtbr_calendar_time",), ("removals_per_1000_hours",)),
            (1,),
        ),
    )


def test_missing_required_columns_are_grouped_over_rows():
    items = three_items().drop(columns="unit_price")

    multi = by_model({"items": items})["single_site_multi_lru"]

    assert multi.missing == (MissingInput("items", "unit_price", (("unit_price",),), (0, 1, 2)),)
    assert multi.problems == ()


def test_invalid_values_are_reported_apart_from_missing_data():
    items = three_items()
    items.loc[0, "unit_price"] = -1.0
    items.loc[1, "repair_turnaround_time"] = None
    # the third example item gives demand_rate directly; completing another path too is accepted
    items.loc[2, ["operating_hours_per_system", "mtbr_hours", "number_of_systems"]] = [6.0, 80.0, 40]

    multi = by_model({"items": items})["single_site_multi_lru"]

    assert multi.missing == (MissingInput("items", "repair_turnaround_time", (("repair_turnaround_time",),), (1,)),)
    assert [(p.row, p.column, p.kind) for p in multi.problems] == [
        (0, "unit_price", "greater_than"),
    ]


def test_no_data_at_all_reports_every_required_input_without_rows():
    results = by_model({})

    for result in results.values():
        assert not result.can_run
        assert all(m.rows is None for m in result.missing)
    for name in ("single_site_single_lru", "single_site_multi_lru"):
        assert {m.target for m in results[name].missing} == {"repair_turnaround_time", "unit_price", "demand_rate"}
    assert {(m.sheet, m.target) for m in results["depot_multi_site_single_lru"].missing} == {
        ("items", "repair_turnaround_time"),
        ("items", "unit_price"),
        ("sites", "site_name"),
        ("sites", "demand_rate"),
        ("settings", "transit_time_site_to_depot"),
        ("settings", "transit_time_depot_to_site"),
    }
    assert {(m.sheet, m.target) for m in results["single_site_single_lru_multi_sru"].missing} == {
        ("items", "repair_turnaround_time_sru_in_stock"),
        ("items", "unit_price"),
        ("srus", "sru_name"),
        ("srus", "unit_price"),
        ("srus", "repair_turnaround_time"),
        ("srus", "demand_rate"),
    }
    assert {(m.sheet, m.target) for m in results["depot_multi_site_single_lru_multi_sru"].missing} == {
        ("items", "repair_turnaround_time_sru_in_stock"),
        ("items", "unit_price"),
        ("sites", "site_name"),
        ("sites", "demand_rate"),
        ("srus", "sru_name"),
        ("srus", "unit_price"),
        ("srus", "repair_turnaround_time"),
        ("srus", "demand_rate"),
        ("settings", "transit_time_site_to_depot"),
        ("settings", "transit_time_depot_to_site"),
    }
    assert {(m.sheet, m.target) for m in results["depot_single_site_multi_lru_operating_program"].missing} == {
        ("items", "item_name"),
        ("items", "unit_price"),
        ("items", "removals_per_operating_hour"),
        ("items", "depot_repair_share"),
        ("items", "site_repair_turnaround_time"),
        ("items", "order_and_shipping_time"),
        ("items", "depot_repair_and_transit_time"),
        ("operating_program", "from_day"),
        ("operating_program", "operating_hours_per_day"),
        ("settings", "evaluation_day"),
        ("settings", "number_of_systems"),
    }
    demand_rate = next(m for m in results["single_site_single_lru"].missing if m.target == "demand_rate")
    assert demand_rate.alternatives == (
        ("demand_rate",),
        ("operating_hours_per_system", "mtbr_hours", "number_of_systems"),
        ("mtbr_calendar_time", "number_of_systems"),
        ("operating_hours_per_system", "removals_per_1000_hours", "number_of_systems"),
    )


@pytest.mark.parametrize("empty_first", [True, False])
def test_nothing_is_concluded_from_a_sheet_that_occurs_twice(empty_first):
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    items, empty = frames["items"], frames["items"].iloc[:0]
    first, second = (empty, items) if empty_first else (items, empty)

    results = by_model(frames | {"items": first, " Items": second})

    for result in results.values():
        assert not [m for m in result.missing if m.sheet == "items"]
        assert [(p.sheet, p.kind) for p in result.problems] == [("items", "duplicate_sheet")]
    assert by_model(frames | {"items": first, " Items": second})["single_site_multi_lru"].missing == ()


def test_nothing_is_concluded_from_a_column_that_occurs_twice():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    frames["items"]["Unit_Price "] = frames["items"]["unit_price"]
    frames["items"]["unit_price"] = None

    results = by_model(frames)

    for result in results.values():
        assert not [m for m in result.missing if m.sheet == "items"]
        assert [(p.column, p.kind) for p in result.problems] == [("unit_price", "duplicate_column")]
    assert results["single_site_multi_lru"].missing == ()


@pytest.mark.parametrize("drop", [[], ["mtbr_hours"], ["unit_price"], ["mtbr_hours", "unit_price", "repair_turnaround_time"]])
def test_missing_inputs_agree_with_validation(drop):
    items = three_items().iloc[:2].drop(columns=drop)

    missing = MODEL_2.missing_inputs({"items": items})
    try:
        MODEL_2.from_frames({"items": items})
        missing_kinds = set()
    except TabularInputError as error:
        missing_kinds = {p.kind for p in error.problems}

    assert bool(missing) == bool(missing_kinds)
    assert missing_kinds <= {"missing", "missing_input_path"}


MODEL_3 = get_model("depot_multi_site_single_lru").tabular


def combined_template() -> dict[str, list[str]]:
    """Every registered model's sheets and columns in one set of tables."""
    columns: dict[str, list[str]] = {}
    for spec in list_models():
        for sheet, frame in spec.tabular.template_frames().items():
            columns.setdefault(sheet, [])
            columns[sheet] += [c for c in frame.columns if c not in columns[sheet]]
    return columns


@pytest.mark.parametrize("spec", list_models(), ids=lambda spec: spec.name)
def test_each_example_in_the_combined_template_can_run_and_is_read_back(spec):
    frames = spec.tabular.to_frames(spec.example)
    combined = {sheet: frames.get(sheet, pd.DataFrame()).reindex(columns=c) for sheet, c in combined_template().items()}

    assert by_model(combined)[spec.name].can_run
    assert read_frames(spec, combined) == spec.example


def test_read_frames_ignores_another_models_column_whatever_its_case():
    frames = MODEL_2.to_frames(RAW_EXAMPLES["single_site_multi_lru"])
    frames["settings"]["Transit_Time_Depot_To_Site "] = 2.0

    assert by_model(frames)["single_site_multi_lru"].can_run
    assert read_frames(get_model("single_site_multi_lru"), frames) == RAW_EXAMPLES["single_site_multi_lru"]


def test_one_workbook_runs_model_1_and_model_3_side_by_side():
    model_3 = MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"])
    model_1 = get_model("single_site_single_lru").tabular.to_frames(RAW_EXAMPLES["single_site_single_lru"])
    # Model 1's item row, demand rate and all, with Model 3's sites and settings
    results = by_model(model_1 | {"sites": model_3["sites"], "settings": model_3["settings"]})

    assert results["single_site_single_lru"].can_run
    assert results["depot_multi_site_single_lru"].can_run
    model_2 = results["single_site_multi_lru"]
    assert [(p.sheet, p.kind) for p in model_2.problems] == [("items", "too_short")]


def test_model_3s_items_sheet_lacks_only_the_demand_rate_for_model_1():
    results = by_model(MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"]))

    assert results["depot_multi_site_single_lru"].can_run
    model_1 = results["single_site_single_lru"]
    assert model_1.problems == ()
    assert [(m.sheet, m.target, m.rows) for m in model_1.missing] == [("items", "demand_rate", (0,))]


def test_a_column_no_model_reads_is_still_reported():
    frames = MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"])
    frames["settings"]["transit_time_depot_to_bsae"] = 2.0

    results = by_model(frames)

    for name in ("single_site_multi_lru", "depot_multi_site_single_lru"):
        assert [(p.sheet, p.column, p.kind) for p in results[name].problems if p.kind == "unknown_column"] == [
            ("settings", "transit_time_depot_to_bsae", "unknown_column")
        ]
    assert not [p for p in results["single_site_single_lru"].problems if p.kind == "unknown_column"]
    with pytest.raises(TabularInputError) as caught:
        read_frames(get_model("depot_multi_site_single_lru"), frames)
    assert [p.column for p in caught.value.problems] == ["transit_time_depot_to_bsae"]


MODEL_4 = get_model("single_site_single_lru_multi_sru").tabular


def test_one_workbook_runs_model_1_and_model_4_on_the_same_item_row():
    model_4 = MODEL_4.to_frames(RAW_EXAMPLES["single_site_single_lru_multi_sru"])
    model_1 = get_model("single_site_single_lru").tabular.to_frames(RAW_EXAMPLES["single_site_single_lru"])
    # Model 1's item row gives the LRU's demand rate the SRUs' shares need, and Model 4 reads a repair time of its own
    model_1["items"]["repair_turnaround_time_sru_in_stock"] = 3.0
    results = by_model(model_1 | {"srus": model_4["srus"], "settings": model_4["settings"]})

    assert results["single_site_single_lru"].can_run
    assert results["single_site_single_lru_multi_sru"].can_run
    assert read_frames(get_model("single_site_single_lru_multi_sru"), model_1 | model_4).srus == (
        RAW_EXAMPLES["single_site_single_lru_multi_sru"].srus
    )


def test_srus_given_by_share_without_the_lrus_rate_are_a_problem_not_missing_data():
    frames = MODEL_4.to_frames(RAW_EXAMPLES["single_site_single_lru_multi_sru"])
    frames["items"] = frames["items"].drop(columns=["operating_hours_per_system", "mtbr_hours"])

    result = by_model(frames)["single_site_single_lru_multi_sru"]

    assert not result.can_run
    assert result.missing == ()
    assert [(p.sheet, p.row, p.kind) for p in result.problems] == [("srus", None, "missing_lru_demand_rate")]
    assert str(result.problems[0]) == (
        "srus: compressor, turbine give share_of_lru_removals, which needs the LRU's demand rate on the items sheet"
    )


def test_model_3s_workbook_lacks_the_srus_for_model_4():
    result = by_model(MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"]))["single_site_single_lru_multi_sru"]

    assert [(p.sheet, p.kind) for p in result.problems] == [("srus", "too_short")]
    assert {(m.sheet, m.target, m.rows) for m in result.missing} == {
        ("items", "repair_turnaround_time_sru_in_stock", (0,)),
        *(("srus", target, None) for target in ("sru_name", "unit_price", "repair_turnaround_time", "demand_rate")),
    }


MODEL_5 = get_model("depot_multi_site_single_lru_multi_sru")
TURNAROUND, SRU_IN_STOCK = "repair_turnaround_time", "repair_turnaround_time_sru_in_stock"


def test_one_workbook_has_a_repair_time_for_the_models_with_srus_and_one_for_those_without():
    frames = MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"])
    frames["srus"] = MODEL_4.to_frames(RAW_EXAMPLES["single_site_single_lru_multi_sru"])["srus"]
    frames["items"] = frames["items"].assign(**{TURNAROUND: 11.0, SRU_IN_STOCK: 3.0})

    results = by_model(frames)
    for name, column, days in (("depot_multi_site_single_lru", TURNAROUND, 11.0), (MODEL_5.name, SRU_IN_STOCK, 3.0)):
        assert results[name].can_run
        spec = get_model(name)
        raw = read_frames(spec, frames)
        assert getattr(raw.items[0], column) == getattr(spec.resolve(raw), column) == days


@pytest.mark.parametrize(
    ("given", "lacking", "runs", "lacks"),
    [
        (TURNAROUND, SRU_IN_STOCK, "depot_multi_site_single_lru", "depot_multi_site_single_lru_multi_sru"),
        (SRU_IN_STOCK, TURNAROUND, "depot_multi_site_single_lru_multi_sru", "depot_multi_site_single_lru"),
    ],
)
def test_a_workbook_with_one_of_the_two_repair_times_lacks_the_other(given, lacking, runs, lacks):
    frames = MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"])
    frames["srus"] = MODEL_4.to_frames(RAW_EXAMPLES["single_site_single_lru_multi_sru"])["srus"]
    frames["items"] = frames["items"].drop(columns=[TURNAROUND, f"{TURNAROUND}_unit"]).assign(**{given: 3.0})

    results = by_model(frames)

    assert results[runs].can_run
    assert not results[lacks].can_run
    assert results[lacks].missing == (MissingInput("items", lacking, ((lacking,),), (0,)),)
    assert results[lacks].problems == ()


def test_model_3s_and_model_4s_workbooks_together_run_model_5():
    """Model 3's items with Model 5's own repair time, sites and settings
    (its approximation included), and Model 4's SRUs, their shares now of
    the sites' demand rates added up."""
    model_3 = MODEL_3.to_frames(RAW_EXAMPLES["depot_multi_site_single_lru"])
    model_4 = MODEL_4.to_frames(RAW_EXAMPLES["single_site_single_lru_multi_sru"])
    model_3["items"]["repair_turnaround_time_sru_in_stock"] = 3.0
    frames = model_3 | {"srus": model_4["srus"]}

    results = by_model(frames)

    assert results["depot_multi_site_single_lru"].can_run
    assert results["depot_multi_site_single_lru_multi_sru"].can_run
    raw = read_frames(MODEL_5, frames)
    # Model 3's sites, with no price of their own: the item's unit_price
    assert [site.model_dump(exclude={"unit_price"}) for site in raw.sites] == [
        site.model_dump() for site in RAW_EXAMPLES["depot_multi_site_single_lru"].sites
    ]
    assert {site.unit_price for site in raw.sites} == {None} and raw.depot_unit_price is None
    assert [sru.model_dump() for sru in raw.srus] == [
        sru.model_dump() for sru in RAW_EXAMPLES["single_site_single_lru_multi_sru"].srus
    ]
    params = MODEL_5.resolve(raw)
    lru_rate = sum(site.demand_rate for site in params.sites)
    assert params.srus[0].demand_rate == pytest.approx(0.5 * lru_rate)
    unit_price = RAW_EXAMPLES["depot_multi_site_single_lru"].items[0].unit_price
    assert {params.depot_unit_price, *(site.unit_price for site in params.sites)} == {unit_price}


def test_model_4s_workbook_lacks_the_sites_and_transit_times_for_model_5():
    result = by_model(MODEL_4.to_frames(RAW_EXAMPLES["single_site_single_lru_multi_sru"]))[
        "depot_multi_site_single_lru_multi_sru"
    ]

    assert [(p.sheet, p.kind) for p in result.problems] == [("sites", "too_short")]
    assert {(m.sheet, m.target, m.rows) for m in result.missing} == {
        ("sites", "site_name", None),
        ("sites", "demand_rate", None),
        ("settings", "transit_time_site_to_depot", (0,)),
        ("settings", "transit_time_depot_to_site", (0,)),
    }


@pytest.mark.parametrize("applications", ["absent", "empty"])
def test_a_sheet_the_model_can_do_without_is_not_missing(applications):
    # an item without an applications row is installed once on every aircraft
    spec = get_model("single_site_multi_lru_aircraft_availability")
    frames = spec.tabular.to_frames(spec.example)
    given = frames.pop("applications")
    if applications == "empty":
        frames["applications"] = given.iloc[:0]

    result = by_model(frames)[spec.name]

    assert result.missing == ()
    assert result.can_run
    assert read_frames(spec, frames).applications == []


@pytest.mark.parametrize("name", ["depot_multi_site_multi_lru", "depot_multi_site_multi_lru_multi_sru"])
@pytest.mark.parametrize("site_stocks", ["absent", "empty"])
def test_no_site_stocks_is_not_missing_and_one_without_its_site_is(name, site_stocks):
    spec = get_model(name)
    frames = spec.tabular.to_frames(spec.example)
    given = frames.pop("site_stocks")
    if site_stocks == "empty":
        frames["site_stocks"] = given

    assert spec.tabular.missing_inputs(frames) == []
    result = by_model(frames)[name]
    assert result.missing == () and result.can_run

    row = {"item_name": spec.example.items[0].item_name, "existing_quantity": 2}
    result = by_model(frames | {"site_stocks": pd.DataFrame([row])})[name]
    assert [(m.sheet, m.target, m.rows) for m in result.missing] == [("site_stocks", "site_name", (0,))]


def test_the_existing_quantity_of_model_2s_items_is_ignored_by_the_models_that_read_the_depots():
    spec = get_model("depot_multi_site_multi_lru")
    frames = spec.tabular.to_frames(spec.example)
    frames["items"]["existing_quantity"] = 4

    assert read_frames(spec, frames) == spec.example
    assert by_model(frames)[spec.name].can_run
