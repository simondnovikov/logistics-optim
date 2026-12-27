"""The four largest models: every name that could be imported from their `compute` at version 0.33.0, when it held
all of the model, still can be. Some of what it defined is in files beside it."""

import pytest

from logistics_optim.models import (
    depot_multi_site_single_lru,
    depot_multi_site_single_lru_multi_sru,
    depot_single_site_multi_lru_operating_program,
    single_site_multi_lru_aircraft_availability,
)

# what `compute` defined and what it imported from this package
NAMES = {
    depot_multi_site_single_lru: """
        _basket_for_availability_targets _curve_table _curves_of _depot_backorders _depot_input _doubling_runs
        _first_run _fixed_depot_curve _fleet _in_order_of_stock _least_at_each_stock _least_backorders
        _least_stocks _most_held _pipeline_moments _pipelines _restricted_curves _site_backorders _site_columns
        _site_tables_work _with_boundary after_start allocation_work analytic_efficient_curve
        approximation_check as_work availability_findings availability_work backorder_columns BACKORDER_ROUNDING
        backorder_table Backorders basket_for_availability_targets basket_for_target Check check_computable
        check_finite_product check_pipelines_computable COLLINEAR_TOLERANCE Columns columns_table
        COST_CAP_TOLERANCE Curve CURVE_WORK decimal_context decimal_fleet_systems_down_at
        decimal_log_negative_binomial DECIMAL_TABLE_ROW_WORK DEPOT depot_demand_rate DEPOT_STOCK depot_table
        depot_time DepotMultiSiteSingleLRUInput distinct_sites Distribution efficient_curve empty_findings
        empty_pipeline_columns empty_pipeline_table FewestBackorders finite_or_inf fixed_depot_solutions
        fleet_systems_at fleet_systems_down_work grouped_backorders insert_availability ItemStart
        least_backorders least_levels least_site_backorders LEVEL_BEYOND_WORK levels_beyond marginal_allocation
        max_total_stock most_relative_excess most_variance_excess negative_binomial_backorder_moments
        negative_binomial_columns negative_binomial_table no_start out_of_range pay_for_start
        pipeline_distribution pipeline_means pipeline_moments pipeline_precision_checks pipeline_start
        PipelineStart POINT_WORK pooled_units_checks postcheck postcheck_findings precision_checks precompute
        raised_precision_needed restricted_curves rounded_sum rounding_checks ROUNDING_ULPS rows_by_value
        share_up_availability SingleSiteSingleLRUInput Site site_pipeline_bounds site_pipelines site_tables
        SITE_WORK southwest_boundary start_checks starting_stocks STEP_COLUMNS SUMMED_ROW_WORK systems_down
        table_rows table_work TOTAL_STOCK variance_below_mean VARIANCE_TOLERANCE work
    """,
    depot_multi_site_single_lru_multi_sru: """
        _availability_terms _columns _concatenated _default_checks _depot_backorders _depot_curve _depot_curves
        _depot_lru_columns _depot_pipeline_time _depot_table_work _every_point_work _fleet _least_at_each_cost
        _least_backorders _least_means _least_stocks _lru_cost _most_site_spares _of_srus _one_lru_price
        _path_checks _poisson_pipeline _precision_checks _restricted_curves _row_work _site_backorders
        _site_columns _site_curve _site_curves _site_tables_work _sites_budget _sites_budgets _sru_cost
        _sru_steps _sru_stock _stacked _steps_1_2_computed _workshop_table_rows after_start allocation_steps
        allocation_work analytic_efficient_curve approximation_check as_work availability_findings
        backorder_columns Backorders basket_for_availability_targets basket_for_target Check check_computable
        check_finite_product check_pipelines_computable Columns columns_table cost_cap_allowance
        COST_CAP_TOLERANCE Curve CURVE_SITE_WORK CURVE_SRU_WORK CURVE_WORK decimal_context
        decimal_fleet_systems_down_at DECIMAL_TABLE_ROW_WORK DEPOT DEPOT_CURVE_WORK depot_curves depot_lru_table
        depot_solutions DEPOT_STOCK depot_time DepotMultiSiteSingleLRUMultiSRUInput Distribution efficient_curve
        efficient_points empty_pipeline_columns FewestBackorders finite_or_inf fleet_systems_at
        fleet_systems_down_work grouped_backorders insert_availability ItemStart least_backorders least_levels
        least_site_backorders LEVEL_BEYOND_WORK levels_beyond lru_cost lru_demand_rate lru_spares_within
        marginal_allocation max_sru_stock out_of_range PATHS_AGREE_WITHIN pay_for_start pipeline_means
        pipeline_precision_checks pipeline_start PipelineStart POINT_SRU_WORK POINT_WORK pooled_units_checks
        postcheck precompute raised_precision_needed restricted_curves rounded_sum rounding_checks rows_by_value
        RUN_WORK share_up_availability shared_backorder_columns SingleSiteSingleLRUInput
        SingleSiteSingleLRUMultiSRUInput Site site_curve site_distribution site_spares_within site_tables
        sru_levels sru_rate_checks sru_solutions sru_steps sru_tables start_checks starting_stocks step_1_work
        STEP_2_ROWS_COMPUTED STEPS_1_2_PAY_OFF steps_1_2_work STEPS_1_2_WORK_COMPUTED sum_over_states
        SUMMED_ROW_WORK systems_down table_rows TABLE_WORK work workshop_input
    """,
    single_site_multi_lru_aircraft_availability: """
        _arithmetic _as_model_1 _basket_for_availability_targets _decimal_log_mean _exact_installed
        _exact_use_factors _fits_a_double _from_start _item_postcheck _item_precompute _levels _log_mean
        _never_available _shopping_list _text _underflowing_slots AircraftAvailabilityInput allocation_steps
        analytic_shopping_list APPLICATION_RUN_WORK APPLICATION_WORK as_work backorder_table backorder_tables
        basket_for_availability_targets beyond_doubles beyond_largest_double Check check_computable check_slots
        component_tables convexified_segments decimal_context DECIMAL_DIGITS decimal_expm1 decimal_log1p
        DECIMAL_LOG_WORK DECIMAL_TIMES finite_or_inf installed_units Item ITEM_CHECK_WORK item_tables ItemStart
        LEVEL_WORK log_availability_rate log_component_availability log_item_availability no_start out_of_range
        pay_for_start pipeline_start PipelineStart postcheck precompute PRODUCT_VARIANT_WORK rounded_sum
        RUN_WORK runs_in_decimal shopping_list SingleSiteSingleLRUInput start_checks starting_backorders
        starting_stocks STEP_WORK STOCK_WORK table_rows tables_work use_factors work
    """,
    depot_single_site_multi_lru_operating_program: """
        _approximation_check _basket_for_availability_targets _below_zero_checks _check_mean _decimal_rows
        _decimals _depot_table _depot_variance_checks _double_rows _exp _in_units _is_below_zero _item_checks
        _item_table _item_work _levels_to_buy _log _log_gains _rounded _site_excess _site_moments
        _site_pipeline_bounds _site_table _table_key _total _UNIT_BITS _unresolved_steps allocation_rows
        allocation_steps analytic_shopping_list as_work backorder_table basket_for_availability_targets
        BENEFIT_WORK CHANGE_ERROR Check check_computable CONFIDENCE_WORK DECIMAL_BENEFIT_WORK decimal_context
        DECIMAL_DIGITS DECIMAL_LOG_WORK DECIMAL_STEP_WORK DECIMAL_TABLE_ROW_WORK DECIMALS_RESOLVE_UP_TO
        depot_stock_column depot_table DepotSingleSiteMultiLRUOperatingProgramInput empty_pipeline_table
        expected_systems_down finite_or_inf in_range_check item_pipeline_means item_table item_tables ITEM_WORK
        ItemStart largest_pipeline_mean least_backorders least_levels LEVEL_BEYOND_WORK levels_beyond
        log_at_most log_confidence_columns LRUItem most_relative_excess most_variance_excess
        negative_binomial_backorder_moments negative_binomial_table operating_hours OperatingPeriod out_of_range
        Params pay_for_start PERIOD_WORK pipeline_means pipeline_start PipelineStart postcheck precompute
        ProgramHours raised_precision_needed ROUNDING_FALL RUN_WORK shopping_list SingleSiteSingleLRUInput
        site_table SITE_TABLE_WORK SPLIT_WORK start_checks starting_stocks STEP_WORK SUMMED_ROW_WORK table_rows
        variance_below_mean work
    """,
}


@pytest.mark.parametrize("model", NAMES, ids=lambda model: model.SPEC.name)
def test_every_name_can_still_be_imported_from_compute(model):
    missing = [name for name in NAMES[model].split() if not hasattr(model.compute, name)]

    assert missing == []
