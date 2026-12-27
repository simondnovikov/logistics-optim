---
name: New model
about: Analytic implementation of one more inventory model
title: "Model N: <short description>"
labels: dim:model
---

Source: <author, title, section>.

Checklist, following the per-model layout under `src/logistics_optim/models/<model_name>/`:

- [ ] `schema.py`: the final `<Model>Input`, the minimal fields the computation needs
- [ ] `raw_schema.py`: `<Model>RawInput` with alternative input paths declared in `INPUT_PATHS` and validated by `check_input_paths`, and `resolve()` using `logistics_optim.units`
- [ ] `compute.py`: pure functions returning pandas objects; core table has `cumulative_cost` and `expected_backorders`; target lookups accept several targets at once
- [ ] `compute.py`: `table_rows(params)` (size of the core table, without computing it), `work(params, *, raised_precision=False)` (an upper bound on the steps of computing it, in Model 1's unit, with its timing cases and a function for its random inputs in `tests/work_inputs_one_site.py` or `tests/work_inputs_depot.py`, both listed in `tests/test_work.py`), `precompute(raw, params)` (the edge cases this input hits and how it will be computed, as `Check`s) and `postcheck(params, table)` (values outside their valid range, with what would remove them); an input the model cannot be computed for raises `ValueError` before anything is computed; `raised_precision=True` where the model's equations can run in more digits. A large model has `table_rows` and `work` in `bounds.py` and the checks in `checks.py`, and `compute.py` imports them
- [ ] `plots.py`: figure builders, re-exporting earlier models' plots where they fit
- [ ] `README.md` in the common shape (`tests/test_readmes.py`): first line `# Model N: <title>`, then `## Final input`, `## Raw input`, `## Computation`, `## Range, precision and checks`, `## Plots, example, registry`; fields and input paths as tables, a `###` per exported function and plot
- [ ] `SPEC` in `__init__.py` (registry entry and tabular layout)
- [ ] `example.py` with `EXAMPLE`, passed as `SPEC`'s `example`, and `examples/<model_name>.xlsx` written by `uv run python scripts/write_examples.py`
- [ ] `tests/test_<model_name>.py`: correctness against an independent computation, ending with the end-to-end test; over 500 lines of code or 50 functions it is cut by subject into `tests/test_<model_name>_<subject>.py`, and the end-to-end test stays in the first
- [ ] Example parameters chosen so the lowest target needs stock of every item (`tests/test_examples.py` checks `SPEC.example`)
