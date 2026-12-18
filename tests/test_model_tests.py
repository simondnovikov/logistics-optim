"""Which tests a change runs (`scripts/model_tests.py`, and `--models` of tests/conftest.py)."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("model_tests", ROOT / "scripts" / "model_tests.py")
model_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model_tests)

MODELS = model_tests.MODELS_DIR
LEAF = "finite_fleet_repair_channels"
EVERY = model_tests.test_files()
OVER_EVERY_MODEL = [file for file in EVERY if model_tests.goes_over_every_model(file)]


def test_the_files_that_go_over_every_model_are_those_not_named_after_one() -> None:
    assert {"tests/test_registry.py", "tests/test_work.py", "tests/test_readmes.py"} <= set(OVER_EVERY_MODEL)
    assert not [file for file in OVER_EVERY_MODEL if Path(file).stem.removeprefix("test_") in model_tests.models()]
    # they test a shared module and take no model from the registry
    assert not {"tests/test_poisson.py", "tests/test_negative_binomial.py"} & set(OVER_EVERY_MODEL)


def test_a_model_no_other_is_built_on_runs_its_own_file_and_its_cases_elsewhere() -> None:
    files, kept = model_tests.plan([f"{MODELS}{LEAF}/compute.py"])

    assert files == sorted([f"tests/test_{LEAF}.py", *OVER_EVERY_MODEL])
    assert kept == [LEAF]


def test_a_models_readme_is_a_change_to_that_model() -> None:
    assert model_tests.plan([f"{MODELS}{LEAF}/README.md"]) == model_tests.plan([f"{MODELS}{LEAF}/compute.py"])


def test_a_model_others_are_built_on_runs_theirs_too() -> None:
    files, kept = model_tests.plan([f"{MODELS}depot_multi_base_single_lru/compute.py"])

    built_on_it = {"depot_multi_base_single_lru_lateral", "depot_multi_base_single_lru_multi_sru", "depot_multi_base_multi_lru"}
    assert {"depot_multi_base_single_lru", *built_on_it} <= set(kept)
    assert LEAF not in kept and "single_base_single_lru" not in kept
    assert {f"tests/test_{name}.py" for name in kept} <= set(files)
    assert f"tests/test_{LEAF}.py" not in files


def test_the_first_model_runs_every_model() -> None:
    files, kept = model_tests.plan([f"{MODELS}single_base_single_lru/compute.py"])

    assert kept == model_tests.models()
    assert {f"tests/test_{name}.py" for name in kept} <= set(files)


@pytest.mark.parametrize(
    ("path", "runs", "leaves_out"),
    [
        # a module of the package that models import: they, and the files that go over every model, every case
        ("src/logistics_optim/tails.py", "tests/test_readmes.py", "tests/test_negative_binomial.py"),
        # one that only tests import
        ("src/logistics_optim/eligibility.py", "tests/test_eligibility.py", f"tests/test_{LEAF}.py"),
        ("tests/test_work.py", "tests/test_work.py", "tests/test_registry.py"),
        ("tests/raw_examples.py", "tests/test_registry.py", "tests/test_work.py"),
    ],
)
def test_a_change_outside_the_models_runs_what_imports_it_with_every_case(path: str, runs: str, leaves_out: str) -> None:
    files, kept = model_tests.plan([path])

    assert runs in files and leaves_out not in files
    assert kept is None


def test_a_model_and_something_else_keep_every_case() -> None:
    files, kept = model_tests.plan([f"{MODELS}{LEAF}/compute.py", "tests/test_work.py"])

    assert files == sorted([f"tests/test_{LEAF}.py", *OVER_EVERY_MODEL])
    assert "tests/test_work.py" in OVER_EVERY_MODEL
    assert kept is None


@pytest.mark.parametrize("path", ["uv.lock", "pyproject.toml", "examples/single_base_single_lru.xlsx", "tests/conftest.py"])
def test_a_file_no_test_imports_runs_everything(path: str) -> None:
    assert model_tests.plan([path]) == (EVERY, None)
    assert model_tests.plan([path, f"{MODELS}{LEAF}/compute.py"]) == (EVERY, None)


def test_a_file_of_a_model_that_nothing_imports_runs_everything() -> None:
    assert model_tests.plan([f"{MODELS}{LEAF}/a_module_nobody_imports.py"]) == (EVERY, None)


def test_what_no_test_reads_runs_nothing() -> None:
    assert model_tests.plan(["README.md", ".github/workflows/ci.yml"]) == ([], None)
    assert model_tests.plan([]) == ([], None)


def test_relative_imports_are_followed() -> None:
    reached = model_tests.reach(f"{MODELS}depot_multi_base_single_lru_lateral/__init__.py")

    assert f"{MODELS}depot_multi_base_single_lru_lateral/compute.py" in reached
    assert f"{MODELS}depot_multi_base_single_lru/compute.py" in reached
    assert "src/logistics_optim/precision.py" in reached
    assert f"{MODELS}{LEAF}/compute.py" not in reached


def _collected(*arguments: str) -> list[str]:
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *arguments],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return [line for line in done.stdout.splitlines() if "::" in line]


def test_models_keeps_the_cases_of_those_models_and_the_cases_that_name_none() -> None:
    files = ["tests/test_registry.py", "tests/test_tabular.py"]
    every, kept = _collected(*files), _collected(*files, f"--models={LEAF}")

    names = model_tests.models()
    of_another_model = [case for case in every if any(f"[{name}]" in case for name in names if name != LEAF)]
    assert of_another_model
    assert sorted(kept) == sorted(set(every) - set(of_another_model))
    # given by name, and as the model's spec
    assert f"tests/test_registry.py::test_spec_pointers_run_the_model_end_to_end[{LEAF}]" in kept
    assert f"tests/test_tabular.py::test_raw_to_frames_and_back_is_the_identity[{LEAF}]" in kept
