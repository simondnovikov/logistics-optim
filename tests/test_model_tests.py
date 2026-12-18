"""Which tests a change runs (`scripts/model_tests.py`, and `--models` of tests/conftest.py), on a made-up
repository: what the real models are built on is theirs to change."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("model_tests", ROOT / "scripts" / "model_tests.py")
model_tests = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(model_tests)

PACKAGE = "src/logistics_optim/"
MODELS = model_tests.MODELS_DIR
FILES = {
    f"{PACKAGE}__init__.py": "",
    f"{PACKAGE}registry.py": "import importlib\ndef list_models():\n    return importlib.import_module(f'{__package__}.models')\n",
    f"{PACKAGE}tails.py": "",
    f"{PACKAGE}eligibility.py": "from .registry import list_models\n",
    f"{MODELS}__init__.py": "",
    f"{MODELS}first/__init__.py": "from logistics_optim.registry import list_models\nfrom .compute import table\n",
    f"{MODELS}first/compute.py": "from ...tails import tail\n",
    f"{MODELS}first/README.md": "",
    f"{MODELS}second/__init__.py": "from .compute import table\n",
    f"{MODELS}second/compute.py": "from ..first.compute import table\n",
    f"{MODELS}second/unused.py": "",
    f"{MODELS}leaf/__init__.py": "from . import compute\n",
    f"{MODELS}leaf/compute.py": "",
    "tests/e2e_helpers.py": "",
    "tests/raw_examples.py": "from logistics_optim.registry import list_models\n",
    "tests/test_first.py": "from e2e_helpers import write\nfrom logistics_optim.models.first import table\n",
    "tests/test_second.py": "from logistics_optim.models.second import table\nfrom logistics_optim.registry import list_models\n",
    "tests/test_leaf.py": "import logistics_optim.models.leaf\n",
    "tests/test_registry.py": "from raw_examples import RAW_EXAMPLES\n",
    "tests/test_eligibility.py": "from logistics_optim.eligibility import check\n",
    "tests/test_tails.py": "from logistics_optim.tails import tail\n",
    "examples/first.xlsx": "",
}
EVERY = ["eligibility", "first", "leaf", "registry", "second", "tails"]
OVER_EVERY_MODEL = ["eligibility", "registry"]


def _write(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    model_tests.reach.cache_clear()
    model_tests._tree.cache_clear()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """`second` is built on `first`, `leaf` on nothing; `first` uses `tails`. The registry's test and the
    eligibility's go over every model."""
    _write(tmp_path, FILES)
    return tmp_path


def _plan(root: Path, *paths: str) -> tuple[list[str], list[str] | None]:
    files, kept = model_tests.plan(list(paths), root)
    return [file.removeprefix("tests/test_").removesuffix(".py") for file in files], kept


def test_the_files_that_go_over_every_model_import_the_registry_and_are_no_models_own(repo: Path) -> None:
    over = [file for file in model_tests.test_files(repo) if model_tests.goes_over_every_model(file, repo)]

    assert over == [f"tests/test_{name}.py" for name in OVER_EVERY_MODEL]
    # `second`'s own file imports the registry too, for its own model
    assert model_tests.REGISTRY in model_tests.reach("tests/test_second.py", repo)


@pytest.mark.parametrize(
    ("path", "files", "kept"),
    [
        # a model nothing is built on: its file, and its cases in the files that go over every model
        (f"{MODELS}leaf/compute.py", ["eligibility", "leaf", "registry"], ["leaf"]),
        (f"{MODELS}second/compute.py", ["eligibility", "registry", "second"], ["second"]),
        # a model another is built on
        (f"{MODELS}first/compute.py", ["eligibility", "first", "registry", "second"], ["first", "second"]),
        # a model's README is read through its package
        (f"{MODELS}first/README.md", ["eligibility", "first", "registry", "second"], ["first", "second"]),
        # a module that models import: they, and the files that go over every model, with every case
        (f"{PACKAGE}tails.py", ["eligibility", "first", "registry", "second", "tails"], None),
        # a module that every model's package reaches
        (f"{PACKAGE}registry.py", ["eligibility", "first", "registry", "second"], None),
        # one that only a test imports
        (f"{PACKAGE}eligibility.py", ["eligibility"], None),
        ("tests/test_leaf.py", ["leaf"], None),
        ("tests/raw_examples.py", ["registry"], None),
        ("tests/e2e_helpers.py", ["first"], None),
        # nothing imports these
        ("uv.lock", EVERY, None),
        ("examples/first.xlsx", EVERY, None),
        ("tests/conftest.py", EVERY, None),
        (f"{MODELS}second/unused.py", EVERY, None),
        (f"{MODELS}gone/compute.py", EVERY, None),
        # no test reads these
        ("README.md", [], None),
        (".github/workflows/ci.yml", [], None),
    ],
)
def test_what_a_change_runs(repo: Path, path: str, files: list[str], kept: list[str] | None) -> None:
    assert _plan(repo, path) == (files, kept)


def test_several_changes(repo: Path) -> None:
    assert _plan(repo) == ([], None)
    assert _plan(repo, f"{MODELS}leaf/compute.py", "README.md") == (["eligibility", "leaf", "registry"], ["leaf"])
    assert _plan(repo, f"{MODELS}leaf/compute.py", f"{MODELS}second/compute.py") == (
        ["eligibility", "leaf", "registry", "second"],
        ["leaf", "second"],
    )
    # with something that is no model's, every case of the files that go over every model
    assert _plan(repo, f"{MODELS}leaf/compute.py", "tests/test_tails.py") == (["eligibility", "leaf", "registry", "tails"], None)
    assert _plan(repo, f"{MODELS}leaf/compute.py", "uv.lock") == (EVERY, None)


@pytest.mark.parametrize(
    "line",
    [
        "__import__('logistics_optim.models.second.unused')",
        "from importlib import import_module as load\nload('logistics_optim.models.second.unused')",
        "def test(monkeypatch):\n    monkeypatch.setattr('logistics_optim.models.second.unused.f', None)",
    ],
)
def test_a_module_named_in_a_string_is_reached(repo: Path, line: str) -> None:
    _write(repo, {"tests/test_leaf.py": line + "\n"})

    assert _plan(repo, f"{MODELS}second/unused.py") == (["eligibility", "leaf", "registry"], ["second"])


def test_a_string_that_only_mentions_a_module_is_no_import(repo: Path) -> None:
    _write(repo, {"tests/test_leaf.py": "MENTIONED = ['logistics_optim.models.second.unused']\n"})

    assert _plan(repo, f"{MODELS}second/unused.py") == (EVERY, None)


@pytest.mark.parametrize(
    "lines",
    [
        "from importlib import import_module as load\nload(f'logistics_optim.models.{name}')",
        "from unittest import mock\nmock.patch('logistics_optim.models.' + name + '.f')",
        "import runpy\nrunpy.run_module('logistics_optim.%s' % name)",
        "import runpy\nrunpy.run_module('logistics_optim.{}'.format(name))",
        "from importlib import import_module\nimport_module(name)",
    ],
)
def test_a_module_named_by_a_string_put_together_runs_everything(repo: Path, lines: str) -> None:
    _write(repo, {"tests/test_tails.py": f"name = 'leaf'\n{lines}\n"})

    assert model_tests.unresolved_imports("tests/test_tails.py", repo) == [3]
    assert _plan(repo, f"{MODELS}second/compute.py") == (EVERY, None)


def test_a_string_put_together_that_names_no_module_of_the_repository_is_nothing(repo: Path) -> None:
    _write(repo, {"tests/test_tails.py": "name = 'x'\nf'pandas.{name}'\nf'src/logistics_optim/{name}.py'\nf'{name}.logistics_optim'\n"})

    assert model_tests.unresolved_imports("tests/test_tails.py", repo) == []


def test_an_import_that_cannot_be_read_runs_everything(repo: Path) -> None:
    put_together = "import importlib\ndef late(name):\n    return importlib.import_module(f'logistics_optim.{name}')\n"
    # in a file that goes over every model, as in the registry, it is expected
    _write(repo, {"tests/test_registry.py": FILES["tests/test_registry.py"] + put_together})
    assert _plan(repo, f"{MODELS}leaf/compute.py") == (["eligibility", "leaf", "registry"], ["leaf"])

    _write(repo, {f"{MODELS}second/compute.py": FILES[f"{MODELS}second/compute.py"] + put_together})
    assert model_tests.unresolved_imports(f"{MODELS}second/compute.py", repo) == [4]
    assert _plan(repo, f"{MODELS}leaf/compute.py") == (EVERY, None)

    _write(repo, {f"{MODELS}second/compute.py": "from importlib import import_module\nimport_module('.unused', __package__)\n"})
    assert _plan(repo, f"{MODELS}leaf/compute.py") == (EVERY, None)


@pytest.mark.parametrize("content", ["def (:\n", b"\xe9 = 1\n"])
def test_a_file_that_cannot_be_read_runs_everything(repo: Path, content: str | bytes) -> None:
    file = repo / f"{MODELS}leaf/compute.py"
    file.write_bytes(content) if isinstance(content, bytes) else file.write_text(content)
    model_tests.reach.cache_clear()
    model_tests._tree.cache_clear()

    assert _plan(repo, f"{MODELS}first/compute.py") == (EVERY, None)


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
    """On the real tests: a case parametrized by a model's name (`test_registry.py`) or by its spec
    (`test_tabular.py`) is left out for another model, and a case that names no model stays."""
    names = model_tests.models()
    asked = names[0]
    files = ["tests/test_registry.py", "tests/test_tabular.py"]
    every, kept = _collected(*files), _collected(*files, f"--models={asked}")

    of_another_model = [case for case in every if any(case.endswith(f"[{name}]") for name in names if name != asked)]
    assert {case.split("::")[0] for case in of_another_model} == set(files)
    assert sorted(kept) == sorted(set(every) - set(of_another_model))
    assert {case.split("::")[0] for case in kept if case.endswith(f"[{asked}]")} == set(files)
    assert [case for case in kept if "[" not in case]
