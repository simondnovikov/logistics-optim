"""Which tests a change runs, and how, and the limits of a file (`scripts/model_tests.py`, and `--models` of
tests/conftest.py), on a made-up repository: what the real models are built on is theirs to change."""

import importlib.util
import shutil
import subprocess
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from logistics_optim.registry import list_models

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("model_tests", ROOT / "scripts" / "model_tests.py")
model_tests = importlib.util.module_from_spec(_spec)
sys.modules["model_tests"] = model_tests
_spec.loader.exec_module(model_tests)

PACKAGE = "src/logistics_optim/"
MODELS = model_tests.MODELS_DIR
FILES = {
    f"{PACKAGE}__init__.py": "",
    f"{PACKAGE}registry.py": "import importlib\ndef list_models():\n    return importlib.import_module(f'{__package__}.models')\n"
    "def get_model(name):\n    return list_models()[name]\n",
    f"{PACKAGE}tails.py": "",
    f"{PACKAGE}eligibility.py": "from .registry import list_models\ndef check():\n    return list_models()\n",
    f"{MODELS}__init__.py": "",
    f"{MODELS}first/__init__.py": "from logistics_optim.registry import get_model\nfrom .compute import table\n",
    f"{MODELS}first/compute.py": "from ...tails import tail\n",
    f"{MODELS}first/README.md": "",
    f"{MODELS}second/__init__.py": "from .compute import table\n",
    f"{MODELS}second/compute.py": "from ..first.compute import table\n",
    f"{MODELS}second/unused.py": "",
    f"{MODELS}leaf/__init__.py": "from . import compute\n",
    f"{MODELS}leaf/compute.py": "",
    "tests/e2e_helpers.py": "",
    "tests/raw_examples.py": "from logistics_optim.registry import list_models\nRAW_EXAMPLES = list_models()\n",
    "tests/test_first.py": "from e2e_helpers import write\nfrom logistics_optim.models.first import table\n",
    # takes its own model from the registry, by its name
    "tests/test_second.py": "from logistics_optim.registry import get_model\nSPEC = get_model('second')\n",
    "tests/test_leaf.py": "import logistics_optim.models.leaf\n",
    "tests/test_registry.py": "from raw_examples import RAW_EXAMPLES\n",
    "tests/test_eligibility.py": "from logistics_optim.eligibility import check\n",
    "tests/test_tails.py": "from logistics_optim.tails import tail\n",
    "examples/first.xlsx": "",
}
EVERY = ["eligibility", "first", "leaf", "registry", "second", "tails"]


def _write(root: Path, files: dict[str, str]) -> None:
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    for cached in (model_tests.reach, model_tests.named, model_tests._tree):
        cached.cache_clear()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """`second` is built on `first`, `leaf` on nothing; `first` uses `tails`. The registry's test and the
    eligibility's go over every model."""
    _write(tmp_path, FILES)
    return tmp_path


def _short(files: tuple[str, ...]) -> list[str]:
    return [file.removeprefix("tests/test_").removesuffix(".py") for file in files]


def _plan(root: Path, *paths: str) -> tuple[list[str], list[str], list[str]]:
    """The files run whole, those run with the cases of some models only, and those models, which are also those of
    the timed cases of a file run whole (`timed_narrowed`)."""
    planned = model_tests.plan(list(paths), root)
    return _short(planned.whole), _short(planned.narrowed), list(planned.models)


def _over(root: Path) -> list[str]:
    return _short(tuple(file for file in model_tests.test_files(root) if model_tests.goes_over_every_model(file, root)))


def test_the_files_that_go_over_every_model_list_the_registry_themselves_or_through_what_they_import(repo: Path) -> None:
    assert _over(repo) == ["eligibility", "registry"]
    # `second`'s own file takes its own model from the registry by name, which is an import of that model
    assert f"{MODELS}second/compute.py" in model_tests.reach("tests/test_second.py", repo)


def test_a_models_own_file_that_takes_its_model_by_a_name_in_a_constant_does_not_go_over_every_model(repo: Path) -> None:
    content = "from logistics_optim import registry\nNAME = 'leaf'\nSPEC = registry.get_model(NAME)\nOTHER = registry.get_model('second')\n"
    _write(repo, {"tests/test_leaf.py": content})

    assert _over(repo) == ["eligibility", "registry"]
    assert _plan(repo, f"{MODELS}leaf/compute.py") == (["leaf"], ["eligibility", "registry"], ["leaf"])
    # the other model it names is an import
    assert _plan(repo, f"{MODELS}second/compute.py") == (["leaf", "second"], ["eligibility", "registry"], ["second"])


def test_a_file_that_goes_over_every_model_and_imports_a_changed_test_file_is_run_whole(repo: Path) -> None:
    _write(repo, {"tests/test_eligibility.py": FILES["tests/test_eligibility.py"] + "from test_tails import helper\n"})

    assert _plan(repo, "tests/test_tails.py") == (["eligibility", "tails"], [], [])
    assert _plan(repo, "tests/test_tails.py", f"{MODELS}leaf/compute.py") == (["eligibility", "leaf", "tails"], ["registry"], ["leaf"])


@pytest.mark.parametrize(
    "content",
    [
        "from logistics_optim.registry import get_model\ndef spec(name):\n    return get_model(name)\n",
        # a name that is a constant at the top and something else further down
        "from logistics_optim.registry import get_model\nNAME = 'leaf'\ndef test(NAME):\n    get_model(NAME)\n",
        "from logistics_optim.registry import get_model\nNAME = 'leaf'\nfor NAME in ['first']:\n    get_model(NAME)\n",
        "from logistics_optim.registry import get_model\nNAME = 'leaf'\nSPECS = [get_model(NAME) for NAME in ['first']]\n",
        "from logistics_optim.registry import get_model\nSPECS = list(map(get_model, ['leaf', 'first']))\n",
        "from logistics_optim.registry import get_model as take\nSPEC = take('leaf')\n",
        "from logistics_optim import registry\nSPECS = getattr(registry, 'list_models')()\nregistry.list_models\n",
        "from logistics_optim.registry import list_models\nSPECS = list_models()\n",
        "from logistics_optim.registry import list_models as every\nSPECS = every()\n",
        "from logistics_optim.eligibility import check\n",
        "import importlib\ndef module(name):\n    return importlib.import_module(f'logistics_optim.models.{name}')\n",
    ],
)
def test_a_models_own_file_that_takes_models_from_the_registry_goes_over_every_model(repo: Path, content: str) -> None:
    _write(repo, {"tests/test_leaf.py": "import logistics_optim.models.leaf\n" + content})

    assert _over(repo) == ["eligibility", "leaf", "registry"]
    assert _plan(repo, f"{MODELS}second/compute.py") == (["second"], ["eligibility", "leaf", "registry"], ["second"])
    assert _plan(repo, f"{MODELS}leaf/compute.py") == ([], ["eligibility", "leaf", "registry"], ["leaf"])
    # changed itself, it is run whole
    assert _plan(repo, f"{MODELS}leaf/compute.py", "tests/test_leaf.py") == (["leaf"], ["eligibility", "registry"], ["leaf"])


@pytest.mark.parametrize(
    ("path", "whole", "narrowed", "models"),
    [
        # a model nothing is built on: its file, and its cases in the files that go over every model
        (f"{MODELS}leaf/compute.py", ["leaf"], ["eligibility", "registry"], ["leaf"]),
        (f"{MODELS}second/compute.py", ["second"], ["eligibility", "registry"], ["second"]),
        # a model another is built on
        (f"{MODELS}first/compute.py", ["first", "second"], ["eligibility", "registry"], ["first", "second"]),
        # a model's README is read through its package
        (f"{MODELS}first/README.md", ["first", "second"], ["eligibility", "registry"], ["first", "second"]),
        # a module that models import: they, and the files that go over every model, with every case (but for the
        # timed ones, which are of these models)
        (f"{PACKAGE}tails.py", ["eligibility", "first", "registry", "second", "tails"], [], ["first", "second"]),
        (f"{PACKAGE}registry.py", ["eligibility", "first", "registry", "second"], [], ["first", "second"]),
        # one that only a test imports
        (f"{PACKAGE}eligibility.py", ["eligibility"], [], []),
        ("tests/raw_examples.py", ["registry"], [], []),
        ("tests/e2e_helpers.py", ["first"], [], []),
        # a test file
        ("tests/test_leaf.py", ["leaf"], [], []),
        ("tests/test_registry.py", ["registry"], [], []),
        # nothing imports these
        ("uv.lock", EVERY, [], []),
        ("examples/first.xlsx", EVERY, [], []),
        ("tests/conftest.py", EVERY, [], []),
        (f"{MODELS}second/unused.py", EVERY, [], []),
        (f"{MODELS}gone/compute.py", EVERY, [], []),
        # no test reads these
        ("README.md", [], [], []),
        (".github/workflows/ci.yml", [], [], []),
    ],
)
def test_what_a_change_runs(repo: Path, path: str, whole: list[str], narrowed: list[str], models: list[str]) -> None:
    assert _plan(repo, path) == (whole, narrowed, models)


def test_several_changes(repo: Path) -> None:
    assert _plan(repo) == ([], [], [])
    assert _plan(repo, f"{MODELS}leaf/compute.py", "README.md") == (["leaf"], ["eligibility", "registry"], ["leaf"])
    assert _plan(repo, f"{MODELS}leaf/compute.py", f"{MODELS}second/compute.py") == (
        ["leaf", "second"],
        ["eligibility", "registry"],
        ["leaf", "second"],
    )
    # a model with its own test file, as a model's pull request has them: still only its cases elsewhere
    assert _plan(repo, f"{MODELS}leaf/compute.py", f"{MODELS}leaf/README.md", "tests/test_leaf.py") == (
        ["leaf"],
        ["eligibility", "registry"],
        ["leaf"],
    )
    # a file that goes over every model and changed itself is run whole
    assert _plan(repo, f"{MODELS}leaf/compute.py", "tests/test_registry.py") == (["leaf", "registry"], ["eligibility"], ["leaf"])
    # with a module that is no model's, every case but for the timed ones
    assert _plan(repo, f"{MODELS}leaf/compute.py", f"{PACKAGE}eligibility.py") == (["eligibility", "leaf", "registry"], [], ["leaf"])
    assert _plan(repo, f"{MODELS}leaf/compute.py", "uv.lock") == (EVERY, [], [])


# goes over every model, and marks a test as timed
WORK = (
    "import pytest\nfrom logistics_optim.tails import tail\nfrom raw_examples import RAW_EXAMPLES\n"
    "@pytest.mark.timed\ndef test_run_time(): ...\n"
)
# every model that reaches `tails`
OF_TAILS = ["first", "second"]


@pytest.mark.parametrize(
    ("paths", "untimed_whole", "models"),
    [
        # files of models and test files alone: the timed cases are those of the models that the others are of
        ([f"{MODELS}leaf/compute.py"], False, ["leaf"]),
        ([f"{MODELS}first/compute.py"], False, ["first", "second"]),
        ([f"{MODELS}leaf/compute.py", "tests/test_leaf.py"], False, ["leaf"]),
        # a module that is no model's: every untimed case, and the timed ones of the models that import it
        ([f"{PACKAGE}tails.py"], True, OF_TAILS),
        ([f"{PACKAGE}registry.py"], True, ["first", "second"]),
        ([f"{PACKAGE}tails.py", f"{MODELS}leaf/compute.py"], True, ["first", "leaf", "second"]),
        # a test file that the timed tests do not import changes nothing for them
        ([f"{PACKAGE}tails.py", "tests/test_leaf.py"], True, OF_TAILS),
        # the file of the timed tests, or a test file it imports: every timed case
        (["tests/test_work.py"], True, None),
        (["tests/raw_examples.py"], True, None),
        ([f"{MODELS}leaf/compute.py", "tests/test_work.py"], True, None),
        ([f"{PACKAGE}tails.py", "tests/test_work.py"], True, None),
        ([f"{PACKAGE}tails.py", "tests/raw_examples.py"], True, None),
        # nothing imports these: every test
        (["uv.lock"], True, None),
        (["tests/conftest.py"], True, None),
        ([f"{PACKAGE}tails.py", "uv.lock"], True, None),
    ],
)
def test_which_timed_cases_a_change_runs(repo: Path, paths: list[str], untimed_whole: bool, models: list[str] | None) -> None:
    _write(repo, {"tests/test_work.py": WORK})

    planned = model_tests.plan(paths, repo)
    ran = [part for part in model_tests.parts(planned) if "tests/test_work.py" in part.files]

    assert "tests/test_work.py" in (planned.whole if untimed_whole else planned.narrowed)
    # the timed ones last
    assert [part.timed for part in ran] == [False, True]
    assert ran[0].models == (None if untimed_whole else tuple(models))
    assert ran[1].models == (None if models is None else tuple(models))


def test_a_module_that_no_model_imports_runs_the_timed_cases_of_no_model(repo: Path) -> None:
    _write(repo, {"tests/test_work.py": WORK + "from logistics_optim.eligibility import check\n"})

    timed = model_tests.parts(model_tests.plan([f"{PACKAGE}eligibility.py"], repo))[-1]

    assert (timed.timed, timed.models) == (True, ())
    assert "tests/test_work.py" in timed.files
    assert "--models=none" in timed.command()


def test_every_test_is_in_one_part_with_all(pytestconfig: pytest.Config) -> None:
    whole = tuple(model_tests.test_files())
    untimed, timed = model_tests.parts(model_tests.Plan(whole=whole))

    assert (untimed.files, untimed.models, timed.files, timed.models) == (whole, None, whole, None)
    # each other's opposite, by a marker that is registered
    assert untimed.command()[5:11] == ["-m", "not timed", "-n", "6", "--dist", "loadgroup"]
    assert timed.command()[5:] == ["-m", "timed", *whole]
    assert any(marker.startswith("timed:") for marker in pytestconfig.getini("markers"))


TWO_FILES = model_tests.Plan(whole=("tests/test_tails.py", "tests/test_work.py"))
NARROWED = model_tests.Plan(narrowed=("tests/test_work.py",), models=("single_site_single_lru",))


@pytest.mark.parametrize(
    ("planned", "untimed", "timed", "result"),
    [
        (TWO_FILES, 0, 0, 0),
        # either part's failure is the script's, and the other is run all the same
        (TWO_FILES, 1, 0, 1),
        (TWO_FILES, 0, 1, 1),
        # files without a timed test, and files with timed tests alone
        (TWO_FILES, 0, 5, 0),
        (TWO_FILES, 5, 0, 0),
        # no test at all
        (TWO_FILES, 5, 5, 1),
        # the models left in may have no timed case
        (NARROWED, 0, 5, 0),
        (NARROWED, 0, 4, 1),
    ],
)
def test_the_scripts_result(
    monkeypatch: pytest.MonkeyPatch, planned: model_tests.Plan, untimed: int, timed: int, result: int
) -> None:
    ran = []

    def run(command: list[str], **_: object) -> subprocess.CompletedProcess:
        ran.append(command)
        status = 0 if "pytest" not in command else timed if "timed" in command else untimed
        return subprocess.CompletedProcess(command, status)

    monkeypatch.setattr(model_tests, "changed", list)
    monkeypatch.setattr(model_tests, "plan", lambda paths: planned)
    monkeypatch.setattr(model_tests, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(sys, "argv", ["model_tests.py"])

    assert model_tests.main() == result
    # sync, lint, the untimed and then the timed
    assert ["pytest" in command for command in ran] == [False, False, True, True]
    assert ["timed" in command for command in ran[2:]] == [False, True]


def test_files_without_a_test_fail_whatever_other_files_ran() -> None:
    empty, others = ("tests/test_tails.py",), ("tests/test_work.py",)
    untimed, narrowed, timed, timed_narrowed = model_tests.parts(
        model_tests.Plan(whole=empty, narrowed=others, models=("single_site_single_lru",))
    )

    assert model_tests.failures({untimed: 5, narrowed: 0, timed: 5, timed_narrowed: 0}) == [untimed]
    assert model_tests.failures({untimed: 5, narrowed: 0, timed: 0, timed_narrowed: 0}) == []


def test_list_says_which_files_and_models_run_and_runs_nothing(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    monkeypatch.setattr(model_tests, "changed", list)
    monkeypatch.setattr(model_tests, "plan", lambda paths: NARROWED)
    monkeypatch.setattr(model_tests, "subprocess", None)
    monkeypatch.setattr(sys, "argv", ["model_tests.py", "--list"])

    assert model_tests.main() == 0
    said = capsys.readouterr().out.splitlines()
    every, which = len(model_tests.test_files()), "the cases of single_site_single_lru"
    assert said == [
        f"1 of {every} test files, {which}, on 6 workers, but for the timed tests:",
        "  tests/test_work.py",
        f"1 of {every} test files, {which}, their timed tests if they have any, after the others and by themselves:",
        "  the same files",
    ]


@pytest.mark.parametrize(
    "line",
    ["__import__('logistics_optim.models.second.unused')", "import pytest\npytest.importorskip('logistics_optim.models.second.unused')"],
)
def test_a_module_given_to_an_importer_by_its_name_is_imported(repo: Path, line: str) -> None:
    _write(repo, {"tests/test_leaf.py": line + "\n"})

    assert _plan(repo, f"{MODELS}second/unused.py") == (["leaf"], ["eligibility", "registry"], ["second"])


@pytest.mark.parametrize(
    "lines",
    [
        "def test(monkeypatch):\n    monkeypatch.setattr('logistics_optim.models.second.compute.table', None)",
        "TARGET = 'logistics_optim.models.second.compute.table'",
        "from unittest import mock\nmock.patch(target='logistics_optim.models.second.compute.table')",
    ],
)
def test_a_dotted_string_that_names_a_module_runs_the_file_it_is_in(repo: Path, lines: str) -> None:
    """Whatever the string is for. It is not an import, though: a module that only strings name is imported by
    nothing, and its change runs everything."""
    _write(repo, {"tests/test_leaf.py": lines + "\n" + lines.replace("compute.table", "unused.f") + "\n"})

    assert _plan(repo, f"{MODELS}second/compute.py") == (["leaf", "second"], ["eligibility", "registry"], ["second"])
    assert _plan(repo, f"{MODELS}second/unused.py") == (EVERY, [], [])


@pytest.mark.parametrize(
    "lines",
    [
        "from importlib import import_module as load\nload(f'logistics_optim.{name}')",
        "from unittest import mock\nmock.patch('logistics_optim.' + name + '.f')",
        "import runpy\nrunpy.run_module('logistics_optim.%s' % name)",
        "import runpy\nrunpy.run_module('logistics_optim.{}'.format(name))",
        "from importlib import import_module\nimport_module(name)",
        "from importlib import import_module\nimport_module('.tails', 'logistics_optim')",
    ],
)
def test_a_module_that_is_no_model_named_by_a_string_put_together_runs_everything(repo: Path, lines: str) -> None:
    _write(repo, {"tests/test_registry.py": FILES["tests/test_registry.py"] + f"name = 'tails'\n{lines}\n"})

    assert model_tests.named("tests/test_registry.py", repo).unread == (4,)
    assert _plan(repo, f"{MODELS}second/compute.py") == (EVERY, [], [])


def test_a_string_put_together_that_names_no_module_of_the_repository_is_nothing(repo: Path) -> None:
    _write(repo, {"tests/test_tails.py": "name = 'x'\nf'pandas.{name}'\nf'src/logistics_optim/{name}.py'\nf'{name}.logistics_optim'\n"})

    assert model_tests.named("tests/test_tails.py", repo).unread == ()


@pytest.mark.parametrize("content", ["def (:\n", b"\xe9 = 1\n"])
def test_a_file_that_cannot_be_read_runs_everything(repo: Path, content: str | bytes) -> None:
    file = repo / f"{MODELS}leaf/compute.py"
    file.write_bytes(content) if isinstance(content, bytes) else file.write_text(content)
    _write(repo, {})

    assert _plan(repo, f"{MODELS}first/compute.py") == (EVERY, [], [])


def test_every_test_file_is_found_in_any_directory(repo: Path) -> None:
    _write(repo, {"tests/more/test_deeper.py": "", "tests/more/other_test.py": "", "tests/more/helper.py": ""})

    assert model_tests.test_files(repo)[:2] == ["tests/more/other_test.py", "tests/more/test_deeper.py"]
    assert len(model_tests.plan(["uv.lock"], repo).whole) == len(EVERY) + 2


def _git(repo: Path, *args: str) -> None:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=repo, check=True, capture_output=True)


def test_a_change_of_the_version_alone_is_no_change(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    lock = 'name = "numpy"\nversion = "2.0.0"\nsdist = "a"\n\nname = "logistics-optim"\nversion = "0.1.0"\n'
    _write(repo, {"pyproject.toml": 'name = "logistics-optim"\nversion = "0.1.0"\n', "uv.lock": lock})
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    monkeypatch.setattr(model_tests, "BASE", "main")
    _git(repo, "checkout", "-q", "-b", "branch")

    _write(repo, {"pyproject.toml": 'name = "logistics-optim"\nversion = "0.1.1"\n', "uv.lock": lock.replace("0.1.0", "0.1.1")})
    (repo / f"{MODELS}leaf/compute.py").write_text("x = 1\n")
    assert model_tests.changed(repo) == [f"{MODELS}leaf/compute.py"]

    # another package's version line alone
    _write(repo, {"uv.lock": lock.replace("2.0.0", "2.0.1")})
    assert "uv.lock" in model_tests.changed(repo)

    # a dependency moved too, or anything else in the file
    _write(repo, {"uv.lock": lock.replace("0.1.0", "0.1.1").replace("2.0.0", "2.0.1").replace('"a"', '"b"')})
    _write(repo, {"pyproject.toml": 'name = "logistics-optim"\nversion = "0.1.1"\nrequires = "x"\n'})
    assert model_tests.changed(repo) == ["pyproject.toml", f"{MODELS}leaf/compute.py", "uv.lock"]


COUNTED = '''"""A docstring
of two lines."""

# a comment
import os  # line 1

TEXT = """line 2
# line 3, of a string

line 4"""


class Some:  # line 5
    "its docstring"

    @property  # line 6
    def one(self):  # line 7
        """One line."""
        return [  # line 8
            # a comment
            1,  # line 9
        ]  # line 10

    async def two(self):  # line 11
        def three(): ...  # line 12
        "no docstring, line 13"
        return three, lambda: 0  # line 14
'''


def test_what_counts_as_a_line_of_code_and_as_a_function() -> None:
    assert model_tests._counts(COUNTED) == {"lines of code": 14, "functions": 3}


LONG = f"{PACKAGE}long.py"


def _source(lines: int, functions: int) -> str:
    """This many lines of code, and of functions."""
    return '"""A docstring."""\n\n# a comment\n' + "def f(): ...\n" * functions + "x = 1\n" * (lines - functions)


@pytest.fixture
def branch(repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A branch that has just left `main`, where one file is over both limits, by two."""
    _write(repo, {LONG: _source(502, 52)})
    _git(repo, "init", "-q", "-b", "main")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "start")
    _git(repo, "checkout", "-q", "-b", "branch")
    monkeypatch.setattr(model_tests, "BASE", "main")
    return repo


def _over_limits(repo: Path) -> list[str]:
    return model_tests.over_limits(model_tests.changed(repo), repo)


@pytest.mark.parametrize("committed", [False, True])
@pytest.mark.parametrize(
    ("lines", "functions", "over"),
    [
        (500, 50, []),
        (501, 50, ["has 501 lines of code, over the limit of 500"]),
        (500, 51, ["has 51 functions, over the limit of 50"]),
        (501, 51, ["has 501 lines of code, over the limit of 500", "has 51 functions, over the limit of 50"]),
    ],
)
def test_a_file_may_be_at_a_limit_and_not_over_it(branch: Path, lines: int, functions: int, over: list[str], committed: bool) -> None:
    # a new file, and one that was within the limits
    paths = [f"{PACKAGE}new.py", f"{PACKAGE}tails.py"]
    _write(branch, dict.fromkeys(paths, _source(lines, functions)))
    if committed:
        _git(branch, "add", "-A")
        _git(branch, "commit", "-q", "-m", "two files")

    assert _over_limits(branch) == [f"{path} {said}" for path in paths for said in over]


@pytest.mark.parametrize(
    ("lines", "functions", "over"),
    [
        (502, 52, []),
        (501, 51, []),
        (503, 52, ["has 503 lines of code, over the limit of 500; it had 502 already, and may not have more"]),
        (502, 53, ["has 53 functions, over the limit of 50; it had 52 already, and may not have more"]),
        # within one limit now, and further over the other
        (500, 53, ["has 53 functions, over the limit of 50; it had 52 already, and may not have more"]),
    ],
)
def test_a_file_that_was_over_a_limit_may_not_grow(branch: Path, lines: int, functions: int, over: list[str]) -> None:
    _write(branch, {LONG: _source(lines, functions) + "# changed\n"})

    assert model_tests.changed(branch) == [LONG]
    assert _over_limits(branch) == [f"{LONG} {said}" for said in over]


def test_a_moved_file_is_a_new_one_and_one_that_is_gone_is_none(branch: Path) -> None:
    _git(branch, "mv", LONG, f"{PACKAGE}moved.py")

    assert model_tests.changed(branch) == [LONG, f"{PACKAGE}moved.py"]
    assert _over_limits(branch) == [
        f"{PACKAGE}moved.py has 502 lines of code, over the limit of 500",
        f"{PACKAGE}moved.py has 52 functions, over the limit of 50",
    ]


@pytest.mark.parametrize(
    ("on_main", "lines", "over"),
    [
        # what `main` has since then allows no more, and takes nothing away
        (510, 503, ["has 503 lines of code, over the limit of 500; it had 502 already, and may not have more"]),
        (400, 502, []),
    ],
)
def test_a_file_is_held_to_what_it_had_where_the_branch_left_main(branch: Path, on_main: int, lines: int, over: list[str]) -> None:
    _git(branch, "checkout", "-q", "main")
    _write(branch, {LONG: _source(on_main, 52)})
    _git(branch, "commit", "-q", "-a", "-m", "main moves on")
    _git(branch, "checkout", "-q", "branch")
    _write(branch, {LONG: _source(lines, 52) + "# changed\n"})

    assert _over_limits(branch) == [f"{LONG} {said}" for said in over]


@pytest.mark.parametrize("options", [[], ["--all"]])
def test_no_test_is_run_with_a_file_over_a_limit(
    branch: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, options: list[str]
) -> None:
    _write(branch, {f"{PACKAGE}new.py": _source(501, 0)})
    ran = []

    def run(command: list[str], *, check: bool, **keywords: object) -> subprocess.CompletedProcess:
        if command[0] == "git":
            return subprocess.run(command, check=check, **keywords)
        ran.append(command)
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(model_tests, "changed", partial(model_tests.changed, branch))
    monkeypatch.setattr(model_tests, "over_limits", partial(model_tests.over_limits, root=branch))
    monkeypatch.setattr(model_tests, "plan", lambda paths: TWO_FILES)
    monkeypatch.setattr(model_tests, "subprocess", SimpleNamespace(run=run))
    monkeypatch.setattr(sys, "argv", ["model_tests.py", *options])

    assert model_tests.main() == 1
    assert [command[:2] for command in ran] == [["uv", "sync"], ["uv", "run"]] and "ruff" in ran[1]
    assert f"{PACKAGE}new.py has 501 lines of code, over the limit of 500\n" in capsys.readouterr().out


CASES = """import pytest
from logistics_optim.registry import list_models

NAMES = [spec.name for spec in list_models()]


@pytest.mark.parametrize("name", NAMES)
def test_by_name(name): ...


@pytest.mark.parametrize("spec", list_models(), ids=lambda spec: spec.name)
def test_by_spec(spec): ...


@pytest.mark.parametrize(("name", "other"), [(NAMES[0], 1), (NAMES[1], 2)])
def test_with_another_parameter(name, other): ...


@pytest.mark.parametrize("word", ["a", "b"])
def test_that_names_no_model(word): ...


def test_without_parameters(): ...
"""


def _collect(directory: Path, *arguments: str) -> subprocess.CompletedProcess:
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *arguments]
    return subprocess.run(command, cwd=directory, check=False, capture_output=True, text=True)


def test_a_test_whose_marker_comes_from_another_file_is_in_one_part(tmp_path: Path) -> None:
    """Nothing in the test file's own text says `mark.timed`."""
    (tmp_path / "timing_helpers.py").write_text("import pytest\ntimed = pytest.mark.timed\n")
    (tmp_path / "test_indirect.py").write_text("from timing_helpers import timed\n@timed\ndef test_slow(): ...\ndef test_other(): ...\n")

    found = []
    for part in model_tests.parts(model_tests.Plan(whole=("test_indirect.py",))):
        options = part.command()[part.command().index("-m") :]
        found.append([line for line in _collect(tmp_path, *options).stdout.splitlines() if "::" in line])

    assert found == [["test_indirect.py::test_other"], ["test_indirect.py::test_slow"]]


def test_models_keeps_the_cases_of_those_models_and_the_cases_that_name_none(tmp_path: Path) -> None:
    """With the real registry: a case parametrized by a model's name or by its spec is left out for another
    model, and a case that names no model stays."""
    shutil.copy(ROOT / "tests" / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_cases.py").write_text(CASES)
    names = [spec.name for spec in list_models()]
    asked, another = names[0], names[1]

    every = [line for line in _collect(tmp_path).stdout.splitlines() if "::" in line]
    kept = [line for line in _collect(tmp_path, f"--models={asked}").stdout.splitlines() if "::" in line]

    assert len(every) == 2 * len(names) + 2 + 2 + 1
    assert kept == [
        f"test_cases.py::test_by_name[{asked}]",
        f"test_cases.py::test_by_spec[{asked}]",
        f"test_cases.py::test_with_another_parameter[{asked}-1]",
        "test_cases.py::test_that_names_no_model[a]",
        "test_cases.py::test_that_names_no_model[b]",
        "test_cases.py::test_without_parameters",
    ]
    both = [line for line in _collect(tmp_path, f"--models={asked},{another}").stdout.splitlines() if "::" in line]
    assert len(both) == len(kept) + 3
    # of no model
    neither = [line for line in _collect(tmp_path, "--models=none").stdout.splitlines() if "::" in line]
    assert neither == kept[3:]


@pytest.mark.parametrize("asked", ["", "no_such_model", "Model7"])
def test_models_refuses_a_name_that_is_no_models(tmp_path: Path, asked: str) -> None:
    shutil.copy(ROOT / "tests" / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_cases.py").write_text(CASES)

    refused = _collect(tmp_path, f"--models={asked},{list_models()[0].name}" if asked else "--models=")

    assert refused.returncode == pytest.ExitCode.USAGE_ERROR
    assert "no model is named" in refused.stderr
