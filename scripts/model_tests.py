"""Run the tests that the changes since `origin/main` can reach, and no others:

    uv run python scripts/model_tests.py           # sync, lint, and run them
    uv run python scripts/model_tests.py --list    # only say which
    uv run python scripts/model_tests.py --all     # every test

A test file is run when it changed or imports a changed file, directly or through other files of the
repository (`reach()`). A model built on another imports it, so a change to a model runs its tests and those of
the models built on it.

Some test files go over every registered model (`goes_over_every_model()`): they list the registry's models, or
take from it a model whose name they do not write out. They are run whenever a changed file is imported by a
model. When nothing changed but files of models and test files, they are run with `--models` (tests/conftest.py),
which leaves out their cases that the name of another model parametrizes: only the cases of the changed models
and of the models built on them are run. A test file that changed itself is run whole.

The tests run in parallel, on `WORKERS` workers, but for those that assert a measured time, which would fail for
what the other workers do. These have the marker `timed`, which a new test of a measured time needs too, and run
after the others, by themselves, in one process. By hand: `uv run pytest -m timed`. When a module that is no
model's changed, the timed cases that a model's name parametrizes run only for the models that import it, unless
their test file, or a test file it imports, changed too.

A change of nothing but the version, in `pyproject.toml` and the lock, runs nothing by itself.

Before any test, also with `--all`, the Python files that changed are held to the limits of a file (`LIMITS`): at most
500 lines of code, without blank lines, comments and docstrings, and 50 functions, methods and nested ones among
them. A file that was over a limit where the branch left `origin/main` may not have more than it had there; one that
was moved is a new file.

Every test is run when a changed file is imported by no test and by no model (a dependency in the lock, an
example workbook), and when the imports cannot be read: a file that does not parse, or a module named by a
string that is put together, other than a model's."""

import argparse
import ast
import functools
import io
import re
import shlex
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "origin/main"
# where an imported module's file is looked for
IMPORT_ROOTS = ("src/", "tests/")
MODELS_DIR = "src/logistics_optim/models/"
MODELS_PACKAGE = "logistics_optim.models."
REGISTRY = "src/logistics_optim/registry.py"
# no test reads these
UNTESTED = ("README.md", "LICENSE", ".gitignore", ".github/*")
# where a release's number is written, and nothing else of the change counts
VERSIONED = ("pyproject.toml", "uv.lock")
# functions that import the module they are given
IMPORTERS = ("import_module", "find_spec", "__import__", "importorskip")
WORKERS = 6
# pytest's exit status when it ran no test
NO_TESTS = 5
# the marker of the tests that assert a measured time (pyproject.toml)
TIMED = "timed"
# what `--models` takes for no model (tests/conftest.py)
NO_MODEL = "none"
# the most that a Python file may have of each (`_counts`)
LIMITS = {"lines of code": 500, "functions": 50}
DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+")


def _module_files(name: str, root: Path) -> set[str]:
    """What importing the module `name` runs of the repository: its file, and the `__init__.py` of its packages."""
    parts = name.split(".")
    stems = [base + "/".join(parts[: depth + 1]) for base in IMPORT_ROOTS for depth in range(len(parts))]
    return {file for stem in stems for file in (f"{stem}.py", f"{stem}/__init__.py") if (root / file).is_file()}


@functools.cache
def _tree(path: str, root: Path) -> ast.Module:
    try:
        return ast.parse((root / path).read_text(), filename=path)
    except UnicodeDecodeError as error:
        raise ValueError(f"{path} is not text: {error}") from error


def _pieces(node: ast.AST) -> list[str] | None:
    """The written-out pieces of a string that is put together: an f-string, `"a." + b`, `"a.%s" % b`,
    `"a.{}".format(b)`. None for anything else."""
    if isinstance(node, ast.JoinedStr):
        parts = node.values
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Mod):
        parts = [node.left, node.right]
        while isinstance(parts[0], ast.BinOp):
            parts[:1] = [parts[0].left, parts[0].right]
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        parts = [node.func.value]
    else:
        return None
    texts = [part.value for part in parts if isinstance(part, ast.Constant) and isinstance(part.value, str)]
    return [piece for text in texts for piece in re.split("[{%]", text)[:1]]


@dataclass(frozen=True)
class Named:
    """How a file names modules other than by an import statement. `given`: to an importer (`IMPORTERS`), written
    out in full, and to the registry's `get_model("...")`, there or in a constant of the file: imports.
    `mentioned`: every other dotted string, whatever it is for (a patch target; a mere mention). `every_model`:
    it uses the registry's `list_models` or `get_model` in any other way, or puts a model's module name
    together. `unread`: the lines where a
    module that is no model is named in a way that cannot be read: an importer given anything else, and a string
    put together of which a piece is a module of the repository followed by a dot."""

    given: frozenset[str]
    mentioned: frozenset[str]
    every_model: bool
    unread: tuple[int, ...]


REGISTRY_FUNCTIONS = ("list_models", "get_model")


@functools.cache
def named(path: str, root: Path = ROOT) -> Named:
    tree = _tree(path, root)
    # a name is a constant when the file binds it once, at its top, to a string
    bound = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load)]
    bound += [node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)]
    constants = {
        node.targets[0].id: node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str) and bound.count(node.targets[0].id) == 1
    }
    given, mentioned, unread, every_model = set(), set(), set(), False
    # each use of the registry's two functions, by any name: taken off again where it is `get_model("name")`
    uses = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and DOTTED_NAME.fullmatch(node.value.strip(".")):
            mentioned.add(node.value.strip("."))
        pieces = [piece for piece in _pieces(node) or [] if piece.endswith(".") and _module_files(piece.strip("."), root)]
        every_model |= MODELS_PACKAGE in pieces
        if pieces and MODELS_PACKAGE not in pieces:
            unread.add(node.lineno)
        if isinstance(node, ast.ImportFrom | ast.Import):
            imported_names = [alias for alias in node.names if alias.name.split(".")[-1] in REGISTRY_FUNCTIONS]
            # under another name, or all of them: its uses cannot be told
            every_model |= any(alias.asname or alias.name == "list_models" for alias in imported_names)
        uses += (isinstance(node, ast.Name) and node.id in REGISTRY_FUNCTIONS) or (
            isinstance(node, ast.Attribute) and node.attr in REGISTRY_FUNCTIONS
        )
        if not isinstance(node, ast.Call):
            continue
        called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        first = node.args[0] if node.args else None
        literal = first.value if isinstance(first, ast.Constant) and isinstance(first.value, str) else None
        if called == "get_model" and isinstance(first, ast.Name):
            literal = constants.get(first.id)
        if called == "get_model" and literal is not None:
            given.add(MODELS_PACKAGE + literal)
            uses -= 1
        elif called in IMPORTERS and literal is not None and not literal.startswith("."):
            given.add(literal)
        elif called in IMPORTERS and MODELS_PACKAGE not in (_pieces(first) or []):
            unread.add(node.lineno)
    return Named(frozenset(given), frozenset(mentioned - given), every_model or uses > 0, tuple(sorted(unread)))


def imported(path: str, root: Path = ROOT, *, mentions: bool = True) -> set[str]:
    """The repository's files that `path` imports itself, anywhere in it: by an import statement, or by a name
    given to an importer or to `get_model()`; with `mentions`, also every module a dotted string of it names."""
    package = path.removesuffix(".py").removesuffix("/__init__").split("/")
    package = package[1:] if path.endswith("/__init__.py") else package[1:-1]
    names = set(named(path, root).given | (named(path, root).mentioned if mentions else set()))
    for node in ast.walk(_tree(path, root)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            above = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*above, *(node.module.split(".") if node.module else [])])
            names |= {module, *(f"{module}.{alias.name}" for alias in node.names)}
    return {file for name in names for file in _module_files(name, root)} - {path}


@functools.cache
def reach(path: str, root: Path = ROOT, *, mentions: bool = True) -> frozenset[str]:
    """`path` and every file of the repository that running it imports, directly or through other files; with
    `mentions`, also what their dotted strings name."""
    reached, new = {path}, [path]
    while new:
        found = imported(new.pop(), root, mentions=mentions) - reached
        reached |= found
        new += found
    return frozenset(reached)


def models(root: Path = ROOT) -> list[str]:
    return sorted(path.parent.name for path in (root / MODELS_DIR).glob("*/__init__.py"))


def test_files(root: Path = ROOT) -> list[str]:
    """Every file pytest collects, in any directory of `tests/`."""
    found = {path for pattern in ("test_*.py", "*_test.py") for path in (root / "tests").rglob(pattern)}
    return sorted(path.relative_to(root).as_posix() for path in found)


def model_of(path: str) -> str | None:
    """The model whose package `path` is in."""
    parts = path.removeprefix(MODELS_DIR).split("/")
    return parts[0] if path.startswith(MODELS_DIR) and len(parts) > 1 else None


def goes_over_every_model(test_file: str, root: Path = ROOT) -> bool:
    """It, or a file it imports, takes models from the registry other than by `get_model("name")`. The
    registry's own doing so, which every model's package imports, is not the test's."""
    return any(named(file, root).every_model for file in reach(test_file, root) - {REGISTRY})


@dataclass(frozen=True)
class Plan:
    """`whole`: the test files to run with every case. `narrowed`: those to run with the cases of `models` only,
    of the cases that a model's name parametrizes. `timed_narrowed`: those of `whole` whose timed cases are
    narrowed to `models` in the same way."""

    whole: tuple[str, ...] = ()
    narrowed: tuple[str, ...] = ()
    models: tuple[str, ...] = ()
    timed_narrowed: tuple[str, ...] = ()


def plan(paths: list[str], root: Path = ROOT) -> Plan:
    """What a change to `paths` needs run."""
    tests = test_files(root)
    everything = Plan(whole=tuple(tests))
    # a model's README is read through its package
    paths = sorted(
        {f"{MODELS_DIR}{model_of(path)}/__init__.py" if model_of(path) and not path.endswith(".py") else path for path in paths}
    )
    paths = [path for path in paths if not any(fnmatchcase(path, pattern) for pattern in UNTESTED)]
    if not paths:
        return Plan()
    try:
        packages = {name: reach(f"{MODELS_DIR}{name}/__init__.py", root) for name in models(root)}
        reached = {test: reach(test, root) for test in tests}
        if any(named(file, root).unread for file in set().union(*packages.values(), *reached.values()) - {REGISTRY}):
            return everything
        imports = [reach(start, root, mentions=False) for start in [*tests, *(f"{MODELS_DIR}{name}/__init__.py" for name in packages)]]
        over = {test for test in tests if goes_over_every_model(test, root)}
    except (SyntaxError, ValueError):
        return everything
    # a string that names a file is not enough: something has to import it
    if any(not any(path in found for found in imports) for path in paths):
        return everything
    # a model changed when its package imports a changed file, or holds one
    changed_models = sorted(
        name for name, package in packages.items() if any(path in package or model_of(path) == name for path in paths)
    )
    hit = {test for test in tests if any(path in reached[test] for path in paths)}
    if changed_models:
        hit |= over
    # with a module that is no model's changed, a case of any model may run it, but how long a model takes changes
    # only with what the model imports
    if not all(model_of(path) or path in tests for path in paths):
        test_side = [path for path in paths if path.startswith("tests/")]
        timed_narrowed = {test for test in hit if not any(path in reached[test] for path in test_side)}
        return Plan(tuple(sorted(hit)), (), tuple(changed_models) if timed_narrowed else (), tuple(sorted(timed_narrowed)))
    # a file that changed, or that imports a changed test file, is run whole
    beside_models = [path for path in paths if not model_of(path)]
    narrowed = {test for test in hit & over if not any(path in reached[test] for path in beside_models)}
    return Plan(tuple(sorted(hit - narrowed)), tuple(sorted(narrowed)), tuple(changed_models) if narrowed else ())


@dataclass(frozen=True)
class Part:
    """One run of pytest: the timed tests of `files`, or the others. Which are timed, only pytest knows: the marker
    may come from a file that the test file imports. `models`: only the cases of these, of those that a model's
    name parametrizes; None: every case."""

    files: tuple[str, ...]
    timed: bool
    models: tuple[str, ...] | None

    def command(self) -> list[str]:
        how = ["-m", TIMED] if self.timed else ["-m", f"not {TIMED}", "-n", str(WORKERS), "--dist", "loadgroup"]
        narrowed = [] if self.models is None else [f"--models={','.join(self.models) or NO_MODEL}"]
        return ["uv", "run", "--locked", "pytest", "-q", *how, *narrowed, *self.files]


def parts(planned: Plan) -> list[Part]:
    """The runs of pytest that `planned` takes, one after the other, the timed tests last."""
    timed_whole = tuple(file for file in planned.whole if file not in planned.timed_narrowed)
    found = [
        Part(planned.whole, False, None),
        Part(planned.narrowed, False, planned.models),
        Part(timed_whole, True, None),
        Part(planned.narrowed + planned.timed_narrowed, True, planned.models),
    ]
    return [part for part in found if part.files]


def failures(statuses: dict[Part, int]) -> list[Part]:
    """The parts that failed, by pytest's exit statuses. The timed part may find no test: the other one ran them
    all. The other may find none only where the timed one ran some of its files' tests."""
    ran = {file for part, status in statuses.items() if part.timed and status == 0 for file in part.files}
    return [
        part
        for part, status in statuses.items()
        if status not in (0, NO_TESTS) or (status == NO_TESTS and not part.timed and ran.isdisjoint(part.files))
    ]


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def only_the_version(path: str, base: str, root: Path = ROOT) -> bool:
    """`path` differs from `base` in one line, the version under this package's name."""
    lines = git("diff", "-U1", base, "--", path, root=root).splitlines()
    lines = lines[next((i for i, line in enumerate(lines) if line.startswith("@@")), len(lines)) + 1 :]
    changed_lines = [line for line in lines if line[:1] in ("+", "-")]
    return (
        len(changed_lines) == 2
        and lines[:1] == [' name = "logistics-optim"']
        and all(re.fullmatch(r'[+-]version = "[^"]+"', line) for line in changed_lines)
    )


def changed(root: Path = ROOT) -> list[str]:
    """What differs from the commit this branch left `origin/main` at, committed or not, but for a file of which
    only the package's version changed."""
    base = git("merge-base", BASE, "HEAD", root=root).strip()
    tracked = git("diff", "--name-only", "--no-renames", "-z", base, root=root).split("\0")
    untracked = git("ls-files", "--others", "--exclude-standard", "-z", root=root).split("\0")
    return sorted({path for path in [*tracked, *untracked] if path and not (path in VERSIONED and only_the_version(path, base, root))})


def _counts(source: str) -> dict[str, int]:
    """What `LIMITS` limits. A line with code and a comment is code, and so are the lines of a string that is no docstring."""
    lines = source.split("\n")
    nodes = list(ast.walk(ast.parse(source)))
    no_code = {
        token.start[0]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT and not lines[token.start[0] - 1][: token.start[1]].strip()
    }
    for node in nodes:
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) and ast.get_docstring(node) is not None:
            no_code |= set(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    return {
        "lines of code": sum(bool(line.strip()) and number not in no_code for number, line in enumerate(lines, start=1)),
        "functions": sum(isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) for node in nodes),
    }


def over_limits(paths: list[str], root: Path = ROOT) -> list[str]:
    """Those of the changed files `paths` that are over a limit, a line for each limit, but for a file that was over
    it already where the branch left `origin/main` and has no more now."""
    found = []
    for path in paths:
        if not path.endswith(".py") or not (root / path).is_file():
            continue
        over = {what: count for what, count in _counts((root / path).read_text()).items() if count > LIMITS[what]}
        if not over:
            continue
        base = git("merge-base", BASE, "HEAD", root=root).strip()
        was_there = git("ls-tree", "--name-only", base, "--", path, root=root)
        before = _counts(git("show", f"{base}:{path}", root=root) if was_there else "")
        for what, count in over.items():
            if count > max(before[what], LIMITS[what]):
                had = f"; it had {before[what]} already, and may not have more" if before[what] > LIMITS[what] else ""
                found.append(f"{path} has {count} {what}, over the limit of {LIMITS[what]}{had}")
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="say what would be run, and run nothing")
    parser.add_argument("--all", action="store_true", help="run every test, whatever changed")
    args = parser.parse_args()

    paths = changed()
    planned = Plan(whole=tuple(test_files())) if args.all else plan(paths)
    to_run = parts(planned)
    every = len(test_files())
    if not to_run:
        print("no test to run")
    for part in to_run:
        which = "every case" if part.models is None else f"the cases of {', '.join(part.models) or 'no model'}"
        how = f"on {WORKERS} workers, but for the timed tests"
        if part.timed:
            how = "their timed tests if they have any, after the others and by themselves"
        print(f"{len(part.files)} of {every} test files, {which}, {how}:")
        same = part.timed and any(part.files == other.files for other in to_run if not other.timed)
        print("  the same files" if same else "\n".join(f"  {file}" for file in part.files))
    if args.list:
        return 0
    for command in (["uv", "sync", "--locked", "-q"], ["uv", "run", "--locked", "ruff", "check", "."]):
        if subprocess.run(command, cwd=ROOT, check=False).returncode:
            print(f"FAILED: {shlex.join(command)}")
            return 1
    if over := over_limits(paths):
        print("\n".join(over), "FAILED: a changed file is over a limit, and no test was run", sep="\n")
        return 1
    failed = failures({part: subprocess.run(part.command(), cwd=ROOT, check=False).returncode for part in to_run})
    for part in failed:
        print(f"FAILED: {shlex.join(part.command()[: -len(part.files)])} (of {len(part.files)} test files)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
