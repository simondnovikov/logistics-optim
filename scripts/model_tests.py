"""Run the tests that the changes since `origin/main` can reach, and no others:

    uv run python scripts/model_tests.py           # sync, lint, and run them
    uv run python scripts/model_tests.py --list    # only say which
    uv run python scripts/model_tests.py --all     # every test

A test file is run when it changed or imports a changed file, directly or through other files of the
repository (`reach()`). A model built on another imports it, so a change to a model runs its tests and those of
the models built on it.

Some test files go over every registered model: they import the registry and are not named after a model. They
are run whenever a changed file is imported by a model. When only files of models changed, of their cases that a
model's name parametrizes only those of the changed models and the models built on them are run (`--models`,
tests/conftest.py).

Every test is run when a changed file is imported by no test and by no model (the lock, an example workbook), and
when the imports cannot be read: a file that does not parse, or a module named by a string that is put together
anywhere but in the registry and the files that go over every model."""

import argparse
import ast
import functools
import re
import subprocess
import sys
from fnmatch import fnmatchcase
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "origin/main"
# where an imported module's file is looked for
IMPORT_ROOTS = ("src/", "tests/")
MODELS_DIR = "src/logistics_optim/models/"
REGISTRY = "src/logistics_optim/registry.py"
# no test reads these
UNTESTED = ("README.md", "LICENSE", ".gitignore", ".github/*")
# functions that import the module they are given
IMPORTERS = ("import_module", "find_spec", "__import__", "importorskip")
DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)+")


def _module_files(name: str, root: Path) -> set[str]:
    """What importing the module `name` runs of the repository: its file, and the `__init__.py` of its packages."""
    parts = name.split(".")
    stems = [base + "/".join(parts[: depth + 1]) for base in IMPORT_ROOTS for depth in range(len(parts))]
    return {file for stem in stems for file in (f"{stem}.py", f"{stem}/__init__.py") if (root / file).is_file()}


@functools.cache
def _tree(path: str, root: Path) -> ast.Module:
    return ast.parse((root / path).read_text())


def _literal_start(node: ast.AST) -> str | None:
    """The text a string that is put together starts with: an f-string, `"a." + b`, `"a.%s" % b`, `"a.{}".format(b)`."""
    if isinstance(node, ast.JoinedStr):
        node = node.values[0] if node.values else None
    elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Mod):
        while isinstance(node, ast.BinOp):
            node = node.left
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "format":
        node = node.func.value
    else:
        return None
    return re.split("[{%]", node.value)[0] if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _named(path: str, root: Path) -> tuple[set[str], list[int]]:
    """The modules that `path` names in a string it hands to a call (`import_module("a.b")`,
    `monkeypatch.setattr("a.b.f", ...)`), and the lines where it names one in a way that cannot be read: an
    importer (`IMPORTERS`) given anything but a name written out in full, and a string put together that starts
    with a module of the repository, whatever it is given to."""
    names, unread = set(), []
    for node in ast.walk(_tree(path, root)):
        start = _literal_start(node)
        if start is not None and DOTTED_NAME.fullmatch(start + "x") and _module_files(start.rstrip("."), root):
            unread.append(node.lineno)
        if not isinstance(node, ast.Call):
            continue
        called = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
        first = node.args[0].value if node.args and isinstance(node.args[0], ast.Constant) else None
        if isinstance(first, str) and not first.startswith(".") and (called in IMPORTERS or DOTTED_NAME.fullmatch(first)):
            names.add(first)
        elif called in IMPORTERS:
            unread.append(node.lineno)
    return names, sorted(set(unread))


def unresolved_imports(path: str, root: Path = ROOT) -> list[int]:
    """The lines where `path` names a module in a way `reach()` cannot follow."""
    return _named(path, root)[1]


def imported(path: str, root: Path = ROOT) -> set[str]:
    """The repository's files that `path` imports itself, anywhere in it: by an import statement, or named in a
    string that a call is given first."""
    package = path.removesuffix(".py").removesuffix("/__init__").split("/")
    package = package[1:] if path.endswith("/__init__.py") else package[1:-1]
    names = set(_named(path, root)[0])
    for node in ast.walk(_tree(path, root)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            above = package[: len(package) - node.level + 1] if node.level else []
            module = ".".join([*above, *(node.module.split(".") if node.module else [])])
            names |= {module, *(f"{module}.{alias.name}" for alias in node.names)}
    return {file for name in names for file in _module_files(name, root)} - {path}


@functools.cache
def reach(path: str, root: Path = ROOT) -> frozenset[str]:
    """`path` and every file of the repository that running it imports, directly or through other files."""
    reached, new = {path}, [path]
    while new:
        found = imported(new.pop(), root) - reached
        reached |= found
        new += found
    return frozenset(reached)


def models(root: Path = ROOT) -> list[str]:
    return sorted(path.parent.name for path in (root / MODELS_DIR).glob("*/__init__.py"))


def test_files(root: Path = ROOT) -> list[str]:
    return sorted(path.relative_to(root).as_posix() for path in (root / "tests").glob("test_*.py"))


def model_of(path: str) -> str | None:
    """The model whose package `path` is in."""
    parts = path.removeprefix(MODELS_DIR).split("/")
    return parts[0] if path.startswith(MODELS_DIR) and len(parts) > 1 else None


def goes_over_every_model(test_file: str, root: Path = ROOT) -> bool:
    """It takes the models from the registry, and is no model's own file (which takes its own model from it)."""
    own = Path(test_file).stem.removeprefix("test_") in models(root)
    return not own and REGISTRY in reach(test_file, root)


def plan(paths: list[str], root: Path = ROOT) -> tuple[list[str], list[str] | None]:
    """The test files that a change to `paths` needs run, and the models to keep the cases of in the files that
    go over every model (None: every case)."""
    tests = test_files(root)
    # a model's README is read through its package
    paths = sorted(
        {f"{MODELS_DIR}{model_of(path)}/__init__.py" if model_of(path) and not path.endswith(".py") else path for path in paths}
    )
    paths = [path for path in paths if not any(fnmatchcase(path, pattern) for pattern in UNTESTED)]
    if not paths:
        return [], None
    try:
        packages = {name: reach(f"{MODELS_DIR}{name}/__init__.py", root) for name in models(root)}
        reached = {test: reach(test, root) for test in tests}
        known = {REGISTRY, *(test for test in tests if goes_over_every_model(test, root))}
        files_read = set().union(*packages.values(), *reached.values())
        if any(unresolved_imports(file, root) for file in files_read - known):
            return tests, None
    except (SyntaxError, ValueError):
        return tests, None
    # a model changed when its package imports a changed file, or holds one
    changed_models = sorted(
        name for name, package in packages.items() if any(path in package or model_of(path) == name for path in paths)
    )
    hit = {path: [test for test in tests if path in reached[test]] for path in paths}
    if any(not hit[path] and not any(path in reached for reached in packages.values()) for path in paths):
        return tests, None
    files = {test for found in hit.values() for test in found}
    if changed_models:
        files |= {test for test in tests if goes_over_every_model(test, root)}
    return sorted(files), changed_models if all(model_of(path) for path in paths) else None


def git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout


def changed(root: Path = ROOT) -> list[str]:
    """What differs from the commit this branch left `origin/main` at, committed or not."""
    base = git("merge-base", BASE, "HEAD", root=root).strip()
    tracked = git("diff", "--name-only", "--no-renames", "-z", base, root=root).split("\0")
    untracked = git("ls-files", "--others", "--exclude-standard", "-z", root=root).split("\0")
    return sorted({path for path in [*tracked, *untracked] if path})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="say what would be run, and run nothing")
    parser.add_argument("--all", action="store_true", help="run every test, whatever changed")
    args = parser.parse_args()

    files, kept = (test_files(), None) if args.all else plan(changed())
    every = len(test_files())
    cases = f", the cases of {', '.join(kept)}" if kept is not None else ""
    print(f"{len(files)} of {every} test files{cases}:" if files else "no test to run")
    for file in files:
        print(f"  {file}")
    if args.list:
        return 0
    commands = [["uv", "sync", "--locked", "-q"], ["uv", "run", "--locked", "ruff", "check", "."]]
    if files:
        commands.append(["uv", "run", "--locked", "pytest", "-q", *files, *([f"--models={','.join(kept)}"] if kept is not None else [])])
    for command in commands:
        if subprocess.run(command, cwd=ROOT, check=False).returncode:
            print(f"FAILED: {' '.join(command[:5])}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
