import importlib
import inspect
import re
from pathlib import Path

import pytest

from logistics_optim.registry import list_models

SPECS = {spec.name: spec for spec in list_models()}

SECTIONS = [
    "Final input (`schema.py`)",
    "Raw input (`raw_schema.py`)",
    "Computation (`compute.py`)",
    "Range, precision and checks",
    "Plots, example, registry",
]


def _module(name: str):
    return importlib.import_module(f"logistics_optim.models.{name}")


def _readme_lines(name: str) -> list[str]:
    """The README's lines outside fenced code blocks."""
    text = (Path(_module(name).__file__).parent / "README.md").read_text()
    lines, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced:
            lines.append(line)
    return lines


def _exported_functions(name: str) -> list[str]:
    module = _module(name)
    return [
        export
        for export in module.__all__
        if export not in ("SPEC", "EXAMPLE")
        and callable(getattr(module, export))
        and not inspect.isclass(getattr(module, export))
    ]


@pytest.mark.parametrize("name", sorted(SPECS))
def test_readme_starts_with_the_model_title(name):
    first = _readme_lines(name)[0]
    # the registry reads the title from this line, so it is only checked for its shape
    assert re.fullmatch(r"# Model \d+: .+", first)


@pytest.mark.parametrize("name", sorted(SPECS))
def test_readme_has_the_common_sections_in_order(name):
    sections = [line[3:].strip() for line in _readme_lines(name) if line.startswith("## ")]
    assert sections == SECTIONS


@pytest.mark.parametrize("name", sorted(SPECS))
def test_every_exported_function_has_a_heading(name):
    headings = [line[4:].strip() for line in _readme_lines(name) if line.startswith("### ")]
    functions = _exported_functions(name)
    assert functions
    missing = [f for f in functions if not any(h.startswith(f"`{f}(") for h in headings)]
    assert not missing, f"no `### `name(...)`` heading for {missing}"


# the functions whose headings belong in a section other than Computation
PLUMBING = {"check_computable", "raised_precision_needed", "precompute", "postcheck", "table_rows", "work"}


def _headings_by_section(name: str) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = ""
    for line in _readme_lines(name):
        if line.startswith("## "):
            current = line[3:].strip()
        elif line.startswith("### "):
            sections.setdefault(current, []).append(line[4:].strip())
    return sections


@pytest.mark.parametrize("name", sorted(SPECS))
def test_every_plot_has_a_heading_under_plots_and_the_checks_under_range(name):
    sections = _headings_by_section(name)
    plots = [plot.__name__ for plot in SPECS[name].plots.values()]
    plumbing = [f for f in _exported_functions(name) if f in PLUMBING]

    def missing(functions: list[str], section: str) -> list[str]:
        return [f for f in functions if not any(h.startswith(f"`{f}(") for h in sections.get(section, []))]

    assert missing(plots, "Plots, example, registry") == []
    assert missing(plumbing, "Range, precision and checks") == []


def test_a_function_without_a_heading_is_found(monkeypatch):
    # the check above reads __all__, so a new export without a heading fails it
    module = _module("single_base_single_lru")
    monkeypatch.setattr(module, "__all__", [*module.__all__, "no_such_heading"], raising=True)
    monkeypatch.setattr(module, "no_such_heading", lambda: None, raising=False)
    with pytest.raises(AssertionError, match="no_such_heading"):
        test_every_exported_function_has_a_heading("single_base_single_lru")


# an inline link or image, `[text](target)`, or a reference definition, `[label]: target`
_LINK_TARGETS = re.compile(r"\]\(\s*<?([^)\s>]+)|^\s{0,3}\[[^\]]+\]:\s*<?(\S+?)>?(?:\s|$)|(?:href|src)=[\"']([^\"']+)")


def _relative_links(lines: list[str]) -> list[str]:
    targets = [
        next(group for group in match.groups() if group)
        for line in lines
        for match in _LINK_TARGETS.finditer(line)
    ]
    return [target for target in targets if not re.match(r"(https?|mailto):|#", target)]


@pytest.mark.parametrize("name", sorted(SPECS))
def test_readme_has_no_relative_links(name):
    # a link to a file beside the README works on GitHub and breaks wherever
    # the README is rendered away from the repository
    assert _relative_links(_readme_lines(name)) == []


def test_a_relative_link_is_found():
    lines = ["See [the schema](schema.py), ![chart](images/a.png) and", "[ref]: ../README.md", '<img src="b.png">']
    assert _relative_links(lines) == ["schema.py", "images/a.png", "../README.md", "b.png"]
    assert _relative_links(["[GitHub](https://github.com) and [above](#final-input)"]) == []
