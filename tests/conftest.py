import pytest

from logistics_optim.registry import list_models


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--models",
        default=None,
        help="of the cases that a registered model parametrizes, run only those of these models (comma-separated; none: of no model)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """With `--models`, a case whose parameters name registered models, none of them asked for, is left out
    (scripts/model_tests.py). A case that names no model is run."""
    asked = config.getoption("--models")
    if asked is None:
        return
    kept = set(asked.split(",")) if asked != "none" else set()
    names = {spec.name for spec in list_models()}
    if not kept <= names:
        raise pytest.UsageError(f"--models: no model is named {', '.join(sorted(kept - names)) or 'nothing'}")
    left_out = [item for item in items if (named := _models_named(item, names)) and not named & kept]
    if left_out:
        config.hook.pytest_deselected(items=left_out)
        items[:] = [item for item in items if item not in left_out]


def _models_named(item: pytest.Item, names: set[str]) -> set[str]:
    """The models among the case's parameters, given by name or as their `ModelSpec`."""
    values = item.callspec.params.values() if hasattr(item, "callspec") else []
    given = [getattr(value, "name", value) for value in values]
    return {value for value in given if isinstance(value, str) and value in names}
