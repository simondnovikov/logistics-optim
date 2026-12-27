"""How often a test's subject calls a function."""

from types import ModuleType

import pytest


def counted(monkeypatch: pytest.MonkeyPatch, module: ModuleType, name: str) -> list[int]:
    """[0], and in it from now on how often the function `name` of `module` is called."""
    calls, original = [0], getattr(module, name)

    def call(*arguments, **keywords):
        calls[0] += 1
        return original(*arguments, **keywords)

    monkeypatch.setattr(module, name, call)
    return calls
