"""Fix: the component type of the repair module."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from calibrion.dataset import Dataset, Row
from calibrion.findings import Change, Report

_REGISTRY: dict[str, type[Fix]] = {}


class Fix(ABC):
    """Acts on findings, never on raw data.

    `consumes` lists the checks this fix responds to (None = any). `apply`
    returns the new rows and a Change per row it touched.
    """

    name: ClassVar[str]
    description: ClassVar[str] = ""
    consumes: ClassVar[frozenset[str] | None] = None
    requires: ClassVar[frozenset[str]] = frozenset()
    default: ClassVar[bool] = True

    @abstractmethod
    def apply(self, ds: Dataset, report: Report) -> tuple[list[Row], list[Change]]: ...


def register(cls: type[Fix]) -> type[Fix]:
    _REGISTRY[cls.name] = cls
    return cls


def get_fix(name: str) -> Fix:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown fix {name!r}. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name]()


def all_fixes() -> list[str]:
    return sorted(_REGISTRY)


def default_fixes() -> list[Fix]:
    return [cls() for cls in _REGISTRY.values() if cls.default]


def resolve(fixes: list[str | Fix] | None) -> list[Fix]:
    if fixes is None:
        return default_fixes()
    return [get_fix(f) if isinstance(f, str) else f for f in fixes]
