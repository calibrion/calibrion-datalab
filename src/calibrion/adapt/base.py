"""Selector: the component type of the adapt module. Scores rows, does not decide."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from calibrion.dataset import Dataset, Row

_REGISTRY: dict[str, type[Selector]] = {}


class Selector(ABC):
    """Returns one relevance score per row, higher = more in-domain.

    Thresholding and top-k happen in `adapt.run`, so every selector gets both.
    """

    name: ClassVar[str]
    description: ClassVar[str] = ""
    requires: ClassVar[frozenset[str]] = frozenset()

    def __init__(self, query: str | None = None, examples: list[Row] | None = None):
        if not query and not examples:
            raise ValueError("A selector needs a query, examples, or both")
        self.query = query
        self.examples = examples or []

    @abstractmethod
    def score(self, ds: Dataset) -> list[float]: ...


def register(cls: type[Selector]) -> type[Selector]:
    _REGISTRY[cls.name] = cls
    return cls


def get_selector(name: str, **kw) -> Selector:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown selector {name!r}. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name](**kw)


def all_selectors() -> list[str]:
    return sorted(_REGISTRY)
