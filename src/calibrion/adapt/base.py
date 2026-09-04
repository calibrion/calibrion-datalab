"""Selector: the component type of the adapt module. Scores rows, does not decide."""

from __future__ import annotations

from abc import abstractmethod

from calibrion.component import Component
from calibrion.dataset import Dataset, Row


class Selector(Component):
    """Returns one relevance score per row, higher = more in-domain.

    Thresholding and top-k happen in `adapt.run`, so every selector gets both.
    """

    def __init__(self, query: str | None = None, examples: list[Row] | None = None):
        if not query and not examples:
            raise ValueError("A selector needs a query, examples, or both")
        self.query = query
        self.examples = examples or []

    @abstractmethod
    def run(self, ds: Dataset) -> list[float]: ...
