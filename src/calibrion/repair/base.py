"""Fix: the component type of the repair module."""

from __future__ import annotations

from abc import abstractmethod
from typing import ClassVar

from calibrion.component import Component
from calibrion.dataset import Dataset
from calibrion.findings import Change, Report


class Fix(Component):
    """Acts on findings, never on raw data.

    `consumes` lists the checks this fix responds to (None = any). `run` returns
    the new Dataset and a Change per row it touched.
    """

    consumes: ClassVar[frozenset[str] | None] = None

    @abstractmethod
    def run(self, ds: Dataset, report: Report) -> tuple[Dataset, list[Change]]: ...
