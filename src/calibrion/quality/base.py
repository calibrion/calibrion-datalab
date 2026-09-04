"""Check: the component type of the quality module."""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Iterable
from typing import Any

from calibrion.component import Component
from calibrion.dataset import Dataset
from calibrion.findings import Finding


class Check(Component):
    """A dataset-level quality check.

    Checks see the whole dataset so duplicates, outliers, and calibration can be
    computed in one pass. Yield a Finding per (row, defect).
    """

    @abstractmethod
    def run(self, ds: Dataset) -> Iterable[Finding]: ...

    def notes(self, ds: Dataset, findings: list[Finding]) -> dict[str, Any]:
        """Optional extra numbers for the report summary row."""
        return {}
