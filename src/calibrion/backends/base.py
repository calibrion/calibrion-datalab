"""The Backend protocol is the open/paid seam.

Operations call these four methods and never know whether components run in
process or on Calibrion's servers. A cloud backend implements the same protocol
by sending the dataset plus component names over HTTP and returning the same
Report / Dataset / RepairLog types.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from calibrion.adapt.base import Selector
    from calibrion.build.base import Generator, Source
    from calibrion.dataset import Dataset
    from calibrion.findings import RepairLog, Report
    from calibrion.quality.base import Check
    from calibrion.repair.base import Fix


class Backend(Protocol):
    name: str

    def run_checks(self, ds: Dataset, checks: list[Check]) -> Report: ...

    def run_fixes(self, ds: Dataset, report: Report, fixes: list[Fix]) -> tuple[Dataset, RepairLog]: ...

    def run_selector(self, ds: Dataset, selector: Selector) -> list[float]: ...

    def run_generator(self, source: Source, generator: Generator, spec: dict, n: int) -> Dataset: ...
