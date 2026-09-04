"""repair: act on a Report and return a new Dataset plus a log of every change."""

from __future__ import annotations

from calibrion.backends import get_backend
from calibrion.dataset import Dataset
from calibrion.findings import RepairLog, Report
from calibrion.repair.base import Fix, all_fixes, get_fix, register, resolve
from calibrion.repair.fixes import drop as _drop  # noqa: F401


def run(ds: Dataset, report: Report, fixes: list[str | Fix] | None = None,
        backend: str | None = None) -> tuple[Dataset, RepairLog]:
    """Apply fixes in order. `fixes=None` applies the conservative default set."""
    return get_backend(backend).run_fixes(ds, report, resolve(fixes))


__all__ = ["Fix", "all_fixes", "get_fix", "register", "run"]
