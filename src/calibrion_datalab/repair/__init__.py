"""repair: act on a Report and return a new Dataset plus a log of every change."""

from __future__ import annotations

from calibrion_datalab.backend import get_backend
from calibrion_datalab.component import Fix, Registry
from calibrion_datalab.dataset import Dataset
from calibrion_datalab.findings import RepairLog, Report
from calibrion_datalab.repair.drop import Dedupe, DropFlagged

FIXES: Registry[Fix] = Registry("fix")
FIXES.add(Dedupe, DropFlagged)


def run(ds: Dataset, report: Report, fixes: list[str | Fix] | None = None,
        backend: str | None = None) -> tuple[Dataset, RepairLog]:
    """Apply fixes in order. `fixes=None` applies the conservative default set."""
    be = get_backend(backend)
    log = RepairLog(dataset=ds.name, n_before=len(ds), n_after=len(ds), backend=be.name)
    current = ds
    for fix in FIXES.resolve(fixes):
        if fix.skip_reason(current):
            continue
        current, changes = be.run(fix, current, report)
        log.changes.extend(changes)
    log.n_after = len(current)
    current.name = f"{ds.name}:repaired"
    return current, log
