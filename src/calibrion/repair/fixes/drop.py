"""Fixes that remove rows. Conservative by default: only ERROR findings."""

from __future__ import annotations

from calibrion.dataset import ID_FIELD, Dataset, Row
from calibrion.findings import Change, Report, Severity
from calibrion.repair.base import Fix, register


@register
class Dedupe(Fix):
    name = "dedupe"
    description = "Drop later copies flagged by duplicate checks, keeping the first occurrence."
    consumes = frozenset({"exact_duplicate", "near_duplicate"})

    def apply(self, ds: Dataset, report: Report) -> tuple[list[Row], list[Change]]:
        dup = {f.row_id: f for f in report.findings if f.check in self.consumes}
        rows, changes = [], []
        for r in ds:
            f = dup.get(r[ID_FIELD])
            if f:
                changes.append(Change(r[ID_FIELD], self.name, "drop", f.check,
                                      before={"duplicate_of": f.details.get("duplicate_of")}))
            else:
                rows.append(r)
        return rows, changes


@register
class DropFlagged(Fix):
    name = "drop_flagged"
    description = "Drop rows with findings at or above a severity (default: error)."

    def __init__(self, min_severity: Severity = Severity.ERROR, checks: set[str] | None = None):
        self.min_severity = min_severity
        self.checks = checks

    def apply(self, ds: Dataset, report: Report) -> tuple[list[Row], list[Change]]:
        by_row = report.by_row()
        rows, changes = [], []
        for r in ds:
            hits = [f for f in by_row.get(r[ID_FIELD], [])
                    if f.severity.rank >= self.min_severity.rank
                    and (self.checks is None or f.check in self.checks)]
            if hits:
                changes.append(Change(r[ID_FIELD], self.name, "drop",
                                      ", ".join(sorted({f.check for f in hits}))))
            else:
                rows.append(r)
        return rows, changes
