"""Fixes that remove rows. Conservative by default: only ERROR findings."""

from __future__ import annotations

from calibrion_datalab.component import Fix
from calibrion_datalab.dataset import Dataset
from calibrion_datalab.findings import Change, Report, Severity


class Dedupe(Fix):
    name = "dedupe"
    description = "Drop later copies flagged by duplicate checks, keeping the first occurrence."
    consumes = frozenset({"exact_duplicate", "near_duplicate"})

    def run(self, ds: Dataset, report: Report) -> tuple[Dataset, list[Change]]:
        present = set(ds.ids())
        changes = [
            Change(f.row_id, self.name, "drop", f.check,
                   before={"duplicate_of": f.details.get("duplicate_of")})
            for f in report.findings if f.check in self.consumes and f.row_id in present
        ]
        return ds.drop(c.row_id for c in changes), changes


class DropFlagged(Fix):
    name = "drop_flagged"
    description = "Drop rows with findings at or above a severity (default: error)."

    def __init__(self, min_severity: Severity = Severity.ERROR, checks: set[str] | None = None):
        self.min_severity = min_severity
        self.checks = checks

    def run(self, ds: Dataset, report: Report) -> tuple[Dataset, list[Change]]:
        present = set(ds.ids())
        changes = []
        for row_id, findings in report.by_row().items():
            if row_id not in present:
                continue
            hits = [f for f in findings if f.severity.rank >= self.min_severity.rank
                    and (self.checks is None or f.check in self.checks)]
            if hits:
                changes.append(Change(row_id, self.name, "drop",
                                      ", ".join(sorted({f.check for f in hits}))))
        return ds.drop(c.row_id for c in changes), changes
