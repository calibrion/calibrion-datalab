"""Runs components in process. Everything here is open source."""

from __future__ import annotations

from typing import TYPE_CHECKING

from calibrion.backends import register_backend
from calibrion.dataset import ID_FIELD, Dataset
from calibrion.findings import CheckSummary, RepairLog, Report

if TYPE_CHECKING:
    from calibrion.adapt.base import Selector
    from calibrion.build.base import Generator, Source
    from calibrion.quality.base import Check
    from calibrion.repair.base import Fix


@register_backend
class LocalBackend:
    name = "local"

    def run_checks(self, ds: Dataset, checks: list[Check]) -> Report:
        report = Report(dataset=ds.name, n_rows=len(ds), schema=vars(ds.schema), backend=self.name)
        for check in checks:
            skip = check.skip_reason(ds)
            if skip:
                report.summaries.append(CheckSummary(check.name, len(ds), 0, skipped=skip))
                continue
            findings = list(check.run(ds))
            report.findings.extend(findings)
            report.summaries.append(CheckSummary(
                check.name, len(ds), len({f.row_id for f in findings}), notes=check.notes(ds, findings),
            ))
        return report

    def run_fixes(self, ds: Dataset, report: Report, fixes: list[Fix]) -> tuple[Dataset, RepairLog]:
        log = RepairLog(dataset=ds.name, n_before=len(ds), n_after=len(ds), backend=self.name)
        current = ds
        for fix in fixes:
            rows, changes = fix.apply(current, report)
            log.changes.extend(changes)
            current = Dataset(rows, schema=ds.schema, name=ds.name)
        log.n_after = len(current)
        current.name = f"{ds.name}:repaired"
        return current, log

    def run_selector(self, ds: Dataset, selector: Selector) -> list[float]:
        scores = selector.score(ds)
        if len(scores) != len(ds):
            raise RuntimeError(f"{selector.name} returned {len(scores)} scores for {len(ds)} rows")
        return scores

    def run_generator(self, source: Source, generator: Generator, spec: dict, n: int) -> Dataset:
        rows = [{k: v for k, v in r.items() if k != ID_FIELD} for r in generator.generate(source, spec, n)]
        return Dataset(rows, name=spec.get("name", f"generated:{generator.name}"))
