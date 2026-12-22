"""quality: find what is wrong with a dataset before you train on it."""

from __future__ import annotations

from calibrion_datalab.backend import get_backend
from calibrion_datalab.component import Check, Registry
from calibrion_datalab.dataset import Dataset
from calibrion_datalab.findings import CheckSummary, Report
from calibrion_datalab.quality.structure import (
    EmptyField,
    ExactDuplicate,
    LengthOutlier,
    PromptEqualsResponse,
    TruncatedResponse,
)

CHECKS: Registry[Check] = Registry("check")
CHECKS.add(EmptyField, ExactDuplicate, PromptEqualsResponse, LengthOutlier, TruncatedResponse)


def run(ds: Dataset, checks: list[str | Check] | None = None, backend: str | None = None) -> Report:
    """Run checks and return a Report. `checks=None` runs the default set."""
    be = get_backend(backend)
    report = Report(dataset=ds.name, n_rows=len(ds), schema=vars(ds.schema), backend=be.name)
    for check in CHECKS.resolve(checks):
        if reason := check.skip_reason(ds):
            report.summaries.append(CheckSummary(check.name, len(ds), 0, skipped=reason))
            continue
        findings = list(be.run(check, ds))
        report.findings.extend(findings)
        report.summaries.append(CheckSummary(check.name, len(ds), len({f.row_id for f in findings})))
    return report
