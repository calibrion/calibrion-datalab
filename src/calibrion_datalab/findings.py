"""Report, Finding, RepairLog: the plain-JSON outputs of quality and repair."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from dataclasses import field as dc_field
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import Any


class Severity(str, Enum):
    INFO = "info"        # worth knowing, never acted on automatically
    WARNING = "warning"  # probably a defect; repair may act with confirmation
    ERROR = "error"      # a defect; default repair drops or fixes it

    @property
    def rank(self) -> int:
        return {"info": 0, "warning": 1, "error": 2}[self.value]


@dataclass
class Finding:
    check: str
    row_id: str
    severity: Severity
    message: str
    score: float | None = None        # check-specific, higher = more confident
    field: str | None = None          # which column, when it matters
    details: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d

    @classmethod
    def from_dict(cls, d: dict) -> Finding:
        d = dict(d)
        d["severity"] = Severity(d["severity"])
        return cls(**d)


@dataclass
class CheckSummary:
    check: str
    n_rows: int
    n_flagged: int
    skipped: str | None = None        # reason, if the check did not run
    notes: dict[str, Any] = dc_field(default_factory=dict)

    @property
    def rate(self) -> float:
        return self.n_flagged / self.n_rows if self.n_rows else 0.0


@dataclass
class Report:
    dataset: str
    n_rows: int
    schema: dict[str, Any]
    findings: list[Finding] = dc_field(default_factory=list)
    summaries: list[CheckSummary] = dc_field(default_factory=list)
    backend: str = "local"
    created_at: str = dc_field(default_factory=lambda: datetime.now(UTC).isoformat())
    meta: dict[str, Any] = dc_field(default_factory=dict)

    # ---- queries --------------------------------------------------------

    def flagged_ids(self, min_severity: Severity = Severity.WARNING,
                    checks: set[str] | None = None) -> set[str]:
        return {
            f.row_id for f in self.findings
            if f.severity.rank >= min_severity.rank and (checks is None or f.check in checks)
        }

    def by_check(self) -> dict[str, list[Finding]]:
        out: dict[str, list[Finding]] = defaultdict(list)
        for f in self.findings:
            out[f.check].append(f)
        return dict(out)

    def by_row(self) -> dict[str, list[Finding]]:
        out: dict[str, list[Finding]] = defaultdict(list)
        for f in self.findings:
            out[f.row_id].append(f)
        return dict(out)

    @property
    def n_flagged_rows(self) -> int:
        return len({f.row_id for f in self.findings})

    # ---- serialisation --------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "n_rows": self.n_rows,
            "schema": self.schema,
            "backend": self.backend,
            "created_at": self.created_at,
            "meta": self.meta,
            "summaries": [asdict(s) for s in self.summaries],
            "findings": [f.to_dict() for f in self.findings],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_json())
        return path

    @classmethod
    def load(cls, path: str | Path) -> Report:
        d = json.loads(Path(path).read_text())
        return cls(
            dataset=d["dataset"], n_rows=d["n_rows"], schema=d["schema"],
            backend=d.get("backend", "local"), created_at=d.get("created_at", ""),
            meta=d.get("meta", {}),
            summaries=[CheckSummary(**s) for s in d.get("summaries", [])],
            findings=[Finding.from_dict(f) for f in d.get("findings", [])],
        )

    def to_markdown(self, max_examples: int = 3) -> str:
        lines = [
            f"# Quality report: {self.dataset}",
            "",
            f"- rows: {self.n_rows}",
            f"- rows with at least one finding: {self.n_flagged_rows}"
            f" ({self.n_flagged_rows / self.n_rows:.1%})" if self.n_rows else "- rows: 0",
            f"- schema: {self.schema.get('kind')}",
            f"- backend: {self.backend}",
            "",
            "| check | flagged | rate | note |",
            "|---|---:|---:|---|",
        ]
        for s in self.summaries:
            note = s.skipped or ", ".join(f"{k}={v}" for k, v in s.notes.items())
            lines.append(f"| {s.check} | {s.n_flagged} | {s.rate:.1%} | {note} |")
        by_check = self.by_check()
        for check, fs in by_check.items():
            lines += ["", f"## {check}", ""]
            for f in fs[:max_examples]:
                lines.append(f"- `{f.row_id}` [{f.severity.value}] {f.message}")
            if len(fs) > max_examples:
                lines.append(f"- ... and {len(fs) - max_examples} more")
        return "\n".join(lines) + "\n"

    def __repr__(self) -> str:
        return (f"Report(dataset={self.dataset!r}, rows={self.n_rows}, "
                f"findings={len(self.findings)}, flagged_rows={self.n_flagged_rows})")


@dataclass
class Change:
    row_id: str
    fix: str
    action: str                       # "drop" | "update"
    reason: str                       # usually the check that justified it
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


@dataclass
class RepairLog:
    dataset: str
    n_before: int
    n_after: int
    changes: list[Change] = dc_field(default_factory=list)
    backend: str = "local"
    created_at: str = dc_field(default_factory=lambda: datetime.now(UTC).isoformat())

    @property
    def n_dropped(self) -> int:
        return sum(1 for c in self.changes if c.action == "drop")

    @property
    def n_updated(self) -> int:
        return sum(1 for c in self.changes if c.action == "update")

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset, "n_before": self.n_before, "n_after": self.n_after,
            "backend": self.backend, "created_at": self.created_at,
            "changes": [asdict(c) for c in self.changes],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.write_text(self.to_json())
        return path

    def __repr__(self) -> str:
        return (f"RepairLog({self.n_before} -> {self.n_after} rows, "
                f"dropped={self.n_dropped}, updated={self.n_updated})")
