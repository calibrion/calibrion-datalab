"""calibrion-datalab CLI: thin wrappers over the operations so the one-command demo works."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from calibrion_datalab import __version__, load
from calibrion_datalab.findings import Report


def _quality(a: argparse.Namespace) -> int:
    ds = load(a.path, limit=a.limit)
    report = ds.quality(checks=a.checks)
    out = Path(a.out) if a.out else Path(f"{Path(a.path).stem}.report.json")
    report.save(out)
    print(report.to_markdown())
    print(f"saved {out}", file=sys.stderr)
    return 0


def _repair(a: argparse.Namespace) -> int:
    ds = load(a.path, limit=a.limit)
    report = Report.load(a.report) if a.report else ds.quality()
    fixed, log = ds.repair(report, fixes=a.fixes)
    out = Path(a.out) if a.out else Path(f"{Path(a.path).stem}.repaired.jsonl")
    fixed.to_jsonl(out)
    log.save(out.with_suffix(".log.json"))
    print(log, file=sys.stderr)
    print(f"saved {out}", file=sys.stderr)
    return 0


def _adapt(a: argparse.Namespace) -> int:
    ds = load(a.path, limit=a.limit)
    subset = ds.adapt(query=a.query, k=a.k, threshold=a.threshold, selector=a.selector)
    out = Path(a.out) if a.out else Path(f"{Path(a.path).stem}.adapted.jsonl")
    subset.to_jsonl(out)
    print(f"{len(subset)}/{len(ds)} rows kept, saved {out}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="calibrion-datalab", description="Calibrion Data Lab")
    p.add_argument("--version", action="version", version=f"calibrion-datalab {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("path", help="local .jsonl/.json file or Hugging Face repo id")
        sp.add_argument("--limit", type=int, default=None)
        sp.add_argument("--out", default=None)

    q = sub.add_parser("quality", help="run checks and write a report")
    common(q)
    q.add_argument("--checks", nargs="*", default=None)
    q.set_defaults(fn=_quality)

    r = sub.add_parser("repair", help="apply fixes from a report")
    common(r)
    r.add_argument("--report", default=None, help="report.json; runs quality first if omitted")
    r.add_argument("--fixes", nargs="*", default=None)
    r.set_defaults(fn=_repair)

    ad = sub.add_parser("adapt", help="select rows matching a domain")
    common(ad)
    ad.add_argument("--query", required=True)
    ad.add_argument("--selector", default=None)
    ad.add_argument("-k", type=int, default=None)
    ad.add_argument("--threshold", type=float, default=None)
    ad.set_defaults(fn=_adapt)

    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
