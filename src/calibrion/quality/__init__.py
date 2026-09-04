"""quality: find what is wrong with a dataset before you train on it."""

from __future__ import annotations

from calibrion.backends import get_backend
from calibrion.dataset import Dataset
from calibrion.findings import Report
from calibrion.quality.base import Check, all_checks, get_check, register, resolve
from calibrion.quality.checks import jury as _jury  # noqa: F401

# Import for side effect: register built-in checks.
from calibrion.quality.checks import structure as _structure  # noqa: F401


def run(ds: Dataset, checks: list[str | Check] | None = None, backend: str | None = None) -> Report:
    """Run checks and return a Report. `checks=None` runs the default set."""
    return get_backend(backend).run_checks(ds, resolve(checks))


__all__ = ["Check", "all_checks", "get_check", "register", "run"]
