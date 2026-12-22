"""Calibrion Data Lab: methods for measuring and repairing training data.

    from calibrion_datalab.agreement import row_agreement, fleiss_kappa

    row_agreement([1, 1, 2])        # how far one row's raters agree
    fleiss_kappa(rows).kappa        # the same over a dataset, corrected for chance

`Dataset` loads a file or a Hugging Face repo. Its `quality`, `repair` and `adapt`
operations are an earlier design, kept working but not being extended.
"""

from importlib.metadata import PackageNotFoundError, version

from calibrion_datalab.dataset import Dataset, Schema
from calibrion_datalab.findings import Change, Finding, RepairLog, Report, Severity

try:
    __version__ = version("calibrion-datalab")   # single source of truth: pyproject.toml
except PackageNotFoundError:             # running from a checkout without install
    __version__ = "0.0.0+unknown"
__all__ = ["Change", "Dataset", "Finding", "RepairLog", "Report", "Schema", "Severity", "load"]


def load(path_or_repo: str, **kwargs) -> Dataset:
    """Load a local file (jsonl, json, csv, parquet) or a Hugging Face repo id."""
    from pathlib import Path

    if Path(path_or_repo).exists():
        return Dataset.from_file(path_or_repo, **kwargs)
    return Dataset.from_hf(path_or_repo, **kwargs)
