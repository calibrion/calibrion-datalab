"""Calibrion Data Lab: assess, repair, adapt, and build training datasets.

    from calibrion import Dataset

    ds = Dataset.from_file("train.jsonl")
    report = ds.quality()
    fixed, log = ds.repair(report)
    subset = ds.adapt(query="customer support for a bank")
"""

from calibrion.dataset import Dataset, Schema
from calibrion.findings import Change, Finding, RepairLog, Report, Severity

__version__ = "0.2.0.dev0"
__all__ = ["Change", "Dataset", "Finding", "RepairLog", "Report", "Schema", "Severity", "load"]


def load(path_or_repo: str, **kwargs) -> Dataset:
    """Load a local file (jsonl, json, csv, parquet) or a Hugging Face repo id."""
    from pathlib import Path

    if Path(path_or_repo).exists():
        return Dataset.from_file(path_or_repo, **kwargs)
    return Dataset.from_hf(path_or_repo, **kwargs)
