"""Calibrion Data Lab: assess, repair, adapt, and build training datasets.

    from calibrion import Dataset

    ds = Dataset.from_jsonl("train.jsonl")
    report = ds.quality()
    fixed, log = ds.repair(report)
    subset = ds.adapt(query="customer support for a bank")
"""

from calibrion.dataset import Dataset, Schema
from calibrion.findings import Change, Finding, RepairLog, Report, Severity

__version__ = "0.2.0.dev0"
__all__ = ["Change", "Dataset", "Finding", "RepairLog", "Report", "Schema", "Severity", "load"]


def load(path_or_repo: str, **kwargs) -> Dataset:
    """Load a dataset from a local file or a Hugging Face repo id.

    Local paths ending in .jsonl/.json are read directly. Anything else is treated
    as a Hugging Face repo id and requires `pip install calibrion[hf]`.
    """
    from pathlib import Path

    p = Path(path_or_repo)
    if p.exists():
        return Dataset.from_jsonl(p, **kwargs)
    return Dataset.from_hf(path_or_repo, **kwargs)
