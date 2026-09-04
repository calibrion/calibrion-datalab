"""Check: the component type of the quality module."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, ClassVar

from calibrion.dataset import Dataset
from calibrion.findings import Finding

_REGISTRY: dict[str, type[Check]] = {}


class Check(ABC):
    """A dataset-level quality check.

    Subclass, set `name`, implement `run`. Checks see the whole dataset so that
    duplicates, outliers, and calibration can be computed in one pass.
    """

    name: ClassVar[str]
    description: ClassVar[str] = ""
    requires: ClassVar[frozenset[str]] = frozenset()        # {"llm"}, {"embeddings"}
    applies_to: ClassVar[frozenset[str] | None] = None      # schema kinds, None = all
    default: ClassVar[bool] = True                          # part of the default set?

    def skip_reason(self, ds: Dataset) -> str | None:
        """Why this check cannot run on this dataset, or None."""
        if self.applies_to is not None and ds.schema.kind not in self.applies_to:
            return f"not applicable to {ds.schema.kind!r} datasets"
        if "llm" in self.requires:
            from calibrion.llm import get_llm

            if get_llm() is None:
                return "no LLM configured (set CALIBRION_LLM_MODEL or llm_model in config)"
        if "embeddings" in self.requires:
            try:
                import sentence_transformers  # noqa: F401
            except ImportError:
                return "pip install 'calibrion[embeddings]'"
        return None

    @abstractmethod
    def run(self, ds: Dataset) -> Iterable[Finding]: ...

    def notes(self, ds: Dataset, findings: list[Finding]) -> dict[str, Any]:
        """Optional extra numbers for the report summary row."""
        return {}


def register(cls: type[Check]) -> type[Check]:
    _REGISTRY[cls.name] = cls
    return cls


def get_check(name: str) -> Check:
    if name not in _REGISTRY:
        raise KeyError(f"Unknown check {name!r}. Available: {', '.join(sorted(_REGISTRY))}")
    return _REGISTRY[name]()


def all_checks() -> list[str]:
    return sorted(_REGISTRY)


def default_checks() -> list[Check]:
    return [cls() for cls in _REGISTRY.values() if cls.default]


def resolve(checks: list[str | Check] | None) -> list[Check]:
    if checks is None:
        return default_checks()
    return [get_check(c) if isinstance(c, str) else c for c in checks]
