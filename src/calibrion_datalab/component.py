"""The abstractions: Component and its three kinds (Check, Fix, Selector), plus the
Registry that finds them by name. Everything pluggable in calibrion_datalab subclasses one
of these."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

if TYPE_CHECKING:
    from calibrion_datalab.dataset import Dataset, Row
    from calibrion_datalab.findings import Change, Finding, Report


class Component(ABC):
    """Something a backend can run. Subclasses set `name` and implement `run`."""

    name: ClassVar[str]
    description: ClassVar[str] = ""
    applies_to: ClassVar[frozenset[str] | None] = None   # schema kinds; None = all
    default: ClassVar[bool] = True                       # in the set that runs by default

    def skip_reason(self, ds: Dataset) -> str | None:
        """Why this component cannot run on this dataset, or None."""
        if self.applies_to is not None and ds.schema.kind not in self.applies_to:
            return f"not applicable to {ds.schema.kind!r} datasets"
        return None

    @abstractmethod
    def run(self, *args: Any, **kw: Any) -> Any: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


class Check(Component):
    """quality: sees the whole dataset, yields a Finding per (row, defect)."""

    @abstractmethod
    def run(self, ds: Dataset) -> Iterable[Finding]: ...


class Fix(Component):
    """repair: acts on findings, never on raw data. Returns the new Dataset and
    a Change per row touched. `consumes` names the checks it responds to."""

    consumes: ClassVar[frozenset[str] | None] = None

    @abstractmethod
    def run(self, ds: Dataset, report: Report) -> tuple[Dataset, list[Change]]: ...


class Selector(Component):
    """adapt: one relevance score per row, higher = more in-domain. Thresholding
    and top-k happen in `adapt.run`, so every selector gets both."""

    def __init__(self, query: str | None = None, examples: list[Row] | None = None):
        if not query and not examples:
            raise ValueError("A selector needs a query, examples, or both")
        self.query = query
        self.examples = examples or []

    @abstractmethod
    def run(self, ds: Dataset) -> list[float]: ...


C = TypeVar("C", bound=Component)


class Registry(Generic[C]):
    """Name -> component class. Each module adds its built-ins explicitly;
    third parties call `add` themselves."""

    def __init__(self, kind: str):
        self.kind = kind
        self._classes: dict[str, type[C]] = {}

    def add(self, *classes: type[C]) -> None:
        for cls in classes:
            self._classes[cls.name] = cls

    def get(self, name: str, **kw: Any) -> C:
        if name not in self._classes:
            raise KeyError(f"Unknown {self.kind} {name!r}. Available: {', '.join(self.names())}")
        return self._classes[name](**kw)

    def names(self) -> list[str]:
        return sorted(self._classes)

    def resolve(self, items: list[str | C] | None) -> list[C]:
        """None -> the default set; strings -> instances; instances pass through."""
        if items is None:
            return [cls() for cls in self._classes.values() if cls.default]
        return [self.get(i) if isinstance(i, str) else i for i in items]
