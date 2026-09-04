"""Component: the shared base of Check, Fix, Selector, and Generator. Registry: how
the built-ins and third-party components are found by name."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar

if TYPE_CHECKING:
    from calibrion.dataset import Dataset


class Component(ABC):
    """Something a backend can run. Subclasses set `name` and implement `run`."""

    name: ClassVar[str]
    description: ClassVar[str] = ""
    requires: ClassVar[frozenset[str]] = frozenset()        # {"llm"}, {"embeddings"}
    applies_to: ClassVar[frozenset[str] | None] = None      # schema kinds; None = all
    default: ClassVar[bool] = True                          # part of the default set?

    def skip_reason(self, ds: Dataset) -> str | None:
        """Why this component cannot run on this dataset, or None."""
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
    def run(self, *args: Any, **kw: Any) -> Any: ...

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"


C = TypeVar("C", bound=Component)


class Registry(Generic[C]):
    """Name -> component class. Built-ins are added explicitly by each module;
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

    def defaults(self) -> list[C]:
        return [cls() for cls in self._classes.values() if cls.default]

    def resolve(self, items: list[str | C] | None) -> list[C]:
        """None -> the default set; strings -> instances; instances pass through."""
        if items is None:
            return self.defaults()
        return [self.get(i) if isinstance(i, str) else i for i in items]
