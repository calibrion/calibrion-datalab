"""Backends: where operations execute. `local` is open and default; `cloud` comes later."""

from __future__ import annotations

from calibrion.backends.base import Backend
from calibrion.config import load_config

_BACKENDS: dict[str, type[Backend]] = {}


def register_backend(cls: type[Backend]) -> type[Backend]:
    _BACKENDS[cls.name] = cls
    return cls


def get_backend(name: str | None = None) -> Backend:
    name = name or load_config().backend
    if name not in _BACKENDS:
        available = ", ".join(sorted(_BACKENDS))
        if name == "cloud":
            raise ValueError("The cloud backend is not available yet. Use backend='local'.")
        raise ValueError(f"Unknown backend {name!r}. Available: {available}")
    return _BACKENDS[name]()


# Import for side effect: registers LocalBackend.
from calibrion.backends import local as _local  # noqa: F401

__all__ = ["Backend", "get_backend", "register_backend"]
