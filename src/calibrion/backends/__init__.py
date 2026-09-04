"""Backends: where components execute. `local` is open and default; `cloud` comes later."""

from __future__ import annotations

from calibrion.backends.base import Backend
from calibrion.backends.local import LocalBackend
from calibrion.config import load_config

BACKENDS: dict[str, type[Backend]] = {LocalBackend.name: LocalBackend}


def get_backend(name: str | None = None) -> Backend:
    name = name or load_config().backend
    if name == "cloud" and name not in BACKENDS:
        raise ValueError("The cloud backend is not available yet. Use backend='local'.")
    if name not in BACKENDS:
        raise ValueError(f"Unknown backend {name!r}. Available: {', '.join(sorted(BACKENDS))}")
    return BACKENDS[name]()


__all__ = ["BACKENDS", "Backend", "get_backend"]
