"""Where components execute. `local` runs them in process and is the open-source
default. A `cloud` backend, later, implements the same one-method protocol by
sending the component name, its configuration, and the data to the Calibrion API.
Operations never know which one they are talking to."""

from __future__ import annotations

from typing import Any, Protocol

from calibrion_datalab.component import Component
from calibrion_datalab.config import load_config


class Backend(Protocol):
    name: str

    def run(self, component: Component, *args: Any, **kw: Any) -> Any: ...


class LocalBackend:
    name = "local"

    def run(self, component: Component, *args: Any, **kw: Any) -> Any:
        return component.run(*args, **kw)


BACKENDS: dict[str, type[Backend]] = {LocalBackend.name: LocalBackend}


def get_backend(name: str | None = None) -> Backend:
    name = name or load_config().backend
    if name not in BACKENDS:
        hint = "not available yet" if name == "cloud" else "unknown"
        raise ValueError(f"Backend {name!r} is {hint}. Available: {', '.join(BACKENDS)}")
    return BACKENDS[name]()
