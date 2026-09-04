"""Runs components in process. Everything here is open source."""

from __future__ import annotations

from typing import Any

from calibrion.component import Component


class LocalBackend:
    name = "local"

    def run(self, component: Component, *args: Any, **kw: Any) -> Any:
        return component.run(*args, **kw)
