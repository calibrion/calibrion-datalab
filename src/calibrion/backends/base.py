"""The Backend protocol is the open/paid seam.

A backend runs one component and returns its result. Operations never know
whether that happened in process or on Calibrion's servers. A cloud backend
implements the same method by sending the component name, its configuration,
and the data over HTTP.
"""

from __future__ import annotations

from typing import Any, Protocol

from calibrion.component import Component


class Backend(Protocol):
    name: str

    def run(self, component: Component, *args: Any, **kw: Any) -> Any: ...
