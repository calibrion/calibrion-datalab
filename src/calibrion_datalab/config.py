"""User configuration: ~/.calibrion/config.toml and CALIBRION_* environment variables.

`api_key` is read and deliberately unused. It is the entire footprint of a future
`calibrion login`; no other module should know about authentication."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_PATH = Path(os.environ.get("CALIBRION_HOME", Path.home() / ".calibrion")) / "config.toml"


@dataclass(frozen=True)
class Config:
    backend: str = "local"        # "cloud" once it exists
    api_key: str | None = None    # reserved


def load_config() -> Config:
    data = tomllib.loads(CONFIG_PATH.read_text()) if CONFIG_PATH.exists() else {}
    return Config(
        backend=os.environ.get("CALIBRION_BACKEND", data.get("backend", "local")),
        api_key=os.environ.get("CALIBRION_API_KEY", data.get("api_key")),
    )
