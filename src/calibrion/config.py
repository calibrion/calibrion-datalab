"""User configuration: ~/.calibrion/config.toml and CALIBRION_* env vars.

This module deliberately reserves `api_key` and `backend` and does nothing with them.
That is the whole footprint of a future `calibrion login`; no other module should
know about authentication.
"""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

CONFIG_DIR = Path(os.environ.get("CALIBRION_HOME", Path.home() / ".calibrion"))
CONFIG_PATH = CONFIG_DIR / "config.toml"


@dataclass(frozen=True)
class Config:
    backend: str = "local"            # reserved: "cloud" once it exists
    api_key: str | None = None        # reserved
    llm_model: str | None = None      # litellm model string, e.g. "openai/gpt-4o-mini"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    telemetry: bool = False           # opt-in anonymous findings stats (not implemented)


def load_config() -> Config:
    data: dict = {}
    if CONFIG_PATH.exists():
        data = tomllib.loads(CONFIG_PATH.read_text())
    env = os.environ
    return Config(
        backend=env.get("CALIBRION_BACKEND", data.get("backend", "local")),
        api_key=env.get("CALIBRION_API_KEY", data.get("api_key")),
        llm_model=env.get("CALIBRION_LLM_MODEL", data.get("llm_model")),
        embedding_model=env.get("CALIBRION_EMBEDDING_MODEL",
                                data.get("embedding_model", Config.embedding_model)),
        telemetry=bool(data.get("telemetry", False)),
    )
