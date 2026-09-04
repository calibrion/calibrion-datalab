"""build: turn raw material into training rows that arrive with a quality report.

This module is a composition of the other three: generate, then quality, then
repair, and return only what passes. Generators are stubs until the LLM client
is exercised by the jury check.
"""

from __future__ import annotations

from calibrion.backends import get_backend
from calibrion.build.base import (
    Generator,
    JsonlSource,
    Source,
    TextFilesSource,
    get_generator,
    register,
)
from calibrion.build.generators import llm as _llm  # noqa: F401
from calibrion.dataset import Dataset


def generate(source: Source, spec: dict, n: int = 100, generator: str | Generator = "llm_sft",
             gate: bool = True, backend: str | None = None) -> Dataset:
    """Generate `n` rows from `source` according to `spec`; quality-gate them if `gate`."""
    if isinstance(generator, str):
        generator = get_generator(generator)
    ds = get_backend(backend).run_generator(source, generator, spec, n)
    if not gate:
        return ds
    report = ds.quality(backend=backend)
    fixed, _log = ds.repair(report, backend=backend)
    fixed.name = spec.get("name", ds.name)
    return fixed


__all__ = ["Generator", "JsonlSource", "Source", "TextFilesSource", "generate", "register"]
