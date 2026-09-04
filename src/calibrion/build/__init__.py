"""build: turn raw material into training rows that arrive with a quality report.

A composition of the other three modules: generate, then quality, then repair,
and return only what passes. Generators are stubs until the LLM client is
exercised by the jury check.
"""

from __future__ import annotations

from calibrion.backends import get_backend
from calibrion.build.base import Generator, JsonlSource, Source, TextFilesSource
from calibrion.build.generators.llm import LLMPreferenceGenerator, LLMSFTGenerator
from calibrion.component import Registry
from calibrion.dataset import Dataset

GENERATORS: Registry[Generator] = Registry("generator")
GENERATORS.add(LLMSFTGenerator, LLMPreferenceGenerator)


def generate(source: Source, spec: dict, n: int = 100, generator: str | Generator = "llm_sft",
             gate: bool = True, backend: str | None = None) -> Dataset:
    """Generate `n` rows from `source` according to `spec`; quality-gate them if `gate`."""
    if isinstance(generator, str):
        generator = GENERATORS.get(generator)
    rows = get_backend(backend).run(generator, source, spec, n)
    ds = Dataset(rows, name=spec.get("name", f"generated:{generator.name}"))
    if not gate:
        return ds
    report = ds.quality(backend=backend)
    fixed, _log = ds.repair(report, backend=backend)
    fixed.name = ds.name
    return fixed


__all__ = ["GENERATORS", "Generator", "JsonlSource", "Source", "TextFilesSource", "generate"]
