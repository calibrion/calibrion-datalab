"""LLM-backed generators. Interfaces fixed; prompting lands after the jury check."""

from __future__ import annotations

from collections.abc import Iterable

from calibrion.build.base import Generator, Source
from calibrion.dataset import Row


class LLMSFTGenerator(Generator):
    """Prompt/response pairs grounded in a source chunk, following `spec['task']`."""

    name = "llm_sft"
    requires = frozenset({"llm"})

    def run(self, source: Source, spec: dict, n: int) -> Iterable[Row]:
        raise NotImplementedError("llm_sft lands after the jury check; see DESIGN.md section 6.4")


class LLMPreferenceGenerator(Generator):
    """Chosen/rejected pairs with the ordering verified by the jury."""

    name = "llm_preference"
    requires = frozenset({"llm"})

    def run(self, source: Source, spec: dict, n: int) -> Iterable[Row]:
        raise NotImplementedError("llm_preference lands after the jury check")
