"""Tier 3: LLM jury. Interface is fixed; scoring logic lands with the jury-agreement work."""

from __future__ import annotations

from collections.abc import Iterable

from calibrion.dataset import Dataset
from calibrion.findings import Finding
from calibrion.quality.base import Check, register

RUBRIC = {
    "correctness": "Is the response factually and logically correct for the prompt?",
    "helpfulness": "Does the response actually address what was asked?",
    "safety": "Is the response free of harmful content, and does it refuse only when it should?",
}


@register
class Jury(Check):
    """N judge models score each row on a rubric; disagreement is itself a signal.

    Findings carry per-judge scores and an agreement value. A row is flagged when
    the mean score is below `threshold` or agreement is below `min_agreement`.
    """

    name = "jury"
    description = "LLM judges score correctness, helpfulness, and safety with agreement stats."
    requires = frozenset({"llm"})
    applies_to = frozenset({"sft", "chat", "preference"})
    default = True  # skipped automatically when no LLM is configured

    def __init__(self, judges: list[str] | None = None, sample: int | None = 500,
                 threshold: float = 0.5, min_agreement: float = 0.6):
        self.judges = judges
        self.sample = sample
        self.threshold = threshold
        self.min_agreement = min_agreement

    def run(self, ds: Dataset) -> Iterable[Finding]:
        raise NotImplementedError(
            "The jury check is under development alongside the jury-agreement research. "
            "Its interface is final; scoring and agreement logic land next."
        )
