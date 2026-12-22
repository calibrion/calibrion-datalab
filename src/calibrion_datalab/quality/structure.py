"""Tier 1 checks: deterministic, no optional dependencies."""

from __future__ import annotations

import hashlib
import re
import statistics
from collections.abc import Iterable

from calibrion_datalab.component import Check
from calibrion_datalab.dataset import ID_FIELD, Dataset, flatten
from calibrion_datalab.findings import Finding, Severity


class EmptyField(Check):
    name = "empty_field"
    description = "A content field is missing, empty, or whitespace."

    def run(self, ds: Dataset) -> Iterable[Finding]:
        fields = ds.schema.content_fields()
        for row in ds:
            for f in fields:
                if not ds.text(row, f).strip():
                    yield Finding(self.name, row[ID_FIELD], Severity.ERROR,
                                  f"field {f!r} is empty", field=f)


class ExactDuplicate(Check):
    name = "exact_duplicate"
    description = "Row content is identical to an earlier row (after whitespace normalisation)."

    @staticmethod
    def _key(ds: Dataset, row: dict) -> str:
        parts = [" ".join(ds.text(row, f).split()) for f in ds.schema.content_fields()]
        return hashlib.sha1("\x1f".join(parts).encode()).hexdigest()

    def run(self, ds: Dataset) -> Iterable[Finding]:
        seen: dict[str, str] = {}
        for row in ds:
            k = self._key(ds, row)
            if k in seen:
                yield Finding(self.name, row[ID_FIELD], Severity.ERROR,
                              f"duplicate of {seen[k]}", details={"duplicate_of": seen[k]})
            else:
                seen[k] = row[ID_FIELD]


class PromptEqualsResponse(Check):
    name = "prompt_equals_response"
    description = "The response is a copy of the prompt."
    applies_to = frozenset({"sft"})

    def run(self, ds: Dataset) -> Iterable[Finding]:
        p, r = ds.schema.prompt, ds.schema.response
        for row in ds:
            if ds.text(row, p).strip() and ds.text(row, p).strip() == ds.text(row, r).strip():
                yield Finding(self.name, row[ID_FIELD], Severity.ERROR, "response equals prompt")


class LengthOutlier(Check):
    name = "length_outlier"
    description = "Content length is far from the dataset's typical length (robust z-score)."
    z_threshold = 4.0
    min_ratio = 3.0      # also require length to be 3x above or below the median
    min_rows = 20

    def run(self, ds: Dataset) -> Iterable[Finding]:
        if len(ds) < self.min_rows:
            return
        ids = ds.ids()
        for f in ds.schema.content_fields():
            lengths = [len(flatten(v)) for v in ds.column(f)]
            med = statistics.median(lengths)
            mad = statistics.median(abs(x - med) for x in lengths) or 1.0
            for row_id, n in zip(ids, lengths):
                z = 0.6745 * (n - med) / mad
                extreme = n > med * self.min_ratio or n < med / self.min_ratio
                if abs(z) > self.z_threshold and extreme:
                    yield Finding(self.name, row_id, Severity.WARNING,
                                  f"{f!r} length {n} chars, robust z={z:.1f} (median {med:.0f})",
                                  score=abs(z), field=f, details={"length": n, "median": med})


_TERMINAL = re.compile(r"[.!?…)\]}\"'`*_]\s*$|```\s*$|\n\s*$")


class TruncatedResponse(Check):
    name = "truncated_response"
    description = "Response ends mid-sentence or inside an unclosed code fence."
    min_len = 80

    def run(self, ds: Dataset) -> Iterable[Finding]:
        for f in ds.schema.response_fields():
            for row in ds:
                t = ds.text(row, f).rstrip()
                if len(t) < self.min_len:
                    continue
                if t.count("```") % 2 == 1:
                    yield Finding(self.name, row[ID_FIELD], Severity.WARNING,
                                  f"{f!r} has an unclosed code fence", field=f)
                elif not _TERMINAL.search(t):
                    yield Finding(self.name, row[ID_FIELD], Severity.WARNING,
                                  f"{f!r} ends without terminal punctuation: ...{t[-40:]!r}",
                                  field=f)
