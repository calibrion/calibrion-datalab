"""Baseline selector: term overlap. No optional dependencies. A floor, not the goal."""

from __future__ import annotations

import math
import re
from collections import Counter

from calibrion_datalab.component import Selector
from calibrion_datalab.dataset import Dataset

_TOKEN = re.compile(r"[a-z0-9]{2,}")
_STOP = {"the", "a", "an", "and", "or", "of", "to", "in", "for", "on", "with", "is", "are",
         "be", "by", "as", "at", "from", "this", "that", "it"}


def _tokens(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class KeywordSelector(Selector):
    name = "keyword"
    description = "TF-IDF-weighted overlap between the query/examples and each row."

    def run(self, ds: Dataset) -> list[float]:
        fields = ds.schema.content_fields()
        docs = [_tokens(" ".join(ds.text(r, f) for f in fields)) for r in ds]

        df: Counter[str] = Counter()
        for d in docs:
            df.update(set(d))
        n = max(len(docs), 1)
        idf = {t: math.log((n + 1) / (c + 1)) + 1 for t, c in df.items()}

        query_text = (self.query or "") + " " + " ".join(
            " ".join(str(v) for v in ex.values() if isinstance(v, str)) for ex in self.examples)
        q = Counter(_tokens(query_text))
        if not q:
            return [0.0] * len(docs)

        scores = []
        for d in docs:
            if not d:
                scores.append(0.0)
                continue
            tf = Counter(d)
            overlap = sum(q[t] * tf[t] * idf.get(t, 1.0) for t in q if t in tf)
            scores.append(overlap / math.sqrt(len(d)))
        top = max(scores) or 1.0
        return [s / top for s in scores]
