"""adapt: keep the part of a large dataset that matches the domain you describe."""

from __future__ import annotations

from calibrion_datalab.adapt.keyword import KeywordSelector
from calibrion_datalab.backend import get_backend
from calibrion_datalab.component import Registry, Selector
from calibrion_datalab.dataset import Dataset, Row

SELECTORS: Registry[Selector] = Registry("selector")
SELECTORS.add(KeywordSelector)

DEFAULT_SELECTOR = "keyword"  # becomes "embedding" once that lands


def run(ds: Dataset, query: str | None = None, examples: list[Row] | None = None,
        selector: str | Selector | None = None, k: int | None = None,
        threshold: float | None = None, backend: str | None = None) -> Dataset:
    """Select rows by relevance. Give `k` (top-k) or `threshold` (min score), not both."""
    if k is not None and threshold is not None:
        raise ValueError("Give k or threshold, not both")
    if selector is None or isinstance(selector, str):
        selector = SELECTORS.get(selector or DEFAULT_SELECTOR, query=query, examples=examples)

    scores = get_backend(backend).run(selector, ds)
    if len(scores) != len(ds):
        raise RuntimeError(f"{selector.name} returned {len(scores)} scores for {len(ds)} rows")

    order = sorted(range(len(ds)), key=lambda i: scores[i], reverse=True)
    if k is not None:
        order = order[:k]
    elif threshold is not None:
        order = [i for i in order if scores[i] >= threshold]
    return ds.take(order, suffix="adapt")
