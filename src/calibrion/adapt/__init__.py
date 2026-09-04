"""adapt: keep the part of a large dataset that matches the domain you describe."""

from __future__ import annotations

from calibrion.adapt.base import Selector, all_selectors, get_selector, register
from calibrion.adapt.selectors import keyword as _keyword  # noqa: F401
from calibrion.backends import get_backend
from calibrion.dataset import Dataset, Row

DEFAULT_SELECTOR = "keyword"  # becomes "embedding" once that lands
SCORE_FIELD = "_adapt_score"


def run(ds: Dataset, query: str | None = None, examples: list[Row] | None = None,
        selector: str | Selector | None = None, k: int | None = None,
        threshold: float | None = None, backend: str | None = None,
        keep_scores: bool = False) -> Dataset:
    """Select rows by relevance. Give `k` (top-k) or `threshold` (min score), not both."""
    if k is not None and threshold is not None:
        raise ValueError("Give k or threshold, not both")
    if selector is None or isinstance(selector, str):
        selector = get_selector(selector or DEFAULT_SELECTOR, query=query, examples=examples)
    scores = get_backend(backend).run_selector(ds, selector)

    ranked = sorted(zip(scores, ds.rows), key=lambda t: t[0], reverse=True)
    if k is not None:
        ranked = ranked[:k]
    elif threshold is not None:
        ranked = [(s, r) for s, r in ranked if s >= threshold]

    rows = [({**r, SCORE_FIELD: s} if keep_scores else r) for s, r in ranked]
    return Dataset(rows, schema=ds.schema, name=f"{ds.name}:adapt")


__all__ = ["Selector", "all_selectors", "get_selector", "register", "run"]
