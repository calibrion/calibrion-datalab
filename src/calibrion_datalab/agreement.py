"""Agreement between raters who gave categorical labels.

The labels can be anything hashable: strings, or the points of a rating scale treated as
categories. A row is the labels its raters gave, in any order:

    row_agreement([2, 2, 2])   # 1.0   all three agree
    row_agreement([1, 1, 2])   # 0.33  one pair of three agrees
    row_agreement([1, 2, 3])   # 0.0   no pair agrees

`row_agreement` is P_i from Fleiss' kappa. `fleiss_kappa` is the dataset-level figure,
corrected for the agreement chance alone would give. Plain Python, no dependencies.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from typing import NamedTuple


def row_agreement(labels: Sequence[Hashable]) -> float:
    """The share of rater pairs on one row that gave the same label (Fleiss' P_i).

    A row with a single rater has no pairs, so it scores 0.
    """
    n = len(labels)
    if n <= 1:
        return 0.0
    same = sum(count * count for count in Counter(labels).values()) - n
    return same / (n * (n - 1))


class Kappa(NamedTuple):
    kappa: float
    observed: float   # P_bar: the mean row agreement
    expected: float   # P_e: the agreement chance alone would give
    rows: int         # rows used
    raters: int       # raters per row on those rows


def fleiss_kappa(rows: Iterable[Sequence[Hashable]], raters: int | None = None) -> Kappa:
    """Fleiss' kappa over rows that all have the same number of raters.

    Fleiss' kappa needs a fixed number of raters per row. Rows with another count are left
    out: by default the most common count is kept, or pass `raters` to choose. The result
    says how many rows were used.
    """
    rows = [list(row) for row in rows]
    if not rows:
        raise ValueError("fleiss_kappa needs at least one row")
    if raters is None:
        raters = Counter(len(row) for row in rows).most_common(1)[0][0]
    if raters < 2:
        raise ValueError("fleiss_kappa needs rows with at least two raters")
    used = [row for row in rows if len(row) == raters]
    if not used:
        raise ValueError(f"no row has {raters} raters")

    observed = sum(row_agreement(row) for row in used) / len(used)
    totals = Counter(label for row in used for label in row)
    votes = sum(totals.values())
    expected = sum((count / votes) ** 2 for count in totals.values())
    # Everyone gave one and the same label throughout: agreement is complete, by definition 1.
    kappa = 1.0 if expected == 1 else (observed - expected) / (1 - expected)
    return Kappa(kappa, observed, expected, len(used), raters)
