"""Agreement on categorical labels: worked examples that can be checked by hand."""

import pytest

from calibrion_datalab.agreement import fleiss_kappa, row_agreement


def test_row_agreement_for_three_raters():
    assert row_agreement([2, 2, 2]) == 1
    assert row_agreement([1, 1, 2]) == pytest.approx(1 / 3)
    assert row_agreement([1, 2, 3]) == 0


def test_row_agreement_needs_a_pair():
    assert row_agreement([3]) == 0
    assert row_agreement([]) == 0


def test_labels_can_be_anything_hashable():
    assert row_agreement(["yes", "yes", "no", "no"]) == pytest.approx(1 / 3)


def test_fleiss_kappa_by_hand():
    # Two rows in full agreement, one with two of three agreeing.
    # observed = (1 + 1 + 1/3) / 3 = 7/9; votes: a 5, b 4; expected = (5/9)^2 + (4/9)^2 = 41/81
    result = fleiss_kappa([["a", "a", "a"], ["b", "b", "b"], ["a", "a", "b"]])
    assert result.observed == pytest.approx(7 / 9)
    assert result.expected == pytest.approx(41 / 81)
    assert result.kappa == pytest.approx((7 / 9 - 41 / 81) / (1 - 41 / 81))
    assert (result.rows, result.raters) == (3, 3)


def test_fleiss_kappa_keeps_the_most_common_rater_count():
    rows = [[1, 1, 1], [1, 2, 2], [2, 2, 2], [1, 2]]
    assert fleiss_kappa(rows).rows == 3
    assert fleiss_kappa(rows, raters=2).rows == 1


def test_fleiss_kappa_when_everyone_gives_one_label():
    assert fleiss_kappa([[1, 1, 1], [1, 1, 1]]).kappa == 1


def test_fleiss_kappa_refuses_what_it_cannot_measure():
    with pytest.raises(ValueError):
        fleiss_kappa([])
    with pytest.raises(ValueError):
        fleiss_kappa([[1], [2]])
