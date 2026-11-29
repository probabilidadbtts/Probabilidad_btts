from __future__ import annotations

import pytest

from src.value_betting import calculate_ev, find_value_bet, remove_vig


def test_value_betting_calculations() -> None:
    assert calculate_ev(0.6, 2.0) == pytest.approx(0.2)
    yes, no = remove_vig(2.0, 2.0)
    assert (yes, no) == pytest.approx((0.5, 0.5))
    assert find_value_bet(0.6, 2.0, 2.0, min_edge=0.05)["edge"] == 0.1


@pytest.mark.parametrize("odds", [0, 1, float("nan"), float("inf")])
def test_invalid_decimal_odds_are_rejected(odds: float) -> None:
    with pytest.raises(ValueError):
        calculate_ev(0.5, odds)


@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan")])
def test_invalid_probabilities_are_rejected(probability: float) -> None:
    with pytest.raises(ValueError):
        calculate_ev(probability, 2.0)
