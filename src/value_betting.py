"""Value-betting calculations for binary BTTS markets."""
from __future__ import annotations

import math
from typing import Optional


def _validate_odds(odds: float, name: str = "odds") -> float:
    try:
        value = float(odds)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} debe ser una cuota numérica") from exc
    if not math.isfinite(value) or value <= 1:
        raise ValueError(f"{name} debe ser finita y > 1")
    return value


def _validate_probability(probability: float, name: str = "p") -> float:
    try:
        value = float(probability)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} debe ser una probabilidad numérica") from exc
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"{name} debe estar en [0, 1]")
    return value


def calculate_ev(p_model: float, odds: float) -> float:
    """Expected value per unit staked for a binary bet."""
    probability = _validate_probability(p_model, "p_model")
    decimal_odds = _validate_odds(odds)
    return probability * (decimal_odds - 1) - (1 - probability)


def remove_vig(odds_yes: float, odds_no: float) -> tuple[float, float]:
    """Remove bookmaker margin by normalizing the inverse decimal odds."""
    yes = _validate_odds(odds_yes, "odds_yes")
    no = _validate_odds(odds_no, "odds_no")
    inverse_yes, inverse_no = 1.0 / yes, 1.0 / no
    total = inverse_yes + inverse_no
    return inverse_yes / total, inverse_no / total


def kelly_stake(p: float, odds: float, fraction: float = 0.25) -> float:
    """Return the non-negative fractional Kelly bankroll proportion."""
    probability = _validate_probability(p)
    decimal_odds = _validate_odds(odds)
    fraction = _validate_probability(fraction, "fraction")
    b = decimal_odds - 1
    full_kelly = (probability * b - (1 - probability)) / b
    return max(0.0, full_kelly * fraction)


def find_value_bet(
    p_model: float,
    odds_yes: float,
    odds_no: float,
    min_edge: float = 0.03,
    kelly_fraction: float = 0.25,
) -> Optional[dict]:
    probability = _validate_probability(p_model, "p_model")
    edge_threshold = _validate_probability(min_edge, "min_edge")
    p_market_fair, _ = remove_vig(odds_yes, odds_no)
    edge = probability - p_market_fair
    ev = calculate_ev(probability, odds_yes)
    if edge >= edge_threshold and ev > 0:
        return {
            "edge": round(edge, 4), "ev": round(ev, 4),
            "p_model": round(probability, 4),
            "p_market_fair": round(p_market_fair, 4),
            "odds": float(odds_yes),
            "kelly_fraction": round(kelly_stake(probability, odds_yes, kelly_fraction), 4),
        }
    return None


def extract_match_btts_odds(odds_data: dict) -> tuple[Optional[float], Optional[float]]:
    """Extract the first bookmaker's valid BTTS yes/no odds."""
    for bookmaker in odds_data.get("bookmakers", []) or []:
        markets = bookmaker.get("markets") or {}
        btts = markets.get("btts") or {}
        yes = (btts.get("yes") or {}).get("last_seen") or (btts.get("yes") or {}).get("opening")
        no = (btts.get("no") or {}).get("last_seen") or (btts.get("no") or {}).get("opening")
        try:
            yes_value, no_value = _validate_odds(yes), _validate_odds(no)
            return yes_value, no_value
        except (ValueError, TypeError):
            continue
    return None, None


def best_odds_btts_yes(odds_data: dict) -> tuple[Optional[float], str]:
    """Return the best valid BTTS-Yes price and bookmaker name."""
    best_odds = 0.0
    best_book = ""
    for bookmaker in odds_data.get("bookmakers", []) or []:
        btts = ((bookmaker.get("markets") or {}).get("btts") or {})
        yes = btts.get("yes") or {}
        try:
            odds = _validate_odds(yes.get("last_seen") or yes.get("opening"))
        except (ValueError, TypeError):
            continue
        if odds > best_odds:
            best_odds = odds
            best_book = bookmaker.get("bookmaker", "")
    return (best_odds if best_odds > 0 else None), best_book
