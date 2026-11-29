"""Shared BTTS utility functions and defensive score extraction."""
from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple


def extract_score(match: Mapping[str, Any]) -> Tuple[Optional[int], Optional[int]]:
    """Extract a completed score from supported API response shapes."""
    score = match.get("score")
    if not isinstance(score, Mapping):
        return None, None

    final = score.get("final_score")
    if isinstance(final, Mapping):
        home = final.get("home")
        away = final.get("away")
    else:
        home = score.get("home")
        away = score.get("away")

    try:
        home_goals = int(home) if home is not None else None
        away_goals = int(away) if away is not None else None
        if home_goals is not None and home_goals < 0:
            home_goals = None
        if away_goals is not None and away_goals < 0:
            away_goals = None
        return home_goals, away_goals
    except (TypeError, ValueError, OverflowError):
        return None, None


def is_btts(match: Mapping[str, Any]) -> bool:
    home, away = extract_score(match)
    return home is not None and away is not None and home > 0 and away > 0


def safe_div(numerator: float, denominator: float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0
