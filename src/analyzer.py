"""Main orchestration for multi-model BTTS analysis."""
from __future__ import annotations

import logging
import os
from typing import Any, Dict, Iterable, List, Mapping, Optional

from .data_fetcher import DataFetcher
from .injuries import InjuryImpactAnalyzer
from .models import (
    BivariatePoisson,
    CatBoostBTTS,
    HistoricalBTTS,
    LSTMMomentum,
    XGBoostBTTS,
)
from .value_betting import extract_match_btts_odds, find_value_bet

logger = logging.getLogger(__name__)

HISTORY_MATCHES = 50


def _weights(raw: Optional[str] = None) -> Dict[str, float]:
    source = raw if raw is not None else os.environ.get("MODEL_WEIGHTS", "")
    weights: Dict[str, float] = {}
    if not source:
        return weights
    for item in source.split(","):
        try:
            name, value_text = item.split(":", 1)
            name = name.strip()
            value = float(value_text.strip())
            if name and value >= 0:
                weights[name] = value
            else:
                logger.warning("Peso inválido en MODEL_WEIGHTS: %s", item)
        except (ValueError, AttributeError):
            logger.warning("Peso inválido en MODEL_WEIGHTS: %s", item)
    return {name: value for name, value in weights.items() if value > 0}


class BTTSAnalyzer:
    def __init__(self, fetcher: DataFetcher, client: Any = None) -> None:
        self.fetcher = fetcher
        self.client = client or getattr(fetcher, "client", None)
        self.injuries = InjuryImpactAnalyzer()
        self.weights = _weights()
        self.models = (
            HistoricalBTTS(n=HISTORY_MATCHES),
            BivariatePoisson(n=HISTORY_MATCHES),
            LSTMMomentum(seq_len=HISTORY_MATCHES, epochs=35),
            XGBoostBTTS(n=HISTORY_MATCHES),
            CatBoostBTTS(n=HISTORY_MATCHES),
        )

    def _weighted_ensemble(self, scores: Mapping[str, float]) -> float:
        valid = {name: float(score) for name, score in scores.items() if score > 0}
        if not valid:
            return 0.0
        if not self.weights:
            return round(sum(valid.values()) / len(valid), 2)
        numerator = sum(valid[name] * self.weights.get(name, 0.0) for name in valid)
        denominator = sum(self.weights.get(name, 0.0) for name in valid)
        if denominator <= 0:
            return round(sum(valid.values()) / len(valid), 2)
        return round(max(0.0, min(100.0, numerator / denominator)), 2)

    def _fetch_btts_odds(self, match_id: Any) -> tuple[Optional[float], Optional[float]]:
        if self.client is None or match_id is None:
            return None, None
        try:
            odds = self.client.get(f"/odds/matches/{match_id}/btts")
            return extract_match_btts_odds(odds)
        except Exception as exc:
            logger.debug("Sin cuotas para match %s: %s", match_id, exc)
            return None, None

    def analyze(
        self,
        upcoming: Iterable[Mapping[str, Any]],
        min_pct: float = 65.0,
        top_n: int = 20,
        min_edge: Optional[float] = None,
        fetch_odds: bool = True,
    ) -> List[Dict[str, Any]]:
        if not 0 <= min_pct <= 100:
            raise ValueError("min_pct debe estar en [0, 100]")
        if top_n < 1:
            raise ValueError("top_n debe ser >= 1")

        matches = list(upcoming)
        team_ids: List[Any] = []
        for match in matches:
            for side in ("home_team", "away_team"):
                team = match.get(side) or {}
                if isinstance(team, Mapping) and team.get("id"):
                    team_ids.append(team["id"])
        team_cache = self.fetcher.get_teams_histories(
            [str(value) for value in team_ids], n=HISTORY_MATCHES
        )

        results: List[Dict[str, Any]] = []
        for index, match in enumerate(matches, 1):
            home = match.get("home_team") or {}
            away = match.get("away_team") or {}
            if not isinstance(home, Mapping) or not isinstance(away, Mapping):
                continue
            home_id = home.get("id")
            away_id = away.get("id")
            match_id = match.get("id")
            if not home_id or not away_id:
                continue

            logger.info("[%d/%d] %s vs %s", index, len(matches), home.get("name", "?"), away.get("name", "?"))
            scores: Dict[str, float] = {}
            home_history = team_cache.get(str(home_id), [])[:HISTORY_MATCHES]
            away_history = team_cache.get(str(away_id), [])[:HISTORY_MATCHES]
            for model in self.models:
                try:
                    scores[model.name] = float(model.predict(home_history, away_history))
                except Exception as exc:
                    logger.warning("Modelo %s falló: %s", model.name, exc)
                    scores[model.name] = 0.0

            ensemble = self._weighted_ensemble(scores)
            injury = self.injuries.analyze_injuries(
                home_id, away_id, self.client, match_id=match_id,
                home_name=home.get("name"), away_name=away.get("name"),
            )
            adjusted = self.injuries.adjust_ensemble_by_injuries(
                ensemble, injury["home_injury_impact"], injury["away_injury_impact"]
            )
            if adjusted < min_pct:
                continue

            row: Dict[str, Any] = {
                "match_id": match_id,
                "utc_date": match.get("utc_date"),
                "competition_id": match.get("competition_id"),
                "home_team": home.get("name"),
                "away_team": away.get("name"),
                "home_team_id": home_id,
                "away_team_id": away_id,
                **{f"prob_{name}": value for name, value in scores.items()},
                "ensemble_pct": ensemble,
                "adjusted_ensemble_pct": adjusted,
                "home_injury_impact": injury["home_injury_impact"],
                "away_injury_impact": injury["away_injury_impact"],
                "injuries_home": len(injury["home_injuries"]),
                "injuries_away": len(injury["away_injuries"]),
                "min_edge_mode": min_edge is not None,
            }

            if fetch_odds and self.client is not None:
                odds_yes, odds_no = self._fetch_btts_odds(match_id)
                if odds_yes is not None and odds_no is not None:
                    row["odds_yes"] = odds_yes
                    row["odds_no"] = odds_no
                    value = find_value_bet(
                        adjusted / 100, odds_yes, odds_no,
                        min_edge=min_edge if min_edge is not None else 0.03,
                    )
                    if value:
                        row.update({
                            "edge": value["edge"],
                            "ev": value["ev"],
                            "p_market_fair": value["p_market_fair"],
                            "kelly_stake": value["kelly_fraction"],
                        })
                if min_edge is not None and row.get("edge", 0) < min_edge:
                    continue

            results.append(row)

        sort_field = "edge" if min_edge is not None else "adjusted_ensemble_pct"
        results.sort(key=lambda row: float(row.get(sort_field, 0) or 0), reverse=True)
        return results[:top_n]

