"""Fetch scheduled matches and recent team histories."""
from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from .api_client import StatsAPIClient
from .top_leagues import LeagueFilter

logger = logging.getLogger(__name__)


def _history_workers() -> int:
    try:
        return min(64, max(1, int(os.environ.get("HISTORY_WORKERS", "20"))))
    except ValueError:
        logger.warning("HISTORY_WORKERS inválido; se utilizará 20")
        return 20


HISTORY_WORKERS = _history_workers()


class DataFetcher:
    """Obtiene partidos de TheStatsAPI con validación y paginación."""

    def __init__(self, client: StatsAPIClient) -> None:
        self.client = client

    def get_upcoming_matches(
        self,
        date_from: str = "",
        date_to: str = "",
        days_ahead: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        today = datetime.now(timezone.utc).date()
        if days_ahead is not None:
            if days_ahead < 0:
                raise ValueError("days_ahead debe ser >= 0")
            if not date_from and not date_to:
                date_from = today.isoformat()
                date_to = (today + timedelta(days=days_ahead)).isoformat()

        start = _valid_date(date_from, today.isoformat())
        end = _valid_date(date_to, start)
        if start > end:
            raise ValueError(f"date_from ({start}) no puede ser posterior a date_to ({end})")

        logger.info("Obteniendo partidos programados %s → %s", start, end)
        matches: List[Dict[str, Any]] = []
        page = 1
        per_page = 100
        while True:
            response = self.client.get(
                "/football/matches",
                params={
                    "status": "scheduled", "date_from": start, "date_to": end,
                    "page": page, "per_page": per_page,
                },
            )
            items = response.get("data") or []
            if not isinstance(items, list):
                raise ValueError("El campo 'data' de la respuesta debe ser una lista")
            matches.extend(LeagueFilter.filter_matches(items))
            meta = response.get("meta") or {}
            try:
                total_pages = max(1, int(meta.get("total_pages", 1)))
            except (TypeError, ValueError) as exc:
                raise ValueError("total_pages de la API no es un entero válido") from exc
            logger.info("Página %d/%d → %d partidos filtrados", page, total_pages, len(matches))
            if page >= total_pages or not items:
                break
            page += 1
        logger.info("Total partidos futuros obtenidos: %d", len(matches))
        return matches

    def get_team_finished_matches(
        self, team_id: str, n: int = 30
    ) -> List[Dict[str, Any]]:
        if n < 1:
            raise ValueError("n debe ser >= 1")
        response = self.client.get(
            "/football/matches",
            params={
                "team_id": team_id, "status": "finished",
                "per_page": min(n + 15, 100), "page": 1,
            },
        )
        matches = response.get("data") or []
        if not isinstance(matches, list):
            raise ValueError("El campo 'data' de la respuesta debe ser una lista")
        matches.sort(key=lambda match: match.get("utc_date", ""), reverse=True)
        return matches[:n]

    def get_teams_histories(
        self, team_ids: List[str], n: int = 30
    ) -> Dict[str, List[Dict[str, Any]]]:
        ids = list(dict.fromkeys(str(team_id) for team_id in team_ids if team_id))
        if not ids:
            return {}
        histories: Dict[str, List[Dict[str, Any]]] = {}
        logger.info("Descargando historial de %d equipos (%d workers)...", len(ids), HISTORY_WORKERS)
        with ThreadPoolExecutor(max_workers=min(HISTORY_WORKERS, len(ids))) as pool:
            futures = {
                pool.submit(self.get_team_finished_matches, team_id, n): team_id
                for team_id in ids
            }
            for future in as_completed(futures):
                team_id = futures[future]
                try:
                    histories[team_id] = future.result()
                except Exception as exc:
                    logger.warning("Fallo historial equipo %s: %s", team_id, exc)
                    histories[team_id] = []
        return histories

    def get_match(self, match_id: Any, use_cache: bool = False) -> Dict[str, Any]:
        response = self.client.get(f"/football/matches/{match_id}", use_cache=use_cache)
        return response.get("data", response)


def _valid_date(value: str, default: str) -> str:
    normalized = (value or default).strip()
    return date.fromisoformat(normalized).isoformat()
