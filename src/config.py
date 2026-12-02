"""Validated application settings and environment-variable defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timezone
from math import isfinite
from typing import Any, Mapping
from urllib.parse import urlparse


@dataclass(frozen=True)
class Settings:
    """Immutable configuration shared by the CLI and service components."""

    date_from: str
    date_to: str
    min_pct: float = 65.0
    top_n: int = 20
    log_level: str = "INFO"
    min_edge: float = 0.0
    bankroll: float = 100.0
    api_key: str = ""
    api_base_url: str = "https://api.thestatsapi.com/api"

    @classmethod
    def from_dict(cls, values: Mapping[str, Any] | None = None) -> "Settings":
        """Build settings from an explicit mapping, then environment defaults."""
        payload = values or {}

        def setting(name: str, env_name: str, default: Any) -> Any:
            value = payload.get(name)
            if value is not None and value != "":
                return value
            return os.environ.get(env_name, default)

        today = datetime.now(timezone.utc).date().isoformat()
        date_from = _normalize_date(setting("date_from", "DATE_FROM", today), today)
        date_to = _normalize_date(setting("date_to", "DATE_TO", date_from), date_from)
        if date_from > date_to:
            raise ValueError(f"date_from ({date_from}) > date_to ({date_to})")

        min_pct = _safe_float(setting("min_pct", "MIN_PCT", "65"), "min_pct")
        if not 0 < min_pct <= 100:
            raise ValueError(f"min_pct debe estar en (0, 100], recibido: {min_pct}")

        top_n = _safe_int(setting("top_n", "TOP_N", "20"), "top_n")
        if top_n < 1:
            raise ValueError(f"top_n debe ser >= 1, recibido: {top_n}")

        log_level = str(setting("log_level", "LOG_LEVEL", "INFO")).upper()
        if log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"log_level inválido: {log_level}")

        min_edge = _safe_float(setting("min_edge", "MIN_EDGE", "0"), "min_edge")
        if not 0 <= min_edge <= 1:
            raise ValueError(f"min_edge debe estar en [0, 1], recibido: {min_edge}")

        bankroll = _safe_float(setting("bankroll", "BANKROLL", "100"), "bankroll")
        if bankroll <= 0:
            raise ValueError(f"bankroll debe ser > 0, recibido: {bankroll}")

        api_key = str(setting("api_key", "THESTATS_API_KEY", ""))
        api_base_url = str(setting(
            "api_base_url", "THESTATS_BASE_URL", "https://api.thestatsapi.com/api"
        )).rstrip("/")
        parsed_url = urlparse(api_base_url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
            raise ValueError("api_base_url debe ser una URL HTTP o HTTPS válida")

        return cls(
            date_from=date_from,
            date_to=date_to,
            min_pct=min_pct,
            top_n=top_n,
            log_level=log_level,
            min_edge=min_edge,
            bankroll=bankroll,
            api_key=api_key,
            api_base_url=api_base_url,
        )


def _normalize_date(value: Any, default: str) -> str:
    clean = str(value or "").strip()
    if not clean:
        return default
    date.fromisoformat(clean)
    return clean


def _safe_float(raw: Any, name: str) -> float:
    try:
        value = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} no es un número válido: {raw!r}") from exc
    if not isfinite(value):
        raise ValueError(f"{name} debe ser un número finito")
    return value


def _safe_int(raw: Any, name: str) -> int:
    try:
        return int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} no es un entero válido: {raw!r}") from exc

